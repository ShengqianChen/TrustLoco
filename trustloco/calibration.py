"""Build the position-indexed coreset and calibrate on held-out trajectories."""

import json
import math

import numpy as np
import torch

from .collection import JOBS, SIZES, job_name
from .io import file_hash
from .vte import (
    FORMAT,
    PATCHES,
    PatchMemory,
    check_depth,
    features,
    frozen_autoencoder,
    validate_global_thresholds,
)


def coreset(vectors, device, candidates=50000, size=5000):
    """Uniform candidate sampling and farthest-first traversal in projected space."""
    if not (0 < size <= candidates <= len(vectors)):
        raise ValueError("Invalid candidate pool or coreset size.")
    priorities = np.random.default_rng(0).random(len(vectors))
    pool = torch.from_numpy(np.argsort(priorities, kind="stable")[:candidates].copy())
    projection = torch.randn((64, 32), generator=torch.Generator().manual_seed(0)).to(device) / math.sqrt(32)
    projected = vectors[pool].to(device) @ projection
    first = int(torch.randint(candidates, (1,), generator=torch.Generator().manual_seed(0)))
    distances = (projected - projected[first]).square().sum(1)
    selected = [first]
    distances[first] = -1
    for _ in range(1, size):
        index = int(distances.argmax())
        selected.append(index)
        distances = torch.minimum(distances, (projected - projected[index]).square().sum(1))
        distances[index] = -1
    return pool[torch.tensor(selected)]


def read_job(path, job, checkpoint_hash):
    terrain, level, split = job
    obj = torch.load(path, map_location="cpu", weights_only=True)
    metadata = obj
    # Older collection runs kept checkpoint identity and RNG seed in a sidecar.
    if "checkpoint_sha256" not in obj and path.with_suffix(".json").is_file():
        metadata = json.loads(path.with_suffix(".json").read_text())
        if metadata["status"] != "completed":
            raise ValueError(f"Incomplete rollout {path}")
    if (
        metadata.get("checkpoint_sha256") != checkpoint_hash
        or not obj["clean_collection"]
        or obj["completed_episodes"] < 8
        or obj["terrain"] != terrain
        or obj["terrain_level"] != level
        or obj.get("split", split) != split
        or len(obj["depth"]) != SIZES[split]
    ):
        raise ValueError(f"Incompatible rollout or checkpoint in {path}")
    seed = metadata["seed"] if "seed" in metadata else metadata["effective_env_config"]["seed"]
    check_depth(obj["depth"])
    return obj["depth"], int(seed)


@torch.inference_mode()
def calibrate(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    thresholds = (
        validate_global_thresholds(args.global_thresholds) if args.global_thresholds is not None else None
    )
    checkpoint_hash = file_hash(args.checkpoint)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["depth_ae_state_dict"]
    ae = frozen_autoencoder(state, args.device)
    grouped = {"bank": [], "cal": []}
    seeds = {}
    for job in JOBS:
        path = args.clean / job_name(job)
        frames, seed = read_job(path, job, checkpoint_hash)
        if seed in seeds.values():
            raise ValueError(f"Repeated rollout seed {seed} in {path}")
        seeds[path.name] = seed
        grouped[job[2]].append(torch.cat([features(ae, x.to(args.device)).cpu() for x in frames.split(128)]))
    candidates = torch.cat(grouped["bank"]).reshape(-1, 64)
    ids = coreset(candidates, args.device)
    memory = candidates[ids]
    positions = ids % PATCHES
    bank = PatchMemory(memory.to(args.device), positions.to(args.device))
    calibration = torch.cat(grouped["cal"])
    scores = torch.cat([bank.score(batch.to(args.device)).cpu() for batch in calibration.split(256)])
    patch_limits = 1.05 * torch.quantile(scores, 0.995, dim=0)
    if not torch.isfinite(patch_limits).all():
        raise ValueError("Nonfinite local thresholds.")
    bundle = {
        "format": FORMAT,
        "checkpoint_sha256": checkpoint_hash,
        "depth_ae_state_dict": state,
        "memory_features": memory,
        "position_tags": positions,
        "selected_original_candidate_ids": ids,
        "patch_thresholds": patch_limits,
        "seeds": seeds,
    }
    if thresholds is not None:
        bundle["global_thresholds"] = thresholds
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + ".tmp")
    torch.save(bundle, tmp)
    tmp.replace(args.out)
    print(f"Saved {len(ids)} vectors and {PATCHES} thresholds to {args.out}")
