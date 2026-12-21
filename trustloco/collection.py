"""Balanced clean rollouts, isolated by terrain, level and split."""

import itertools
import random
import subprocess
import sys

from .io import file_hash

TERRAINS = ("parkour_flat", "parkour_step", "parkour_gap", "parkour_staircase")
SIZES = {"bank": 400, "cal": 100}
JOBS = list(itertools.product(TERRAINS, range(10), SIZES))


def job_name(job):
    terrain, level, split = job
    return f"{split}-{terrain}-L{level:02}.pt"


def seed_for(job, seed):
    terrain, level, split = job
    return seed + TERRAINS.index(terrain) * 10 + level + (10000 if split == "cal" else 0)


def collect_all(args):
    # A clean process per job releases the Isaac Gym scene and Warp allocations.
    for i, job in enumerate(JOBS):
        if (args.out / job_name(job)).exists():
            print("Found", job_name(job), "which will be validated by calibrate.", flush=True)
            continue
        print(f"[{i + 1}/{len(JOBS)}] {job_name(job)}", flush=True)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "trustloco",
                "collect",
                "--checkpoint",
                str(args.checkpoint),
                "--out",
                str(args.out),
                "--device",
                args.device,
                "--num-envs",
                str(args.num_envs),
                "--seed",
                str(args.seed),
                "--steps",
                str(args.steps),
                "--stratum",
                str(i),
            ],
            check=True,
        )


def select_terrain(cfg, terrain):
    if terrain not in cfg.terrain_dict:
        raise ValueError(f"Unrecognized terrain {terrain}")
    cfg.terrain_dict = {key: float(key == terrain) for key in cfg.terrain_dict}
    cfg.terrain_proportions = list(cfg.terrain_dict.values())


def collect_one(args):
    import torch
    from .simulation import Student, configuration, simulator

    job = JOBS[args.stratum]
    terrain, level, split = job
    output = args.out / job_name(job)
    output.parent.mkdir(exist_ok=True, parents=True)
    if output.exists():
        raise FileExistsError(output)
    args.seed = seed_for(job, args.seed)
    cfg, train_cfg = configuration(args)
    cfg.terrain.num_rows, cfg.terrain.num_cols = 1, args.num_envs
    cfg.terrain.curriculum = False
    cfg.terrain.max_difficulty = False
    cfg.terrain.fixed_difficulty = level / 9.0
    select_terrain(cfg.terrain, terrain)
    cfg.noise.add_noise = False
    cfg.depth.dis_noise = 0.0
    env = simulator(args, cfg)
    checkpoint_hash = file_hash(args.checkpoint)
    student = Student(env, train_cfg, args.checkpoint)

    reservoir = []
    rng = random.Random(args.seed)
    completed, seen = 0, 0
    target = SIZES[split]
    obs = env.get_observations()
    info = {"depth": None, "depth_frame_new": False}
    actions = torch.zeros(env.num_envs, env.num_actions, device=env.device)
    with torch.no_grad():
        for step in range(args.steps):
            if info.get("depth") is not None:
                info["depth_mask_patch"] = None
                info["depth_is_fullmask"] = None
                actions = student(obs, info)
            obs, _, _, dones, info = env.step(actions)
            completed += int(dones.sum())
            student.reset(dones)
            if info.get("depth_frame_new", False) and info.get("depth") is not None:
                for frame in info["depth"].detach().cpu():
                    seen += 1
                    if len(reservoir) < target:
                        reservoir.append(frame.clone())
                    else:
                        index = rng.randrange(seen)
                        if index < target:
                            reservoir[index] = frame.clone()
            if len(reservoir) == target and completed >= 8:
                break
        else:
            raise RuntimeError(f"Need {target} frames and 8 completed episodes. Increase --steps.")
    result = {
        "depth": torch.stack(reservoir),
        "completed_episodes": completed,
        "steps": step + 1,
        "clean_collection": True,
        "terrain": terrain,
        "terrain_level": level,
        "seed": args.seed,
        "split": split,
        "checkpoint_sha256": checkpoint_hash,
    }
    tmp = output.with_suffix(".tmp")
    torch.save(result, tmp)
    tmp.replace(output)
    print(f"Saved {target} clean frames in {output}")
