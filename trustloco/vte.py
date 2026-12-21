"""Visual trust estimation for normalized Go2W depth frames."""

from typing import NamedTuple

import torch
import torch.nn.functional as F

from rsl_rl.modules import DepthAutoEncoder

GRID = (5, 5)
PATCHES = 25
IMAGE_SHAPE = (55, 85)
FORMAT = "paper_position_indexed_ae64_v1"


def frozen_autoencoder(state, device):
    ae = DepthAutoEncoder(image_shape=IMAGE_SHAPE, latent_dim=state["encoder_fc.1.weight"].shape[0])
    ae.load_state_dict(state, strict=True)
    return ae.to(device).eval().requires_grad_(False)


def check_depth(depth):
    if depth.ndim != 3 or depth.shape[-2:] != IMAGE_SHAPE or len(depth) == 0:
        raise ValueError("Expected a nonempty batch of 55 x 85 normalized depth frames.")
    # Clipping precedes bicubic resize, so edges can overshoot the nominal range.
    if not torch.isfinite(depth).all() or depth.abs().amax() >= 1:
        raise ValueError("Expected finite normalized depth without the -1 mask sentinel.")


def features(ae, depth):
    """Convert B x 55 x 85 frames to B x 25 x 64 unit vectors in row-major order."""
    conv = ae.encoder_conv(depth[:, None])
    pooled = F.adaptive_avg_pool2d(F.avg_pool2d(conv, 3, stride=1, padding=1), GRID)
    return F.normalize(pooled.flatten(2).transpose(1, 2), dim=-1, eps=1e-12)


def errors(ae, depth):
    """Per-frame reconstruction MSE and the mean of x and y gradient MSEs."""
    reconstructed = ae(depth)[:, 0]
    mse = (reconstructed - depth).square().mean((1, 2))
    dx = reconstructed[:, :, 1:] - reconstructed[:, :, :-1] - (depth[:, :, 1:] - depth[:, :, :-1])
    dy = reconstructed[:, 1:, :] - reconstructed[:, :-1, :] - (depth[:, 1:, :] - depth[:, :-1, :])
    return torch.stack((mse, 0.5 * (dx.square().mean((1, 2)) + dy.square().mean((1, 2)))), dim=1)


def validate_global_thresholds(values, device="cpu"):
    if values is None:
        raise ValueError(
            "VTE needs explicit global thresholds. Pass --global-thresholds MSE GRAD to calibrate."
        )
    thresholds = torch.as_tensor(values, device=device)
    if thresholds.shape != (2,) or not torch.isfinite(thresholds).all() or (thresholds < 0).any():
        raise ValueError("Expected two finite, nonnegative global thresholds.")
    return thresholds


class PatchMemory:
    """Exact Euclidean search restricted to the corresponding image position."""

    def __init__(self, memory, positions):
        if memory.ndim != 2 or memory.shape[1] != 64 or positions.shape != (len(memory),):
            raise ValueError("Incompatible bank shapes.")
        if not torch.isfinite(memory).all() or positions.min() < 0 or positions.max() >= PATCHES:
            raise ValueError("Invalid memory features or position tags.")
        groups = [memory[positions == p] for p in range(PATCHES)]
        if any(len(group) == 0 for group in groups):
            raise ValueError("Every patch position must have at least one memory feature.")
        self.padded = torch.nn.utils.rnn.pad_sequence(groups, batch_first=True)
        sizes = torch.tensor([len(group) for group in groups], device=memory.device)
        self.padding = torch.arange(self.padded.shape[1], device=memory.device)[None, :] >= sizes[:, None]

    def score(self, queries):
        distances = torch.cdist(
            queries.transpose(0, 1).contiguous(), self.padded, compute_mode="donot_use_mm_for_euclid_dist"
        )
        distances.masked_fill_(self.padding[:, None, :], float("inf"))
        return distances.amin(dim=2).transpose(0, 1)


class Decision(NamedTuple):
    visible: torch.Tensor
    full: torch.Tensor
    distances: torch.Tensor


class VisualTrustEstimator:
    """Compute local trust and reject unreliable frames."""

    filter_gamma = 0.13
    initial_visual_probability = 1.0
    visual_probability_threshold = 0.5

    def __init__(self, bundle, device="cpu"):
        if bundle["format"] != FORMAT:
            raise ValueError("Expected a position-indexed AE64 bank.")
        self.ae = frozen_autoencoder(bundle["depth_ae_state_dict"], device)
        self.memory = PatchMemory(bundle["memory_features"].to(device), bundle["position_tags"].to(device))
        self.thresholds = bundle["patch_thresholds"].to(device)
        if (
            self.thresholds.shape != (PATCHES,)
            or not torch.isfinite(self.thresholds).all()
            or (self.thresholds < 0).any()
        ):
            raise ValueError("Invalid patch thresholds.")
        self.visual_probability = None
        self.global_thresholds = validate_global_thresholds(bundle.get("global_thresholds"), device)

    @classmethod
    def load(cls, path, checkpoint_hash, device="cpu"):
        bundle = torch.load(path, map_location="cpu", weights_only=True)
        if bundle.get("checkpoint_sha256") != checkpoint_hash:
            raise ValueError("This bank was built for a different checkpoint.")
        return cls(bundle, device=device)

    def reset(self, dones=None):
        if dones is None:
            self.visual_probability = None
        elif self.visual_probability is not None:
            if dones.shape != self.visual_probability.shape:
                raise ValueError("Expected one reset flag per environment.")
            self.visual_probability = self.visual_probability.masked_fill(
                dones.to(device=self.visual_probability.device, dtype=torch.bool),
                self.initial_visual_probability,
            )

    def _global_mask(self, frame_errors):
        invalid = ~torch.isfinite(frame_errors).all(dim=1)
        rejected = (frame_errors > self.global_thresholds).any(dim=1) | invalid
        if self.visual_probability is None or self.visual_probability.shape != rejected.shape:
            self.visual_probability = torch.full_like(
                rejected, self.initial_visual_probability, dtype=torch.float32
            )
        gamma = self.filter_gamma
        self.visual_probability = (1.0 - gamma) * self.visual_probability + gamma * (~rejected).float()
        return invalid | (self.visual_probability <= self.visual_probability_threshold)

    @torch.no_grad()
    def __call__(self, depth):
        distances = self.memory.score(features(self.ae, depth))
        visible = distances <= self.thresholds
        full = self._global_mask(errors(self.ae, depth))
        return Decision(visible & ~full[:, None], full, distances)
