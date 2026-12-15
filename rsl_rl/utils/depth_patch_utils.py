"""Patch-level depth masking utilities."""

from __future__ import annotations

import math

import torch

DEFAULT_HEIGHT = 55
DEFAULT_WIDTH = 85
DEFAULT_PATCH_SIZE = (5, 5)  # (H, W) pixels per patch
DEFAULT_GRID = (
    DEFAULT_HEIGHT // DEFAULT_PATCH_SIZE[0],
    DEFAULT_WIDTH // DEFAULT_PATCH_SIZE[1],
)  # (11, 17) on 55×85 → 187 patches


def patch_grid_from_patch_size(
    height: int = DEFAULT_HEIGHT,
    width: int = DEFAULT_WIDTH,
    patch_size=DEFAULT_PATCH_SIZE,
) -> tuple[int, int]:
    """Return (n_rows, n_cols) when each patch is patch_size (H, W) on a depth map."""
    ph, pw = int(patch_size[0]), int(patch_size[1])
    if height % ph != 0 or width % pw != 0:
        raise ValueError(f"depth {height}x{width} not divisible by patch_size {ph}x{pw}")
    return height // ph, width // pw


def num_patches_for_grid(grid) -> int:
    return int(grid[0]) * int(grid[1])


def _split_sizes(total: int, parts: int) -> list[int]:
    base = total // parts
    rem = total % parts
    return [base + (1 if i < rem else 0) for i in range(parts)]


def build_patch_slices(height: int = DEFAULT_HEIGHT, width: int = DEFAULT_WIDTH, grid=DEFAULT_GRID):
    """Return patch-major slices for a row x col grid."""
    n_rows, n_cols = grid
    row_heights = _split_sizes(height, n_rows)
    col_widths = _split_sizes(width, n_cols)
    slices = []
    r0 = 0
    for rh in row_heights:
        r1 = r0 + rh
        c0 = 0
        for cw in col_widths:
            c1 = c0 + cw
            slices.append((slice(r0, r1), slice(c0, c1)))
            c0 = c1
        r0 = r1
    return slices


PATCH_SLICES_55x85 = build_patch_slices(DEFAULT_HEIGHT, DEFAULT_WIDTH, DEFAULT_GRID)


def apply_patch_mask_to_encoder_in(
    depth_norm: torch.Tensor,
    mask_patch: torch.Tensor,
    d_fill: float = -1.0,
    patch_slices=None,
    patch_grid=DEFAULT_GRID,
) -> torch.Tensor:
    """
    Build [B, 2, H, W] encoder input from normalized depth and patch mask.

    depth_norm: [B, H, W]
    mask_patch: [B, num_patches] bool, True = visible
    """
    if depth_norm.dim() == 2:
        depth_norm = depth_norm.unsqueeze(0)
    b, h, w = depth_norm.shape
    device = depth_norm.device
    dtype = depth_norm.dtype
    patch_slices = patch_slices or build_patch_slices(h, w, patch_grid)
    if mask_patch.shape[1] != len(patch_slices):
        raise ValueError(
            f"mask_patch has {mask_patch.shape[1]} patches but grid produced {len(patch_slices)}"
        )

    ch0 = depth_norm.clone()
    ch1 = torch.ones(b, h, w, device=device, dtype=dtype)
    for p_idx, (rs, cs) in enumerate(patch_slices):
        masked = ~mask_patch[:, p_idx]
        if not masked.any():
            continue
        ch0[masked, rs, cs] = d_fill
        ch1[masked, rs, cs] = 0.0
    return torch.stack([ch0, ch1], dim=1)


def is_fullmask_from_patch(mask_patch: torch.Tensor) -> torch.Tensor:
    """True when no patch is visible. mask_patch: [B, num_patches], True=visible."""
    return ~mask_patch.any(dim=1)


def fullmask_encoder_in(
    batch_size: int,
    height: int = DEFAULT_HEIGHT,
    width: int = DEFAULT_WIDTH,
    d_fill: float = -1.0,
    device=None,
    dtype=torch.float32,
) -> torch.Tensor:
    """Constant full-mask input [B, 2, H, W]."""
    ch0 = torch.full((batch_size, height, width), d_fill, device=device, dtype=dtype)
    ch1 = torch.zeros(batch_size, height, width, device=device, dtype=dtype)
    return torch.stack([ch0, ch1], dim=1)


def masked_patch_count_bounds(
    num_patches: int,
    fraction_min: float,
    fraction_max: float,
) -> tuple[int, int]:
    """Inclusive bounds on how many patches to mask (never 0 or full when used for partial mask)."""
    n = int(num_patches)
    min_k = max(1, int(math.ceil(n * float(fraction_min))))
    max_k = min(n - 1, int(math.floor(n * float(fraction_max))))
    if min_k > max_k:
        raise ValueError(
            f"Invalid mask fractions [{fraction_min}, {fraction_max}] for num_patches={n}: "
            f"min_k={min_k} > max_k={max_k}"
        )
    return min_k, max_k


def sample_partial_mask_patch(
    batch_size: int,
    num_patches: int,
    min_masked: int,
    max_masked: int,
    device=None,
    generator=None,
) -> torch.Tensor:
    """Sample masks with masked patch count in [min_masked, max_masked] (inclusive)."""
    mask = torch.ones(batch_size, num_patches, dtype=torch.bool, device=device)
    if batch_size == 0:
        return mask
    lo = int(min_masked)
    hi = int(max_masked)
    if lo > hi:
        raise ValueError(f"min_masked={lo} > max_masked={hi}")
    k = torch.randint(lo, hi + 1, (batch_size,), device=device, generator=generator)
    for i in range(batch_size):
        ki = int(k[i].item())
        if ki <= 0:
            continue
        perm = torch.randperm(num_patches, device=device, generator=generator)
        mask[i, perm[:ki]] = False
    return mask


def sample_random_mask_patch(
    batch_size: int,
    num_patches: int = 187,
    max_masked: int = 187,
    fullmask_threshold: int = 187,
    device=None,
    generator=None,
) -> torch.Tensor:
    """Sample per-env patch visibility; k masked patches, k>=threshold -> all masked."""
    mask = torch.ones(batch_size, num_patches, dtype=torch.bool, device=device)
    if batch_size == 0:
        return mask
    k = torch.randint(0, max_masked + 1, (batch_size,), device=device, generator=generator)
    for i in range(batch_size):
        ki = int(k[i].item())
        if ki >= fullmask_threshold:
            mask[i] = False
            continue
        if ki == 0:
            continue
        perm = torch.randperm(num_patches, device=device, generator=generator)
        mask[i, perm[:ki]] = False
    return mask
