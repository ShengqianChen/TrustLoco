"""CTS depth mask curriculum: phase1 all-clear; post-switch fixed 25/25/50 buckets + terrain overrides."""

from __future__ import annotations

import torch
from typing import Optional

from rsl_rl.utils.depth_patch_utils import (
    is_fullmask_from_patch,
    masked_patch_count_bounds,
    sample_partial_mask_patch,
)

BUCKET_ALWAYS_CLEAR = 0
BUCKET_ALWAYS_FULLMASK = 1
BUCKET_RANDOM_PARTIAL = 2


def split_depth_env_subsets(depth_env_idxs: torch.Tensor, clear_fraction: float = 2.0 / 3.0):
    """Split depth env block into clear (first) and fullmask (last) for 2:1 within depth pool."""
    n = depth_env_idxs.numel()
    if n == 0:
        empty = depth_env_idxs.new_zeros(0)
        return empty, empty
    n_clear = int(round(n * clear_fraction))
    n_clear = max(0, min(n_clear, n))
    return depth_env_idxs[:n_clear], depth_env_idxs[n_clear:]


class DepthMaskCurriculum:
    """Per-depth-env mask state driven by training iteration."""

    def __init__(
        self,
        depth_env_idxs: torch.Tensor,
        depth_clear_env_idxs: torch.Tensor,
        depth_fullmask_env_idxs: torch.Tensor,
        terrain_types: torch.Tensor,
        terrain_col_names,
        cfg,
        device,
        seed=None,
        terrain_levels: Optional[torch.Tensor] = None,
        num_terrain_rows: Optional[int] = None,
    ):
        self.device = device
        self.depth_env_idxs = depth_env_idxs
        self.depth_clear_env_idxs = depth_clear_env_idxs
        self.depth_fullmask_env_idxs = depth_fullmask_env_idxs
        n = depth_env_idxs.numel()
        self.mask_patch = torch.ones(n, cfg.num_patches, dtype=torch.bool, device=device)
        self.is_fullmask = torch.zeros(n, dtype=torch.bool, device=device)
        self._bucket = torch.zeros(n, dtype=torch.long, device=device)

        self.switch_iter = int(cfg.curriculum_switch_iter)
        self.num_patches = int(cfg.num_patches)
        self.resample_interval_s = float(getattr(cfg, "resample_interval_s", 0.0))
        self.always_clear_fraction = float(getattr(cfg, "always_clear_fraction", 0.25))
        self.always_fullmask_fraction = float(getattr(cfg, "always_fullmask_fraction", 0.25))
        self.mask_fraction_min = float(getattr(cfg, "mask_fraction_min", 0.05))
        self.mask_fraction_max = float(getattr(cfg, "mask_fraction_max", 0.60))
        self.min_masked_patches, self.max_masked_patches = masked_patch_count_bounds(
            self.num_patches,
            self.mask_fraction_min,
            self.mask_fraction_max,
        )
        self.terrain_types = terrain_types
        self.terrain_levels = terrain_levels
        self._terrain_col_names = terrain_col_names
        rows = int(num_terrain_rows) if num_terrain_rows is not None else 1
        self._row_denom = float(max(rows - 1, 1))
        self._fullmask_exempt_rules = self._parse_fullmask_exempt_rules(
            getattr(cfg, "fullmask_exempt_terrains", None),
            terrain_col_names,
        )
        self._fullmask_exempt_terrains_cfg = getattr(cfg, "fullmask_exempt_terrains", None)

        fullmask_set = set(depth_fullmask_env_idxs.tolist())
        self._local_fullmask = torch.tensor(
            [int(g in fullmask_set) for g in depth_env_idxs.tolist()],
            dtype=torch.bool,
            device=device,
        )
        self._buckets_assigned = False
        self._seed = seed
        self._next_resample_time_s = 0.0
        self._gap_cols = set()
        self.last_stats = {}
        if terrain_col_names is not None:
            self._refresh_gap_cols(terrain_col_names)

    def set_terrain_col_names(self, terrain_col_names):
        self._terrain_col_names = terrain_col_names
        self._refresh_gap_cols(terrain_col_names)
        self._fullmask_exempt_rules = self._parse_fullmask_exempt_rules(
            self._fullmask_exempt_terrains_cfg,
            terrain_col_names,
        )

    @staticmethod
    def _parse_fullmask_exempt_rules(fullmask_exempt_terrains, terrain_col_names):
        """Map terrain name -> min difficulty (inclusive) to column sets for fullmask exemption."""
        if not fullmask_exempt_terrains or terrain_col_names is None:
            return []
        rules = []
        for name, min_difficulty in fullmask_exempt_terrains.items():
            cols = {i for i, col_name in enumerate(terrain_col_names) if str(col_name) == str(name)}
            if cols:
                rules.append((cols, float(min_difficulty)))
        return rules

    def _refresh_gap_cols(self, terrain_col_names):
        if terrain_col_names is None:
            self._gap_cols = set()
            return
        self._gap_cols = {i for i, name in enumerate(terrain_col_names) if str(name) == "parkour_gap"}

    def _local_is_gap(self) -> torch.Tensor:
        n = self.depth_env_idxs.numel()
        if n == 0 or self.terrain_types is None or not self._gap_cols:
            return torch.zeros(n, dtype=torch.bool, device=self.device)
        out = torch.zeros(n, dtype=torch.bool, device=self.device)
        for li, gidx in enumerate(self.depth_env_idxs.tolist()):
            out[li] = int(self.terrain_types[gidx].item()) in self._gap_cols
        return out

    def _local_fullmask_exempt(self) -> torch.Tensor:
        """True for envs that must never receive fullmask (e.g. hard parkour_step)."""
        n = self.depth_env_idxs.numel()
        if n == 0 or not self._fullmask_exempt_rules:
            return torch.zeros(n, dtype=torch.bool, device=self.device)
        if self.terrain_types is None or self.terrain_levels is None:
            return torch.zeros(n, dtype=torch.bool, device=self.device)

        gidxs = self.depth_env_idxs
        types = self.terrain_types[gidxs]
        difficulties = self.terrain_levels[gidxs].float() / self._row_denom
        out = torch.zeros(n, dtype=torch.bool, device=self.device)
        for col_set, min_difficulty in self._fullmask_exempt_rules:
            if not col_set:
                continue
            cols = torch.tensor(list(col_set), device=self.device, dtype=types.dtype)
            out |= torch.isin(types, cols) & (difficulties >= min_difficulty)
        return out

    def _apply_fullmask_exempt_overrides(self):
        exempt = self._local_fullmask_exempt()
        if not exempt.any():
            return exempt
        fullmask_now = exempt & self.is_fullmask
        if fullmask_now.any():
            self.mask_patch[fullmask_now] = True
            self.is_fullmask[fullmask_now] = False
        return exempt

    def assign_buckets_if_needed(self):
        """Once after switch: 25% always clear, 25% always fullmask, 50% random partial mask."""
        if self._buckets_assigned:
            return
        n = self.depth_env_idxs.numel()
        if n == 0:
            self._buckets_assigned = True
            return

        gen = None
        if self._seed is not None:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(int(self._seed) + 4242)

        perm = torch.randperm(n, generator=gen, device=self.device)
        n_clear = int(round(n * self.always_clear_fraction))
        n_full = int(round(n * self.always_fullmask_fraction))
        n_clear = max(0, min(n_clear, n))
        n_full = max(0, min(n_full, n - n_clear))
        n_random = n - n_clear - n_full

        self._bucket.fill_(BUCKET_RANDOM_PARTIAL)
        if n_clear > 0:
            self._bucket[perm[:n_clear]] = BUCKET_ALWAYS_CLEAR
        if n_full > 0:
            self._bucket[perm[n_clear : n_clear + n_full]] = BUCKET_ALWAYS_FULLMASK
        if n_random > 0:
            self._bucket[perm[n_clear + n_full :]] = BUCKET_RANDOM_PARTIAL

        exempt = self._local_fullmask_exempt()
        if exempt.any():
            fullmask_assigned = exempt & (self._bucket == BUCKET_ALWAYS_FULLMASK)
            if fullmask_assigned.any():
                self._bucket[fullmask_assigned] = BUCKET_ALWAYS_CLEAR

        self._buckets_assigned = True
        self.last_stats["bucket_counts"] = {
            "always_clear": n_clear,
            "always_fullmask": n_full,
            "random_partial": n_random,
            "min_masked_patches": self.min_masked_patches,
            "max_masked_patches": self.max_masked_patches,
        }

    def resample_masks_for_frame(self, iteration: int, sim_time_s: Optional[float] = None):
        """Call on each new depth frame (10Hz)."""
        n = self.depth_env_idxs.numel()
        if n == 0:
            self.last_stats = {"resampled": False}
            return
        resampled = True
        if sim_time_s is not None and self.resample_interval_s > 0.0:
            if sim_time_s + 1e-9 < self._next_resample_time_s:
                self.last_stats = {"resampled": False}
                return
            self._next_resample_time_s = sim_time_s + self.resample_interval_s

        if iteration < self.switch_iter:
            self.is_fullmask[:] = False
            self.mask_patch[:] = True
            self.last_stats = {
                "resampled": resampled,
                "phase": 1,
                "gap_envs": 0,
                "always_clear_envs": int(n),
                "always_fullmask_envs": 0,
                "random_partial_envs": 0,
                "gap_mean_masked_patches": 0.0,
                "random_mean_masked_patches": 0.0,
            }
            return

        self.assign_buckets_if_needed()
        is_gap = self._local_is_gap()

        self.mask_patch[:] = True
        self.is_fullmask[:] = False

        always_clear_local = self._bucket == BUCKET_ALWAYS_CLEAR
        always_full_local = self._bucket == BUCKET_ALWAYS_FULLMASK
        random_local = self._bucket == BUCKET_RANDOM_PARTIAL

        if always_full_local.any():
            self.mask_patch[always_full_local] = False
            self.is_fullmask[always_full_local] = True

        n_random = int(random_local.sum().item())
        if n_random > 0:
            sampled = sample_partial_mask_patch(
                n_random,
                self.num_patches,
                self.min_masked_patches,
                self.max_masked_patches,
                device=self.device,
            )
            self.mask_patch[random_local] = sampled
            self.is_fullmask[random_local] = is_fullmask_from_patch(sampled)

        # parkour_gap is always all-clear (overrides fullmask / random buckets).
        if is_gap.any():
            self.mask_patch[is_gap] = True
            self.is_fullmask[is_gap] = False

        fullmask_exempt = self._apply_fullmask_exempt_overrides()

        masked_counts = (~self.mask_patch).sum(dim=1).float()
        random_non_gap = random_local & (~is_gap) & (~fullmask_exempt)
        self.last_stats = {
            "resampled": resampled,
            "phase": 2,
            "gap_envs": int(is_gap.sum().item()),
            "fullmask_exempt_envs": int(fullmask_exempt.sum().item()),
            "always_clear_envs": int(always_clear_local.sum().item()),
            "always_fullmask_envs": int((always_full_local & (~fullmask_exempt)).sum().item()),
            "random_partial_envs": int(random_local.sum().item()),
            "gap_mean_masked_patches": float(masked_counts[is_gap].mean().item()) if is_gap.any() else 0.0,
            "random_mean_masked_patches": float(masked_counts[random_non_gap].mean().item())
            if random_non_gap.any()
            else 0.0,
            "min_masked_patches": self.min_masked_patches,
            "max_masked_patches": self.max_masked_patches,
        }

    def env_needs_depth_render(self, global_env_id: int, iteration: int) -> bool:
        """Whether warp/IGE should render depth for this env."""
        mapping = {int(g): i for i, g in enumerate(self.depth_env_idxs.tolist())}
        if global_env_id not in mapping:
            return True
        li = mapping[global_env_id]
        if iteration < self.switch_iter:
            return not bool(self._local_fullmask[li].item())
        if bool(self._local_is_gap()[li].item()):
            return True
        if bool(self._local_fullmask_exempt()[li].item()):
            return True
        if not self._buckets_assigned:
            return True
        if int(self._bucket[li].item()) == BUCKET_ALWAYS_FULLMASK:
            return False
        return True

    def get_mask_patch_batch(self) -> torch.Tensor:
        return self.mask_patch

    def get_is_fullmask_batch(self) -> torch.Tensor:
        return self.is_fullmask

    def expand_to_all_envs(self, all_env_idxs: torch.Tensor):
        """Grow mask state from depth-only block to every env (full-depth actor phase)."""
        if all_env_idxs.numel() == self.depth_env_idxs.numel() and torch.equal(
            all_env_idxs, self.depth_env_idxs
        ):
            return
        old_to_local = {int(g): i for i, g in enumerate(self.depth_env_idxs.tolist())}
        n_new = int(all_env_idxs.numel())
        new_mask = torch.ones(
            n_new,
            self.num_patches,
            dtype=torch.bool,
            device=self.device,
        )
        new_fullmask = torch.zeros(n_new, dtype=torch.bool, device=self.device)
        new_bucket = torch.zeros(n_new, dtype=torch.long, device=self.device)
        for li, g in enumerate(all_env_idxs.tolist()):
            oi = old_to_local.get(g)
            if oi is None:
                continue
            new_mask[li] = self.mask_patch[oi]
            new_fullmask[li] = self.is_fullmask[oi]
            new_bucket[li] = self._bucket[oi]
        self.depth_env_idxs = all_env_idxs
        self.depth_clear_env_idxs = all_env_idxs.clone()
        self.depth_fullmask_env_idxs = all_env_idxs.new_zeros(0)
        self._local_fullmask = torch.zeros(n_new, dtype=torch.bool, device=self.device)
        self.mask_patch = new_mask
        self.is_fullmask = new_fullmask
        self._bucket = new_bucket
