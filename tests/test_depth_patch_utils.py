"""Unit tests for depth patch masking."""

import torch

from rsl_rl.utils.depth_patch_utils import (
    DEFAULT_GRID,
    DEFAULT_PATCH_SIZE,
    PATCH_SLICES_55x85,
    apply_patch_mask_to_encoder_in,
    fullmask_encoder_in,
    is_fullmask_from_patch,
    masked_patch_count_bounds,
    num_patches_for_grid,
    patch_grid_from_patch_size,
    sample_partial_mask_patch,
    sample_random_mask_patch,
)


def test_patch_slices_cover_55x85():
    assert DEFAULT_GRID == (11, 17)
    assert DEFAULT_PATCH_SIZE == (5, 5)
    assert patch_grid_from_patch_size() == DEFAULT_GRID
    assert num_patches_for_grid(DEFAULT_GRID) == 187
    covered = torch.zeros(55, 85, dtype=torch.bool)
    for rs, cs in PATCH_SLICES_55x85:
        covered[rs, cs] = True
        assert (rs.stop - rs.start) == 5 and (cs.stop - cs.start) == 5
    assert covered.all()
    assert len(PATCH_SLICES_55x85) == 187


def test_apply_patch_mask_and_fullmask():
    b = 4
    depth = torch.randn(b, 55, 85)
    mask = torch.ones(b, 187, dtype=torch.bool)
    mask[0, :3] = False
    enc = apply_patch_mask_to_encoder_in(depth, mask, d_fill=-1.0)
    assert enc.shape == (b, 2, 55, 85)
    assert (enc[0, 0, PATCH_SLICES_55x85[0][0], PATCH_SLICES_55x85[0][1]] == -1.0).all()

    full = fullmask_encoder_in(2, 55, 85, -1.0)
    assert (full[:, 0] == -1.0).all()
    assert (full[:, 1] == 0.0).all()


def test_sample_partial_mask_patch_bounds():
    torch.manual_seed(0)
    n_patches = 187
    min_k, max_k = masked_patch_count_bounds(n_patches, 0.05, 0.60)
    assert min_k == 10
    assert max_k == 112
    m = sample_partial_mask_patch(200, n_patches, min_k, max_k, device="cpu")
    masked_counts = (~m).sum(dim=1)
    assert masked_counts.min().item() >= min_k
    assert masked_counts.max().item() <= max_k
    assert not is_fullmask_from_patch(m).any()


def test_depth_mask_curriculum_phase2_buckets():
    from rsl_rl.utils.depth_mask_curriculum import (
        BUCKET_ALWAYS_CLEAR,
        BUCKET_ALWAYS_FULLMASK,
        BUCKET_RANDOM_PARTIAL,
        DepthMaskCurriculum,
    )

    class Cfg:
        num_patches = 187
        curriculum_switch_iter = 5000
        resample_interval_s = 0.0
        always_clear_fraction = 0.25
        always_fullmask_fraction = 0.25
        mask_fraction_min = 0.05
        mask_fraction_max = 0.60

    n = 200
    depth_env_idxs = torch.arange(n)
    terrain_types = torch.zeros(n, dtype=torch.long)
    terrain_types[0] = 3  # mark env0 as gap via col name below
    col_names = ["a", "b", "c", "parkour_gap"]
    terrain_types[0] = 3

    dmc = DepthMaskCurriculum(
        depth_env_idxs,
        depth_env_idxs,
        depth_env_idxs.new_zeros(0),
        terrain_types,
        col_names,
        Cfg(),
        device="cpu",
        seed=0,
    )
    dmc.resample_masks_for_frame(6000, sim_time_s=0.0)
    assert dmc.last_stats["phase"] == 2
    n_clear = int((dmc._bucket == BUCKET_ALWAYS_CLEAR).sum().item())
    n_full = int((dmc._bucket == BUCKET_ALWAYS_FULLMASK).sum().item())
    n_rand = int((dmc._bucket == BUCKET_RANDOM_PARTIAL).sum().item())
    assert n_clear == 50
    assert n_full == 50
    assert n_rand == 100
    assert dmc.mask_patch[0].all()  # gap env forced clear
    full_local = dmc._bucket == BUCKET_ALWAYS_FULLMASK
    assert dmc.is_fullmask[full_local].all()
    assert (~dmc.mask_patch[full_local]).all()
    rand_local = (dmc._bucket == BUCKET_RANDOM_PARTIAL) & (~dmc._local_is_gap())
    counts = (~dmc.mask_patch[rand_local]).sum(dim=1)
    assert counts.min().item() >= 10
    assert counts.max().item() <= 112


def test_parkour_step_high_difficulty_fullmask_exempt():
    from rsl_rl.utils.depth_mask_curriculum import (
        BUCKET_ALWAYS_FULLMASK,
        DepthMaskCurriculum,
    )

    class Cfg:
        num_patches = 25
        curriculum_switch_iter = 5000
        resample_interval_s = 0.0
        always_clear_fraction = 0.25
        always_fullmask_fraction = 0.25
        mask_fraction_min = 0.05
        mask_fraction_max = 0.60
        fullmask_exempt_terrains = {"parkour_step": 0.5}

    n = 100
    depth_env_idxs = torch.arange(n)
    col_names = ["parkour_flat", "parkour_step"]
    terrain_types = torch.zeros(n, dtype=torch.long)
    terrain_types[:50] = 1  # parkour_step column
    terrain_levels = torch.zeros(n, dtype=torch.long)
    terrain_levels[:25] = 4  # difficulty 4/9 < 0.5
    terrain_levels[25:50] = 5  # difficulty 5/9 >= 0.5

    dmc = DepthMaskCurriculum(
        depth_env_idxs,
        depth_env_idxs,
        depth_env_idxs.new_zeros(0),
        terrain_types,
        col_names,
        Cfg(),
        device="cpu",
        seed=0,
        terrain_levels=terrain_levels,
        num_terrain_rows=10,
    )
    dmc.resample_masks_for_frame(6000, sim_time_s=0.0)

    hard_step = torch.arange(25, 50)
    easy_step = torch.arange(25)
    assert not dmc.is_fullmask[hard_step].any()
    fullmask_bucket = dmc._bucket == BUCKET_ALWAYS_FULLMASK
    assert not (fullmask_bucket & dmc._local_fullmask_exempt()).any()
    if fullmask_bucket[easy_step].any():
        assert dmc.is_fullmask[easy_step[fullmask_bucket[easy_step]]].all()


def test_sample_random_mask_patch_threshold():
    torch.manual_seed(0)
    m = sample_random_mask_patch(500, num_patches=187, fullmask_threshold=187, max_masked=187)
    # k=187 should become all False
    all_false_rows = is_fullmask_from_patch(m)
    assert all_false_rows.any()


def test_partial_mask_is_not_fullmask():
    mask = torch.ones(3, 187, dtype=torch.bool)
    mask[0, :3] = False  # partial
    mask[1, :] = False  # full
    fm = is_fullmask_from_patch(mask)
    assert not fm[0].item()
    assert fm[1].item()
    assert not fm[2].item()


def test_gap_sampling_never_fullmask():
    torch.manual_seed(0)
    m = sample_random_mask_patch(
        500,
        num_patches=187,
        max_masked=0,
        fullmask_threshold=188,
        device="cpu",
    )
    assert not is_fullmask_from_patch(m).any()


if __name__ == "__main__":
    test_patch_slices_cover_55x85()
    test_apply_patch_mask_and_fullmask()
    test_sample_partial_mask_patch_bounds()
    test_depth_mask_curriculum_phase2_buckets()
    test_parkour_step_high_difficulty_fullmask_exempt()
    test_sample_random_mask_patch_threshold()
    test_partial_mask_is_not_fullmask()
    test_gap_sampling_never_fullmask()
    print("depth_patch_utils ok")
