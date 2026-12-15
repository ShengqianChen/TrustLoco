# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import torch


def compute_cts_env_split(num_envs, teacher_env_ratio, device="cpu"):
    """Split env indices into contiguous teacher and depth-student blocks."""
    num_envs = int(num_envs)
    if num_envs <= 0:
        raise ValueError(f"num_envs must be positive, got {num_envs}")
    teacher_env_ratio = float(teacher_env_ratio)
    if teacher_env_ratio >= 1.0:
        teacher_num_envs = num_envs
    elif teacher_env_ratio <= 0.0:
        teacher_num_envs = 0
    else:
        teacher_num_envs = max(int(num_envs * teacher_env_ratio), 1)
        teacher_num_envs = min(teacher_num_envs, num_envs - 1)
    student_num_envs = num_envs - teacher_num_envs
    teacher_env_idxs = torch.arange(teacher_num_envs, device=device, dtype=torch.long)
    student_env_idxs = torch.arange(teacher_num_envs, num_envs, device=device, dtype=torch.long)
    return teacher_num_envs, student_num_envs, teacher_env_idxs, student_env_idxs


def stratified_terrain_types(group_size, num_cols, device="cpu", seed=None):
    """Assign terrain columns so each column gets floor or ceil(group_size / num_cols) envs."""
    num_cols = int(num_cols)
    if group_size <= 0:
        return torch.zeros(0, device=device, dtype=torch.long)

    base = group_size // num_cols
    remainder = group_size % num_cols
    types_list = []
    for col in range(num_cols):
        count = base + (1 if col < remainder else 0)
        types_list.extend([col] * count)

    terrain_types = torch.tensor(types_list, device=device, dtype=torch.long)
    if seed is not None:
        generator = torch.Generator(device=device)
        generator.manual_seed(int(seed))
        perm = torch.randperm(group_size, generator=generator, device=device)
    else:
        perm = torch.randperm(group_size, device=device)
    return terrain_types[perm]


def stratified_terrain_types_for_fullmask(
    group_size, terrain_col_names, fullmask_terrain_dict, device="cpu", seed=None
):
    """Assign fullmask depth envs only on terrain columns configured for fullmask training."""
    if group_size <= 0:
        return torch.zeros(0, device=device, dtype=torch.long)

    weights = {str(k): float(v) for k, v in fullmask_terrain_dict.items() if float(v) > 0}
    if not weights:
        raise ValueError("fullmask_terrain_dict has no positive weights; cannot place fullmask envs.")

    cols_by_name = {}
    for col_idx, name in enumerate(terrain_col_names):
        if name in weights:
            cols_by_name.setdefault(name, []).append(col_idx)

    eligible_names = [name for name in weights if name in cols_by_name and len(cols_by_name[name]) > 0]
    if not eligible_names:
        raise ValueError(
            f"No terrain columns match fullmask_terrain_dict keys {list(weights.keys())}. "
            f"Available column names: {set(terrain_col_names)}"
        )

    total_w = sum(weights[name] for name in eligible_names)
    types_list = []
    counts_by_name = []
    for i, name in enumerate(eligible_names):
        if i == len(eligible_names) - 1:
            count = group_size - sum(counts_by_name)
        else:
            count = max(int(group_size * weights[name] / total_w), 0)
        counts_by_name.append(count)
    diff = group_size - sum(counts_by_name)
    if diff != 0:
        counts_by_name[-1] = max(counts_by_name[-1] + diff, 0)
    for name, count in zip(eligible_names, counts_by_name):
        if count <= 0:
            continue
        cols = cols_by_name[name]
        per_col_base = count // len(cols)
        per_col_rem = count % len(cols)
        for j, col in enumerate(cols):
            c = per_col_base + (1 if j < per_col_rem else 0)
            types_list.extend([col] * c)

    if len(types_list) < group_size:
        fallback_col = cols_by_name[eligible_names[0]][0]
        types_list.extend([fallback_col] * (group_size - len(types_list)))
    elif len(types_list) > group_size:
        types_list = types_list[:group_size]

    terrain_types = torch.tensor(types_list, device=device, dtype=torch.long)
    if seed is not None:
        generator = torch.Generator(device=device)
        generator.manual_seed(int(seed))
        perm = torch.randperm(group_size, generator=generator, device=device)
    else:
        perm = torch.randperm(group_size, device=device)
    return terrain_types[perm]
