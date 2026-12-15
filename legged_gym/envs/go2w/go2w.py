# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin


from time import time
import numpy as np
import os

from isaacgym.torch_utils import (
    get_axis_params,
    quat_apply,
    quat_from_euler_xyz,
    quat_mul,
    quat_rotate_inverse,
    quat_rotate,
    to_torch,
    torch_rand_float,
)
from isaacgym import gymtorch, gymapi, gymutil

import torch
import torch.nn.functional as F
from torch import Tensor

from legged_gym import LEGGED_GYM_ROOT_DIR
from legged_gym.envs.base.base_task import BaseTask
from legged_gym.utils.terrain import Terrain, build_col_terrain_names
from legged_gym.utils.math import quat_apply_yaw, wrap_to_pi
from legged_gym.utils.helpers import class_to_dict
from .go2w_config import Go2WParkourCfg

from tqdm import tqdm

from legged_gym.utils.warp_depth import WarpDepthCamera, compute_camera_local_quats
from rsl_rl.utils.cts_env import (
    compute_cts_env_split,
    stratified_terrain_types,
    stratified_terrain_types_for_fullmask,
)
from rsl_rl.utils.depth_mask_curriculum import DepthMaskCurriculum, split_depth_env_subsets


def _sample_point_uniform_in_sphere(radius: float) -> np.ndarray:
    """Uniform distribution inside a sphere of given radius [m]. Shape (3,)."""
    if radius <= 0:
        return np.zeros(3, dtype=np.float64)
    direction = np.random.randn(3)
    n = float(np.linalg.norm(direction))
    if n < 1e-12:
        direction = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        direction = direction / n
    u = np.random.uniform(0.0, 1.0)
    r = radius * (u ** (1.0 / 3.0))
    return direction * r


def euler_from_quaternion(quat_angle):
    """
    Convert a quaternion into euler angles (roll, pitch, yaw)
    roll is rotation around x in radians (counterclockwise)
    pitch is rotation around y in radians (counterclockwise)
    yaw is rotation around z in radians (counterclockwise)
    """
    x = quat_angle[:, 0]
    y = quat_angle[:, 1]
    z = quat_angle[:, 2]
    w = quat_angle[:, 3]
    t0 = +2.0 * (w * x + y * z)
    t1 = +1.0 - 2.0 * (x * x + y * y)
    roll_x = torch.atan2(t0, t1)

    t2 = +2.0 * (w * y - z * x)
    t2 = torch.clip(t2, -1, 1)
    pitch_y = torch.asin(t2)

    t3 = +2.0 * (w * z + x * y)
    t4 = +1.0 - 2.0 * (y * y + z * z)
    yaw_z = torch.atan2(t3, t4)

    return roll_x, pitch_y, yaw_z  # in radians


class Go2w(BaseTask):
    cfg: Go2WParkourCfg

    def __init__(self, cfg: Go2WParkourCfg, sim_params, physics_engine, sim_device, headless):
        """Parses the provided config file,
            calls create_sim() (which creates, simulation, terrain and environments),
            initilizes pytorch buffers used during training

        Args:
            cfg (Dict): Environment config file
            sim_params (gymapi.SimParams): simulation parameters
            physics_engine (gymapi.SimType): gymapi.SIM_PHYSX (must be PhysX)
            device_type (string): 'cuda' or 'cpu'
            device_id (int): 0, 1, ...
            headless (bool): Run without rendering if True
        """
        self.cfg = cfg
        self.sim_params = sim_params
        self.height_samples = None
        self.debug_viz = True
        self.init_done = False
        self._parse_cfg(self.cfg)
        super().__init__(self.cfg, sim_params, physics_engine, sim_device, headless)

        if not self.headless:
            self.set_camera(self.cfg.viewer.pos, self.cfg.viewer.lookat)
        self._init_buffers()
        self._prepare_reward_function()
        self.init_done = True
        self.global_counter = 0
        self.total_env_steps_counter = 0
        # Convert latency range in seconds to simulator substeps.
        latency_range_s = getattr(self.cfg.domain_rand, "latency_range", [0.0, 0.0])
        lat_min = int((latency_range_s[0] + 1e-8) / self.sim_params.dt)
        lat_max = int((latency_range_s[1] - 1e-8) / self.sim_params.dt) + 1
        # Clamp to [0, decimation] so latency stays within one policy step.
        lat_min = max(0, min(lat_min, self.cfg.control.decimation))
        lat_max = max(lat_min, min(lat_max, self.cfg.control.decimation))
        self.latency_range_steps = [lat_min, lat_max]
        self.training_iteration = None

        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        self.post_physics_step()

    def step(self, actions):
        """Apply actions, simulate, call self.post_physics_step()

        Args:
            actions (torch.Tensor): Tensor of shape (num_envs, num_actions_per_env)
        """
        actions = self.reindex(actions)

        actions.to(self.device)
        self.action_history_buf = torch.cat(
            [self.action_history_buf[:, 1:].clone(), actions[:, None, :].clone()], dim=1
        )

        self.global_counter += 1
        self.total_env_steps_counter += 1
        # Split action clipping: legs and wheels can use different ranges.
        # Keep backward compatibility by falling back to legacy clip_actions when
        # new fields are not present in config.
        legacy_clip = getattr(self.cfg.normalization, "clip_actions", 4.5)
        clip_legged_action = getattr(self.cfg.normalization, "clip_legged_action", legacy_clip)
        clip_wheel_action = getattr(self.cfg.normalization, "clip_wheel_action", legacy_clip)

        self.actions = actions.to(self.device).clone()
        if hasattr(self, "wheel_indices") and self.wheel_indices.numel() > 0:
            leg_mask = torch.ones(self.num_actions, dtype=torch.bool, device=self.device)
            leg_mask[self.wheel_indices] = False
            self.actions[:, leg_mask] = torch.clip(
                self.actions[:, leg_mask], -clip_legged_action, clip_legged_action
            )
            self.actions[:, self.wheel_indices] = torch.clip(
                self.actions[:, self.wheel_indices], -clip_wheel_action, clip_wheel_action
            )
        else:
            self.actions = torch.clip(self.actions, -clip_legged_action, clip_legged_action)
        action_latency_steps = None
        latency_on = getattr(self.cfg.domain_rand, "randomize_action_latency", False)
        # During training: enable latency only after action_latency_start_iteration (default 2000).
        start_it = getattr(self.cfg.domain_rand, "action_latency_start_iteration", 2000)
        ti = getattr(self, "training_iteration", None)
        if ti is not None and ti < start_it:
            latency_on = False
        if latency_on:
            # Per-env latency randomization (in simulator substeps).
            action_latency_steps = torch.randint(
                self.latency_range_steps[0],
                self.latency_range_steps[1] + 1,
                (self.num_envs,),
                device=self.device,
            )
        self.render()

        for _ in range(self.cfg.control.decimation):
            if action_latency_steps is not None:
                # Use previous policy action for early substeps per-env.
                delay_mask = (_ < action_latency_steps).unsqueeze(1)
                actions_for_torque = torch.where(delay_mask, self.last_actions, self.actions)
            else:
                actions_for_torque = self.actions
            self.torques = self._compute_torques(actions_for_torque).view(self.torques.shape)
            self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(self.torques))
            self.gym.simulate(self.sim)
            self.gym.fetch_results(self.sim, True)
            self.gym.refresh_dof_state_tensor(self.sim)
        self.post_physics_step()

        clip_obs = self.cfg.normalization.clip_observations
        self.obs_buf = torch.clip(self.obs_buf, -clip_obs, clip_obs)
        if self.privileged_obs_buf is not None:
            self.privileged_obs_buf = torch.clip(self.privileged_obs_buf, -clip_obs, clip_obs)
        self.extras["delta_yaw_ok"] = self.delta_yaw < 0.6
        scan_refresh = (
            self.cfg.terrain.measure_heights and self.global_counter % self.cfg.depth.update_interval == 0
        )
        self.extras["scan_frame_new"] = scan_refresh
        if self.cfg.depth.use_camera and scan_refresh:
            self.extras["depth"] = self.depth_buffer[:, -1]
            self.extras["depth_frame_new"] = True
            if hasattr(self, "depth_mask_curriculum") and self.depth_mask_curriculum is not None:
                self.extras["depth_mask_patch"] = self.depth_mask_curriculum.mask_patch.clone()
                self.extras["depth_is_fullmask"] = self.depth_mask_curriculum.is_fullmask.clone()
            else:
                self.extras["depth_mask_patch"] = None
                self.extras["depth_is_fullmask"] = None
        else:
            self.extras["depth"] = None
            self.extras["depth_frame_new"] = False
            self.extras["depth_mask_patch"] = None
            self.extras["depth_is_fullmask"] = None
        return self.obs_buf, self.privileged_obs_buf, self.rew_buf, self.reset_buf, self.extras

    def set_cts_depth_env_idxs(self, env_ids):
        self.cts_depth_env_idxs = env_ids.to(self.device).long()
        if self.use_warp_depth and hasattr(self, "warp_depth_cam"):
            warp_n = (
                len(self.cts_warp_depth_env_idxs)
                if hasattr(self, "cts_warp_depth_env_idxs") and self.cts_warp_depth_env_idxs is not None
                else len(self.cts_depth_env_idxs)
            )
            if warp_n > self.warp_depth_cam.num_envs:
                raise ValueError(
                    "CTS Warp depth env count exceeds WarpDepthCamera batch: "
                    f"{warp_n} > {self.warp_depth_cam.num_envs}. "
                    "Enable full_depth_actor_after_iter preallocation or keep CTS depth env count consistent."
                )
        if hasattr(self, "depth_buffer") and self.depth_buffer.shape[0] != len(self.cts_depth_env_idxs):
            self.depth_buffer = torch.zeros(
                len(self.cts_depth_env_idxs),
                self.cfg.depth.buffer_len,
                self.cfg.depth.resized[1],
                self.cfg.depth.resized[0],
                device=self.device,
            )
        self._setup_cts_depth_index_maps()

    def _cts_scheduled_full_depth_enabled(self):
        after = getattr(getattr(self.cfg, "cts", None), "full_depth_actor_after_iter", None)
        return after is not None and int(after) > 0

    def _cts_full_depth_from_start(self):
        """Resume / depth-only profile: layout all envs as warp+depth from env creation."""
        if not self._cts_scheduled_full_depth_enabled():
            return False
        after = int(getattr(self.cfg.cts, "full_depth_actor_after_iter", 0) or 0)
        return after <= 1

    def _warp_camera_locals_for_envs(self, warp_env_ids: Tensor):
        """Per-env camera offset [N,3] and local quat [N,4] aligned with warp_env_ids."""
        n = int(warp_env_ids.numel())
        if n == 0:
            empty3 = warp_env_ids.new_zeros(0, 3)
            empty4 = warp_env_ids.new_zeros(0, 4)
            return empty3, empty4

        offset = self.cam_local_offset
        quats = self.warp_cam_local_quats
        if offset.dim() == 1:
            cam_local_offset_rep = offset.unsqueeze(0).expand(n, -1)
        elif offset.shape[0] == self.num_envs:
            cam_local_offset_rep = offset[warp_env_ids]
        else:
            slots = self.warp_env_global_to_slot[warp_env_ids]
            cam_local_offset_rep = offset[slots]

        if quats.shape[0] == self.num_envs:
            cam_local_quat = quats[warp_env_ids]
        elif quats.shape[0] == n:
            cam_local_quat = quats
        else:
            slots = self.warp_env_global_to_slot[warp_env_ids]
            cam_local_quat = quats[slots]
        return cam_local_offset_rep, cam_local_quat

    def _get_cts_depth_env_idxs(self):
        """Global env ids for the depth-student block (matches ParkourCTS.depth_env_idxs)."""
        if not getattr(getattr(self.cfg, "cts", None), "enabled", False):
            return torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        depth_count = self._get_cts_depth_env_count()
        return self._get_cts_student_env_idxs()[:depth_count]

    def _get_cts_depth_env_count(self):
        if not getattr(getattr(self.cfg, "cts", None), "enabled", False):
            return self.num_envs
        _, student_num_envs, _, _ = compute_cts_env_split(
            self.num_envs,
            getattr(self.cfg.cts, "teacher_env_ratio", 0.875),
            self.device,
        )
        return min(
            student_num_envs,
            getattr(self.cfg.cts, "max_student_envs_with_depth", student_num_envs),
        )

    def _get_cts_warp_depth_env_count(self):
        """Env count for WarpDepthCamera: preallocate all envs when full-depth schedule is enabled."""
        if self._cts_scheduled_full_depth_enabled():
            return self.num_envs
        depth_count = self._get_cts_depth_env_count()
        if not getattr(getattr(self.cfg, "cts", None), "enabled", False):
            return depth_count
        clear_frac = getattr(self.cfg.cts, "depth_clear_fraction", 2.0 / 3.0)
        n_clear = int(round(depth_count * clear_frac))
        return max(0, min(n_clear, depth_count))

    def activate_full_depth_actor_mode(self):
        """Switch all envs to warp depth + depth-actor path (phase 2 after full_depth_actor_after_iter)."""
        if getattr(self, "_full_depth_actor_active", False):
            return False
        if not self.cfg.depth.use_camera:
            raise RuntimeError("activate_full_depth_actor_mode requires depth.use_camera=True")

        all_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        old_depth_idxs = (
            self.cts_depth_env_idxs.clone()
            if hasattr(self, "cts_depth_env_idxs") and self.cts_depth_env_idxs is not None
            else self._get_cts_depth_env_idxs()
        )
        old_buf = self.depth_buffer
        old_buffer_idx = self.depth_env_buffer_idx.clone() if hasattr(self, "depth_env_buffer_idx") else None

        new_buf = torch.zeros(
            self.num_envs,
            self.cfg.depth.buffer_len,
            self.cfg.depth.resized[1],
            self.cfg.depth.resized[0],
            device=self.device,
        )
        if old_buf is not None and old_buffer_idx is not None:
            for gid in old_depth_idxs.tolist():
                row = int(old_buffer_idx[gid].item())
                if row >= 0 and row < old_buf.shape[0]:
                    new_buf[gid] = old_buf[row]
        self.depth_buffer = new_buf

        self.cts_depth_env_idxs = all_ids
        self.depth_env_idxs = all_ids
        self.cts_warp_depth_env_idxs = all_ids.clone()
        self.depth_clear_env_idxs = all_ids.clone()
        self.depth_fullmask_env_idxs = all_ids.new_zeros(0)
        self._full_depth_actor_active = True

        if hasattr(self, "depth_mask_curriculum") and self.depth_mask_curriculum is not None:
            self.depth_mask_curriculum.expand_to_all_envs(all_ids)

        old_slot = self.warp_env_global_to_slot.clone() if hasattr(self, "warp_env_global_to_slot") else None
        old_quats = self.warp_cam_local_quats
        old_offset = self.cam_local_offset
        config = self.cfg.depth
        default_angle = 0.5 * (float(config.angle[0]) + float(config.angle[1]))
        default_pos = torch.tensor(config.position, dtype=torch.float32, device=self.device)

        self._warp_camera_env_mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self.warp_env_global_to_slot = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        new_quats = torch.zeros(self.num_envs, 4, device=self.device)
        new_offset = torch.zeros(self.num_envs, 3, device=self.device)
        for gid in range(self.num_envs):
            slot = int(old_slot[gid].item()) if old_slot is not None and old_slot[gid] >= 0 else -1
            if slot >= 0 and old_quats is not None and slot < old_quats.shape[0]:
                new_quats[gid] = old_quats[slot]
            else:
                new_quats[gid] = compute_camera_local_quats(np.array([default_angle])).to(self.device)[0]
            if slot >= 0 and old_offset is not None and old_offset.dim() == 2 and slot < old_offset.shape[0]:
                new_offset[gid] = old_offset[slot]
            elif old_offset is not None and old_offset.dim() == 1:
                new_offset[gid] = old_offset
            else:
                new_offset[gid] = default_pos
        self.warp_cam_local_quats = new_quats
        self.cam_local_offset = new_offset
        self._setup_cts_depth_index_maps()
        print(
            f"[Go2W] full_depth_actor ACTIVE: warp+depth for all {self.num_envs} envs "
            f"(was depth={old_depth_idxs.numel()})"
        )
        return True

    def _setup_cts_depth_index_maps(self):
        """Global env id -> depth_buffer row; warp-only camera mask and slot indices."""
        if not hasattr(self, "cts_depth_env_idxs") or self.cts_depth_env_idxs is None:
            return
        depth_idxs = self.cts_depth_env_idxs
        self.depth_env_buffer_idx = torch.full(
            (self.num_envs,),
            -1,
            dtype=torch.long,
            device=self.device,
        )
        for buf_i, gid in enumerate(depth_idxs.tolist()):
            self.depth_env_buffer_idx[gid] = buf_i

        if hasattr(self, "cts_warp_depth_env_idxs") and self.cts_warp_depth_env_idxs is not None:
            warp_idxs = self.cts_warp_depth_env_idxs
        else:
            warp_idxs = depth_idxs
            self.cts_warp_depth_env_idxs = depth_idxs.clone()

        self._warp_camera_env_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        if warp_idxs.numel() > 0:
            self._warp_camera_env_mask[warp_idxs] = True
        self.warp_env_global_to_slot = torch.full(
            (self.num_envs,),
            -1,
            dtype=torch.long,
            device=self.device,
        )
        for slot, gid in enumerate(warp_idxs.tolist()):
            self.warp_env_global_to_slot[gid] = slot

    def _get_warp_depth_env_ids(self):
        if hasattr(self, "cts_warp_depth_env_idxs") and self.cts_warp_depth_env_idxs is not None:
            return self.cts_warp_depth_env_idxs
        return self._get_depth_env_ids()

    def _get_cts_student_env_idxs(self):
        if hasattr(self, "student_env_idxs"):
            return self.student_env_idxs
        _, _, _, student_env_idxs = compute_cts_env_split(
            self.num_envs,
            getattr(self.cfg.cts, "teacher_env_ratio", 0.875),
            self.device,
        )
        return student_env_idxs

    def _get_depth_env_ids(self):
        if hasattr(self, "cts_depth_env_idxs"):
            return self.cts_depth_env_idxs
        if getattr(getattr(self.cfg, "cts", None), "enabled", False):
            depth_count = self._get_cts_depth_env_count()
            self.cts_depth_env_idxs = self._get_cts_student_env_idxs()[:depth_count]
            return self.cts_depth_env_idxs
        return torch.arange(self.num_envs, device=self.device)

    def get_history_observations(self):
        return self.obs_history_buf

    def normalize_depth_image(self, depth_image):
        depth_image = depth_image * -1
        depth_image = (depth_image - self.cfg.depth.near_clip) / (
            self.cfg.depth.far_clip - self.cfg.depth.near_clip
        ) - 0.5
        return depth_image

    def _depth_buffer_rows(self, env_ids: Tensor) -> Tensor:
        """Map global env ids to depth_buffer row indices (vectorized)."""
        if not hasattr(self, "depth_env_buffer_idx"):
            self._setup_cts_depth_index_maps()
        if not hasattr(self, "depth_env_buffer_idx"):
            # Non-CTS camera mode stores one depth row per global env, so its
            # mapping is the identity. Keep this fallback for the very first
            # render in case buffer initialization order changes again.
            if hasattr(self, "depth_buffer") and self.depth_buffer.shape[0] == self.num_envs:
                return env_ids
            raise RuntimeError(
                "Depth buffer index map is unavailable for a compact depth buffer; "
                "initialize depth env ids before rendering."
            )
        rows = self.depth_env_buffer_idx[env_ids]
        if (rows < 0).any():
            bad_env_ids = env_ids[rows < 0]
            raise RuntimeError(
                "Warp depth attempted to write envs that have no depth-buffer row: "
                f"{bad_env_ids[:16].tolist()}"
            )
        return rows

    def _process_depth_image_batch(self, raw_depth: Tensor) -> Tensor:
        """Crop → noise → clip → resize → normalize on GPU. raw_depth: [N, H, W]."""
        depth = raw_depth[:, :-2, :]
        dis_noise = float(getattr(self.cfg.depth, "dis_noise", 0.0))
        if dis_noise > 0.0:
            depth = depth + dis_noise * 2.0 * (
                torch.rand(depth.shape[0], 1, 1, device=depth.device, dtype=depth.dtype) - 0.5
            )
        depth = torch.clip(depth, -self.cfg.depth.far_clip, -self.cfg.depth.near_clip)
        out_h, out_w = self.cfg.depth.resized[1], self.cfg.depth.resized[0]
        depth = F.interpolate(
            depth.unsqueeze(1),
            size=(out_h, out_w),
            mode="bicubic",
            align_corners=False,
        ).squeeze(1)
        depth = depth * -1.0
        depth = (depth - self.cfg.depth.near_clip) / (
            self.cfg.depth.far_clip - self.cfg.depth.near_clip
        ) - 0.5
        return depth

    def _write_depth_buffer_batch(self, env_ids: Tensor, processed: Tensor) -> None:
        """Vectorized depth_buffer roll / init write. processed: [N, H, W]."""
        buffer_rows = self._depth_buffer_rows(env_ids)
        init_mask = self.episode_length_buf[env_ids] <= 1
        buf_len = self.cfg.depth.buffer_len

        if init_mask.any():
            init_rows = buffer_rows[init_mask]
            init_frames = processed[init_mask]
            self.depth_buffer[init_rows] = init_frames.unsqueeze(1).repeat(1, buf_len, 1, 1)

        cont_mask = ~init_mask
        if cont_mask.any():
            cont_rows = buffer_rows[cont_mask]
            cont_frames = processed[cont_mask].unsqueeze(1)
            prev = self.depth_buffer[cont_rows]
            self.depth_buffer[cont_rows] = torch.cat([prev[:, 1:], cont_frames], dim=1)

    def process_depth_image(self, depth_image, env_id):
        # IGE path: single-frame batch post-process (env_id unused, kept for API compat).
        return self._process_depth_image_batch(depth_image.unsqueeze(0)).squeeze(0)

    def crop_depth_image(self, depth_image):
        # Keep full width before resizing; cfg.depth.resized controls the final encoder input.
        return depth_image[:-2, :]

    def _depth_training_iteration(self):
        ti = getattr(self, "training_iteration", None)
        return int(ti) if ti is not None else 0

    def _apply_zero_velocity_command_curriculum(self):
        """Iteration-based lin_vel_x sampling when zero_vel_curriculum is enabled."""
        if not getattr(self.cfg.commands, "zero_vel_curriculum", False):
            return
        it = self._depth_training_iteration()
        switch_iter = int(getattr(self.cfg.commands, "zero_vel_switch_iter", 5000))
        if it < switch_iter:
            phase = getattr(self.cfg.commands, "phase1_ranges", None)
            phase_id = 1
        else:
            phase = getattr(self.cfg.commands, "phase2_ranges", None)
            phase_id = 2
        if phase is not None:
            self.command_ranges["lin_vel_x"] = list(phase.lin_vel_x)
        self.zero_vel_cmd_phase = phase_id
        self.zero_vel_cmd_iter = it

    def _init_depth_mask_curriculum(self):
        if not getattr(getattr(self.cfg, "cts", None), "enabled", False):
            self.depth_mask_curriculum = None
            return
        if not getattr(self.cfg.cts, "use_depth_mask_curriculum", True):
            self.depth_mask_curriculum = None
            return
        if not hasattr(self, "depth_env_idxs") or self.depth_env_idxs is None:
            self.depth_mask_curriculum = None
            return
        mask_cfg = self.cfg.depth.mask
        self.depth_mask_curriculum = DepthMaskCurriculum(
            self.depth_env_idxs,
            self.depth_clear_env_idxs,
            self.depth_fullmask_env_idxs,
            self.terrain_types,
            self.terrain_col_names,
            mask_cfg,
            self.device,
            seed=getattr(self.cfg, "seed", None),
            terrain_levels=self.terrain_levels,
            num_terrain_rows=self.cfg.terrain.num_rows,
        )
        self.depth_mask_curriculum.set_terrain_col_names(self.terrain_col_names)

    def update_depth_buffer(self):
        if not self.cfg.depth.use_camera:
            return

        if self.global_counter % self.cfg.depth.update_interval != 0:
            return

        iteration = self._depth_training_iteration()
        if hasattr(self, "depth_mask_curriculum") and self.depth_mask_curriculum is not None:
            if iteration >= self.depth_mask_curriculum.switch_iter:
                self.depth_mask_curriculum.assign_buckets_if_needed()
            self.depth_mask_curriculum.resample_masks_for_frame(
                iteration, sim_time_s=float(self.global_counter * self.dt)
            )
        # Warp render set is derived from current curriculum fullmask state.
        if self.use_warp_depth:
            self._update_depth_buffer_warp()
        else:
            self._update_depth_buffer_ige(self._get_warp_depth_env_ids())

    def _update_depth_buffer_ige(self, env_ids):
        """Original Isaac Gym camera path (per-env Python loop)."""
        self.gym.step_graphics(self.sim)
        self.gym.render_all_camera_sensors(self.sim)
        self.gym.start_access_image_tensors(self.sim)

        use_buf_map = hasattr(self, "depth_env_buffer_idx")
        for i, env_id in enumerate(env_ids.tolist()):
            buffer_i = int(self.depth_env_buffer_idx[env_id].item()) if use_buf_map else i
            depth_image_ = self.gym.get_camera_image_gpu_tensor(
                self.sim,
                self.envs[env_id],
                self.cam_handles[env_id],
                gymapi.IMAGE_DEPTH,
            )
            depth_image = gymtorch.wrap_tensor(depth_image_)
            depth_image = self.process_depth_image(depth_image, env_id)

            init_flag = self.episode_length_buf <= 1
            if init_flag[env_id]:
                self.depth_buffer[buffer_i] = torch.stack(
                    [depth_image] * self.cfg.depth.buffer_len,
                    dim=0,
                )
            else:
                self.depth_buffer[buffer_i] = torch.cat(
                    [self.depth_buffer[buffer_i, 1:], depth_image.to(self.device).unsqueeze(0)],
                    dim=0,
                )

        self.gym.end_access_image_tensors(self.sim)

    def _update_depth_buffer_warp(self):
        """Warp-accelerated path for depth-clear envs only (fullmask never renders)."""
        warp_env_ids = self._get_warp_depth_env_ids()
        if warp_env_ids.numel() == 0:
            return

        body_pos = self.root_states[warp_env_ids, :3]
        body_quat = self.root_states[warp_env_ids, 3:7]
        cam_local_offset_rep, cam_local_quat = self._warp_camera_locals_for_envs(warp_env_ids)
        cam_world_pos = body_pos + quat_rotate(body_quat, cam_local_offset_rep)
        cam_world_quat = quat_mul(body_quat, cam_local_quat)

        raw_depth = self.warp_depth_cam.render(cam_world_pos, cam_world_quat)
        processed = self._process_depth_image_batch(raw_depth)
        self._write_depth_buffer_batch(warp_env_ids, processed)

    def _update_goals(self):
        delay_steps = self.cfg.env.reach_goal_delay / self.dt
        last_goal_idx = self.env_goal_count - 1
        flat_terrain_idx = int(getattr(self.cfg.commands, "flat_terrain_idx", 17))
        flat_mask = self.env_class.to(dtype=torch.long) == flat_terrain_idx
        waypoint_mask = ~flat_mask

        # Advance only after holding the current waypoint; never index past the last one.
        next_flag = self.reach_goal_timer > delay_steps
        can_advance = self.cur_goal_idx < last_goal_idx
        advance = next_flag & can_advance & waypoint_mask
        self.cur_goal_idx[advance] += 1
        self.reach_goal_timer[advance] = 0

        # Re-gather goals after idx change so "reached" uses the active waypoint, not the previous one.
        self.cur_goals = self._gather_cur_goals()
        self.next_goals = self._gather_cur_goals(future=1)
        self.reached_goal_ids = (
            torch.norm(self.root_states[:, :2] - self.cur_goals[:, :2], dim=1)
            < self.cfg.env.next_goal_threshold
        ) & waypoint_mask
        self.reach_goal_timer[self.reached_goal_ids] += 1

        # Success: enter the last waypoint threshold and end immediately (no extra hold).
        final_goal_reached = self.reached_goal_ids & (self.cur_goal_idx >= last_goal_idx)
        self.cur_goal_idx[final_goal_reached] = self.env_goal_count[final_goal_reached]
        self.reach_goal_timer[final_goal_reached] = 0

        self.target_pos_rel = self.cur_goals[:, :2] - self.root_states[:, :2]
        self.next_target_pos_rel = self.next_goals[:, :2] - self.root_states[:, :2]

        norm = torch.norm(self.target_pos_rel, dim=-1, keepdim=True)
        target_vec_norm = self.target_pos_rel / (norm + 1e-5)
        self.target_yaw = torch.atan2(target_vec_norm[:, 1], target_vec_norm[:, 0])

        # parkour_flat uses a sampled world-frame heading instead of waypoints.
        # A unit vector is sufficient because tracking_goal_vel normalizes it.
        if flat_mask.any():
            flat_heading = self.commands[flat_mask, 3]
            flat_direction = torch.stack((torch.cos(flat_heading), torch.sin(flat_heading)), dim=-1)
            self.target_pos_rel[flat_mask] = flat_direction
            self.next_target_pos_rel[flat_mask] = flat_direction
            self.target_yaw[flat_mask] = flat_heading

    def _flat_progress(self):
        """Forward progress from the flat spawn line to the sub-terrain end."""
        spawn_offset = float(getattr(self.cfg.commands, "flat_spawn_x_offset", 1.0))
        usable_length = max(float(self.cfg.terrain.terrain_length) - spawn_offset, 1e-5)
        return torch.clamp(
            (self.root_states[:, 0] - self.env_origins[:, 0]) / usable_length,
            min=0.0,
            max=1.0,
        )

    def _update_flat_progress(self):
        flat_terrain_idx = int(getattr(self.cfg.commands, "flat_terrain_idx", 17))
        flat_mask = self.env_class.to(dtype=torch.long) == flat_terrain_idx
        if flat_mask.any():
            progress = self._flat_progress()
            self.flat_episode_max_progress[flat_mask] = torch.maximum(
                self.flat_episode_max_progress[flat_mask], progress[flat_mask]
            )

    def _apply_flat_heading_boundary_guard(self):
        """Ban only the heading direction that would leave the flat track."""
        flat_terrain_idx = int(getattr(self.cfg.commands, "flat_terrain_idx", 17))
        flat_mask = self.env_class.to(dtype=torch.long) == flat_terrain_idx
        if not flat_mask.any():
            return

        # Start from the sampled heading every step. Near a side boundary, keep
        # the inward turn available and ban only the outward one. In world axes
        # the track follows +x, so +heading points toward +y (left) and
        # -heading points toward -y (right). The terminal end is success.
        self.commands[flat_mask, 3] = self.flat_sampled_heading[flat_mask]
        edge_margin = float(getattr(self.cfg.commands, "flat_edge_margin", 0.5))
        local_x = self.root_states[:, 0] - self.env_origins[:, 0]
        local_y = self.root_states[:, 1] - self.env_origins[:, 1]
        side_limit = 0.5 * self.cfg.terrain.terrain_width - edge_margin
        near_left_edge = local_y > side_limit
        near_right_edge = local_y < -side_limit
        near_start_edge = local_x < edge_margin
        left_guard = flat_mask & near_left_edge
        right_guard = flat_mask & near_right_edge
        start_guard = flat_mask & near_start_edge
        self.commands[left_guard, 3] = torch.clamp(self.commands[left_guard, 3], max=0.0)
        self.commands[right_guard, 3] = torch.clamp(self.commands[right_guard, 3], min=0.0)
        self.commands[start_guard, 3] = 0.0

    def post_physics_step(self):
        """check terminations, compute observations and rewards
        calls self._post_physics_step_callback() for common computations
        calls self._draw_debug_vis() if needed
        """
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_force_sensor_tensor(self.sim)

        self.episode_length_buf += 1
        self.common_step_counter += 1

        # prepare quantities
        self.base_quat[:] = self.root_states[:, 3:7]
        self.base_lin_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.base_ang_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        self.projected_gravity[:] = quat_rotate_inverse(self.base_quat, self.gravity_vec)
        self.base_lin_acc = (self.root_states[:, 7:10] - self.last_root_vel[:, :3]) / self.dt

        self.roll, self.pitch, self.yaw = euler_from_quaternion(self.base_quat)

        contact = torch.norm(self.contact_forces[:, self.feet_indices], dim=-1) > 2.0
        self.contact_filt = torch.logical_or(contact, self.last_contacts)
        self.last_contacts = contact

        # self._update_jump_schedule()
        self._post_physics_step_callback()
        self._update_goals()
        self._update_flat_progress()

        # compute observations, rewards, resets, ...
        self.check_termination()
        self.compute_reward()
        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.reset_idx(env_ids)

        self.cur_goals = self._gather_cur_goals()
        self.next_goals = self._gather_cur_goals(future=1)

        self.update_depth_buffer()

        self.compute_observations()  # in some cases a simulation step might be required to refresh some obs (for example body positions)

        self.last_actions[:] = self.actions[:]
        self.last_dof_vel[:] = self.dof_vel[:]
        self.last_torques[:] = self.torques[:]
        self.last_root_vel[:] = self.root_states[:, 7:13]

        if self.viewer and self.enable_viewer_sync and self.debug_viz:
            self.gym.clear_lines(self.viewer)
            self._draw_height_samples()
            if getattr(self.cfg.viewer, "show_waypoints", True):
                self._draw_goals()
            if getattr(self.cfg.viewer, "show_feet_points", False):
                self._draw_feet()

    def reindex_feet(self, vec):
        # Match the foot order FR, FL, RR, RL to FL, FR, RL, RR.
        return vec[:, [1, 0, 3, 2]]

    def reindex(self, vec):
        if vec.shape[-1] == 12:
            return vec[:, [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]]
        elif vec.shape[-1] == 16:
            return vec
        else:
            return vec

    def check_termination(self):
        """Check if environments need to be reset"""
        self.reset_buf = torch.zeros((self.num_envs,), dtype=torch.bool, device=self.device)
        contact_termination = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # Contact-based termination on configured bodies (e.g. base/head).
        if self.termination_contact_indices.numel() > 0:
            contact_termination = torch.any(
                torch.norm(self.contact_forces[:, self.termination_contact_indices, :], dim=-1) > 1.0,
                dim=1,
            )
            self.reset_buf |= contact_termination
        roll_cutoff = torch.abs(self.roll) > 1.5
        pitch_cutoff = torch.abs(self.pitch) > 1.5
        flat_terrain_idx = int(getattr(self.cfg.commands, "flat_terrain_idx", 17))
        flat_mask = self.env_class.to(dtype=torch.long) == flat_terrain_idx
        reach_goal_cutoff = (self.cur_goal_idx >= self.env_goal_count) & ~flat_mask
        flat_success_cutoff = flat_mask & (
            self.flat_episode_max_progress >= float(getattr(self.cfg.commands, "flat_success_progress", 0.90))
        )
        height_cutoff = self.root_states[:, 2] < -0.25
        episode_timeout = self.episode_length_buf > self.max_episode_length

        self.time_out_buf = episode_timeout  # no terminal reward for time-outs
        self.time_out_buf |= reach_goal_cutoff | flat_success_cutoff

        self.reset_buf |= self.time_out_buf
        self.reset_buf |= roll_cutoff
        self.reset_buf |= pitch_cutoff
        self.reset_buf |= height_cutoff

        if getattr(self, "_log_curriculum_diag", False):
            self._term_contact = contact_termination
            self._term_roll_pitch = roll_cutoff | pitch_cutoff
            self._term_height = height_cutoff
            self._term_timeout = episode_timeout & ~(reach_goal_cutoff | flat_success_cutoff)

    def _build_episode_info(self, env_ids):
        info = {}
        for key in self.episode_sums.keys():
            info["rew_" + key] = torch.mean(self.episode_sums[key][env_ids]) / self.max_episode_length_s
        if self.cfg.terrain.curriculum:
            info["terrain_level"] = torch.mean(self.terrain_levels[env_ids].float())
        if self.cfg.commands.curriculum:
            info["max_command_x"] = self.command_ranges["lin_vel_x"][1]
        if getattr(self.cfg.commands, "zero_vel_curriculum", False):
            info["zero_vel_cmd_phase"] = float(getattr(self, "zero_vel_cmd_phase", 1))
            info["zero_vel_cmd_iter"] = float(getattr(self, "zero_vel_cmd_iter", 0))
            info["command_lin_vel_x_min"] = float(self.command_ranges["lin_vel_x"][0])
            info["command_lin_vel_x_max"] = float(self.command_ranges["lin_vel_x"][1])
        if getattr(self, "_log_curriculum_diag", False):
            for key, buf in self.episode_diag.items():
                info[key] = torch.mean(buf[env_ids].float())
        return info

    def reset_idx(self, env_ids):
        """Reset some environments.
            Calls self._reset_dofs(env_ids), self._reset_root_states(env_ids), and self._resample_commands(env_ids)
            [Optional] calls self._update_terrain_curriculum(env_ids), self.update_command_curriculum(env_ids) and
            Logs episode info
            Resets some buffers

        Args:
            env_ids (list[int]): List of environment ids which must be reset
        """
        if len(env_ids) == 0:
            return
        # update curriculum
        if self.cfg.terrain.curriculum:
            self._update_terrain_curriculum(env_ids)
        # avoid updating command curriculum at each step since the maximum command is common to all envs
        if self.cfg.commands.curriculum and (self.common_step_counter % self.max_episode_length == 0):
            self.update_command_curriculum(env_ids)

        # reset robot states
        self._reset_dofs(env_ids)
        self._reset_root_states(env_ids)
        self._resample_commands(env_ids)
        self._apply_flat_heading_boundary_guard()
        self.gym.simulate(self.sim)
        self.gym.fetch_results(self.sim, True)
        self.gym.refresh_rigid_body_state_tensor(self.sim)

        # reset buffers
        self.last_actions[env_ids] = 0.0
        self.last_dof_vel[env_ids] = 0.0
        self.last_torques[env_ids] = 0.0
        self.last_root_vel[:] = 0.0
        self.feet_air_time[env_ids] = 0.0
        self.reset_buf[env_ids] = 1
        self.obs_history_buf[env_ids, :, :] = 0.0
        self.contact_buf[env_ids, :, :] = 0.0
        self.action_history_buf[env_ids, :, :] = 0.0
        self.cur_goal_idx[env_ids] = 0
        self.reach_goal_timer[env_ids] = 0
        self.flat_episode_max_progress[env_ids] = 0.0

        if (
            self.use_warp_depth
            and getattr(self.cfg.depth, "randomize_camera_position", False)
            and getattr(self.cfg.depth, "resample_camera_position_on_reset", True)
        ):
            self._resample_warp_camera_local_positions(env_ids)

        # fill extras (aggregate + optional CTS teacher/student split)
        self.extras["episode"] = self._build_episode_info(env_ids)
        if (
            getattr(getattr(self.cfg, "cts", None), "enabled", False)
            and getattr(self, "teacher_env_idxs", None) is not None
        ):
            teacher_ids = env_ids[torch.isin(env_ids, self.teacher_env_idxs)]
            student_ids = env_ids[torch.isin(env_ids, self.student_env_idxs)]
            if len(teacher_ids) > 0:
                self.extras["episode_teacher"] = self._build_episode_info(teacher_ids)
            if len(student_ids) > 0:
                self.extras["episode_student"] = self._build_episode_info(student_ids)
            if getattr(self, "depth_env_idxs", None) is not None and len(self.depth_env_idxs) > 0:
                depth_ids = env_ids[torch.isin(env_ids, self.depth_env_idxs)]
                if len(depth_ids) > 0:
                    self.extras["episode_depth"] = self._build_episode_info(depth_ids)
        for key in self.episode_sums.keys():
            self.episode_sums[key][env_ids] = 0.0
        self.episode_length_buf[env_ids] = 0
        # send timeout info to the algorithm
        if self.cfg.env.send_timeouts:
            self.extras["time_outs"] = self.time_out_buf

    def compute_reward(self):
        """Compute rewards
        Calls each reward function which had a non-zero scale (processed in self._prepare_reward_function())
        adds each terms to the episode sums and to the total reward
        """
        self.rew_buf[:] = 0.0
        for i in range(len(self.reward_functions)):
            name = self.reward_names[i]
            rew = self.reward_functions[i]() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew
        if self.cfg.rewards.only_positive_rewards:
            self.rew_buf[:] = torch.clip(self.rew_buf[:], min=0.0)

        # add termination reward after clipping
        if "termination" in self.reward_scales:
            rew = self._reward_termination() * self.reward_scales["termination"]
            self.rew_buf += rew
            self.episode_sums["termination"] += rew

    def compute_observations(self):
        """
        Build the Go2W observation with wheel positions and wheel position errors set to zero.
        """
        imu_obs = torch.stack((self.roll, self.pitch), dim=1)

        if self.global_counter % 5 == 0:
            self.delta_yaw = wrap_to_pi(self.target_yaw - self.yaw)

        dof_pos_for_obs = self.dof_pos.clone()
        dof_pos_for_obs[:, self.wheel_indices] = 0

        dof_err = self.dof_pos - self.default_dof_pos_all
        dof_err[:, self.wheel_indices] = 0

        if getattr(self.cfg.env, "use_terrain_obs_flags", True):
            terrain_flag_non_flat = (self.env_class != 17).float()[:, None]
            terrain_flag_flat = (self.env_class == 17).float()[:, None]
        else:
            terrain_flag_non_flat = torch.zeros(self.num_envs, 1, device=self.device)
            terrain_flag_flat = torch.zeros(self.num_envs, 1, device=self.device)

        obs_buf = torch.cat(
            (
                self.base_ang_vel * self.obs_scales.ang_vel,
                imu_obs,  # [num_envs, 2] roll, pitch
                self.delta_yaw[:, None],
                self.commands[:, 0:1],
                terrain_flag_non_flat,  # [num_envs, 1] terrain flag slot 1
                terrain_flag_flat,  # [num_envs, 1] terrain flag slot 2
                dof_err * self.obs_scales.dof_pos,
                self.dof_vel * self.obs_scales.dof_vel,
                self.action_history_buf[:, -1],
            ),
            dim=-1,
        )

        priv_explicit = self.base_lin_vel * self.obs_scales.lin_vel
        priv_latent = torch.cat(
            (
                self.mass_params_tensor,
                self.friction_coeffs_tensor,
                self.motor_strength[0] - 1,
                self.motor_strength[1] - 1,
                self.reindex_feet(self.contact_filt.float() - 0.5),
            ),
            dim=-1,
        )

        if self.cfg.terrain.measure_heights:
            heights = torch.clip(self.root_states[:, 2].unsqueeze(1) - 0.3 - self.measured_heights, -1, 1.0)
            # DEBUG/ablation: force terrain scan observations to zero globally.
            # heights = torch.zeros_like(self.measured_heights)
            self.obs_buf = torch.cat(
                [obs_buf, heights, priv_explicit, priv_latent, self.obs_history_buf.view(self.num_envs, -1)],
                dim=-1,
            )
        else:
            self.obs_buf = torch.cat(
                [obs_buf, priv_explicit, priv_latent, self.obs_history_buf.view(self.num_envs, -1)], dim=-1
            )

        self.obs_history_buf = torch.where(
            (self.episode_length_buf <= 1)[:, None, None],
            torch.stack([obs_buf] * self.cfg.env.history_len, dim=1),
            torch.cat([self.obs_history_buf[:, 1:], obs_buf.unsqueeze(1)], dim=1),
        )

        self.contact_buf = torch.where(
            (self.episode_length_buf <= 1)[:, None, None],
            torch.stack([self.contact_filt.float()] * self.cfg.env.contact_buf_len, dim=1),
            torch.cat([self.contact_buf[:, 1:], self.contact_filt.float().unsqueeze(1)], dim=1),
        )

    def get_noisy_measurement(self, x, scale):
        if self.cfg.noise.add_noise:
            x = x + (2.0 * torch.rand_like(x) - 1) * scale * self.cfg.noise.noise_level
        return x

    def create_sim(self):
        """Creates simulation, terrain and evironments"""
        self.up_axis_idx = 2  # 2 for z, 1 for y -> adapt gravity accordingly
        self.use_warp_depth = self.cfg.depth.use_camera and getattr(self.cfg.depth, "use_warp", False)
        if (self.cfg.depth.use_camera and not self.use_warp_depth) or getattr(
            self.cfg, "capture_rgb_camera", False
        ):
            self.graphics_device_id = self.sim_device_id  # required in headless mode
        self.sim = self.gym.create_sim(
            self.sim_device_id, self.graphics_device_id, self.physics_engine, self.sim_params
        )
        mesh_type = self.cfg.terrain.mesh_type
        start = time()
        print("*" * 80)
        print("Start creating ground...")
        if mesh_type in ["heightfield", "trimesh"]:
            self.terrain = Terrain(self.cfg.terrain, self.num_envs)
        if mesh_type == "plane":
            self._create_ground_plane()
        elif mesh_type == "heightfield":
            self._create_heightfield()
        elif mesh_type == "trimesh":
            self._create_trimesh()
        elif mesh_type is not None:
            raise ValueError(
                "Terrain mesh type not recognised. Allowed types are [None, plane, heightfield, trimesh]"
            )
        print("Finished creating ground. Time taken {:.2f} s".format(time() - start))
        print("*" * 80)

        if self.use_warp_depth:
            self._init_warp_depth()

        self._create_envs()

    def set_camera(self, position, lookat):
        """Set camera position and direction"""
        cam_pos = gymapi.Vec3(position[0], position[1], position[2])
        cam_target = gymapi.Vec3(lookat[0], lookat[1], lookat[2])
        self.gym.viewer_camera_look_at(self.viewer, None, cam_pos, cam_target)

    # ------------- Callbacks --------------
    def _process_rigid_shape_props(self, props, env_id):
        """Callback allowing to store/change/randomize the rigid shape properties of each environment.
            Called During environment creation.
            Base behavior: randomizes the friction of each environment

        Args:
            props (List[gymapi.RigidShapeProperties]): Properties of each shape of the asset
            env_id (int): Environment id

        Returns:
            [List[gymapi.RigidShapeProperties]]: Modified rigid shape properties
        """
        if self.cfg.domain_rand.randomize_friction:
            if env_id == 0:
                # prepare friction randomization
                friction_range = self.cfg.domain_rand.friction_range
                num_buckets = 64
                bucket_ids = torch.randint(0, num_buckets, (self.num_envs, 1))
                friction_buckets = torch_rand_float(
                    friction_range[0], friction_range[1], (num_buckets, 1), device="cpu"
                )
                self.friction_coeffs = friction_buckets[bucket_ids]
            for s in range(len(props)):
                props[s].friction = self.friction_coeffs[env_id]
        return props

    def _process_dof_props(self, props, env_id):
        """Callback allowing to store/change/randomize the DOF properties of each environment.
            Called During environment creation.
            Base behavior: stores position, velocity and torques limits defined in the URDF

        Args:
            props (numpy.array): Properties of each DOF of the asset
            env_id (int): Environment id

        Returns:
            [numpy.array]: Modified DOF properties
        """
        if env_id == 0:
            # Older models specify absolute wheel armature. The current config adds an increment.
            wheel_armature_add = float(
                getattr(
                    self.cfg.asset,
                    "wheel_armature_add",
                    getattr(self.cfg.asset, "wheel_armature", 0.0),
                )
            )
            has_armature = "armature" in props.dtype.names
            limit_scale = float(getattr(self.cfg.control, "urdf_limit_scale", 1.0))
            if limit_scale <= 0.0:
                raise ValueError(f"control.urdf_limit_scale must be > 0, got {limit_scale}")
            self.dof_pos_limits = torch.zeros(
                self.num_dof, 2, dtype=torch.float, device=self.device, requires_grad=False
            )
            self.dof_vel_limits = torch.zeros(
                self.num_dof, dtype=torch.float, device=self.device, requires_grad=False
            )
            self.torque_limits = torch.zeros(
                self.num_dof, dtype=torch.float, device=self.device, requires_grad=False
            )
            for i in range(len(props)):
                self.dof_pos_limits[i, 0] = props["lower"][i].item()
                self.dof_pos_limits[i, 1] = props["upper"][i].item()
                vel_limit = props["velocity"][i].item() * limit_scale
                torque_limit = props["effort"][i].item() * limit_scale
                self.dof_vel_limits[i] = vel_limit
                self.torque_limits[i] = torque_limit
                # Keep simulator DOF properties consistent with scaled limits.
                props["velocity"][i] = vel_limit
                props["effort"][i] = torque_limit
                # soft limits
                m = (self.dof_pos_limits[i, 0] + self.dof_pos_limits[i, 1]) / 2
                r = self.dof_pos_limits[i, 1] - self.dof_pos_limits[i, 0]
                self.dof_pos_limits[i, 0] = m - 0.5 * r * self.cfg.rewards.soft_dof_pos_limit
                self.dof_pos_limits[i, 1] = m + 0.5 * r * self.cfg.rewards.soft_dof_pos_limit
            if has_armature and wheel_armature_add != 0.0:
                print(f"[Go2W] wheel armature add: +{wheel_armature_add:.6f}")
                for i, dof_name in enumerate(self.dof_names):
                    if "foot_joint" in dof_name:
                        before = float(props["armature"][i])
                        after = before + wheel_armature_add
                        props["armature"][i] = after
                        print(f"  - {dof_name}: {before:.6f} -> {after:.6f}")
            elif not has_armature and wheel_armature_add != 0.0:
                print("[Go2W] warning: DOF properties have no 'armature' field, skip wheel armature update.")
        return props

    def _process_rigid_body_props(self, props, env_id):
        # No need to use tensors as only called upon env creation
        if self.cfg.domain_rand.randomize_base_mass:
            rng_mass = self.cfg.domain_rand.added_mass_range
            rand_mass = np.random.uniform(rng_mass[0], rng_mass[1], size=(1,))
            props[0].mass += rand_mass
        else:
            rand_mass = np.zeros((1,))
        if self.cfg.domain_rand.randomize_base_com:
            rng_com = self.cfg.domain_rand.added_com_range
            rand_com = np.random.uniform(rng_com[0], rng_com[1], size=(3,))
            props[0].com += gymapi.Vec3(*rand_com)
        else:
            rand_com = np.zeros(3)
        mass_params = np.concatenate([rand_mass, rand_com])
        return props, mass_params

    def _post_physics_step_callback(self):
        """Callback called before computing terminations, rewards, and observations
        Default behaviour: Compute ang vel command based on target and heading, compute measured terrain heights and randomly push robots
        """
        self._apply_zero_velocity_command_curriculum()
        env_ids = self.episode_length_buf % int(self.cfg.commands.resampling_time / self.dt) == 0
        flat_terrain_idx = int(getattr(self.cfg.commands, "flat_terrain_idx", 17))
        flat_mask = self.env_class.to(dtype=torch.long) == flat_terrain_idx
        flat_resampling_steps = max(
            1,
            int(
                getattr(self.cfg.commands, "flat_command_resampling_time", self.cfg.commands.resampling_time)
                / self.dt
            ),
        )
        env_ids |= flat_mask & (self.episode_length_buf % flat_resampling_steps == 0)
        self._resample_commands(env_ids.nonzero(as_tuple=False).flatten())
        self._apply_flat_heading_boundary_guard()

        if self.cfg.commands.heading_command:
            forward = quat_apply(self.base_quat, self.forward_vec)
            heading = torch.atan2(forward[:, 1], forward[:, 0])
            self.commands[:, 2] = torch.clip(0.8 * wrap_to_pi(self.commands[:, 3] - heading), -1.0, 1.0)
            self.commands[:, 2] *= torch.abs(self.commands[:, 2]) > self.cfg.commands.ang_vel_clip

        if self.cfg.terrain.measure_heights:
            if self.global_counter % self.cfg.depth.update_interval == 0:
                self.measured_heights = self._get_heights()
        if self.cfg.domain_rand.push_robots and (
            self.common_step_counter % self.cfg.domain_rand.push_interval == 0
        ):
            self._push_robots()

    def _gather_cur_goals(self, future=0):
        return self.env_goals.gather(
            1, (self.cur_goal_idx[:, None, None] + future).expand(-1, -1, self.env_goals.shape[-1])
        ).squeeze(1)

    def _resample_commands(self, env_ids):
        """Randommly select commands of some environments

        Args:
            env_ids (List[int]): Environments ids for which new commands are needed
        """
        self._apply_zero_velocity_command_curriculum()
        self.commands[env_ids, 0] = torch_rand_float(
            self.command_ranges["lin_vel_x"][0],
            self.command_ranges["lin_vel_x"][1],
            (len(env_ids), 1),
            device=self.device,
        ).squeeze(1)
        if self.cfg.commands.heading_command:
            self.commands[env_ids, 3] = torch_rand_float(
                self.command_ranges["heading"][0],
                self.command_ranges["heading"][1],
                (len(env_ids), 1),
                device=self.device,
            ).squeeze(1)
        else:
            self.commands[env_ids, 2] = torch_rand_float(
                self.command_ranges["ang_vel_yaw"][0],
                self.command_ranges["ang_vel_yaw"][1],
                (len(env_ids), 1),
                device=self.device,
            ).squeeze(1)
            self.commands[env_ids, 2] *= torch.abs(self.commands[env_ids, 2]) > self.cfg.commands.ang_vel_clip

        # set small commands to zero
        self.commands[env_ids, :2] *= torch.abs(self.commands[env_ids, 0:1]) > self.cfg.commands.lin_vel_clip

        # Flat uses a world-frame heading sampled independently of waypoints.
        # Keep it separately because the boundary guard temporarily overrides
        # commands[:, 3] every simulation step.
        flat_terrain_idx = int(getattr(self.cfg.commands, "flat_terrain_idx", 17))
        if hasattr(self, "env_class"):
            flat_mask = self.env_class[env_ids].to(dtype=torch.long) == flat_terrain_idx
            if flat_mask.any():
                flat_ids = env_ids[flat_mask]
                flat_heading_range = getattr(self.cfg.commands, "flat_heading_range", (-1.2, 1.2))
                self.flat_sampled_heading[flat_ids] = torch_rand_float(
                    flat_heading_range[0], flat_heading_range[1], (len(flat_ids), 1), device=self.device
                ).squeeze(1)
                self.commands[flat_ids, 3] = self.flat_sampled_heading[flat_ids]

        min_lin_vel_x = float(getattr(self.cfg.commands, "min_lin_vel_x_terrain", 0.0))
        min_terrain_idxs = tuple(getattr(self.cfg.commands, "min_lin_vel_x_terrain_idxs", (18, 19)))
        if min_lin_vel_x > 0.0 and min_terrain_idxs and hasattr(self, "env_class"):
            need_min = torch.zeros(len(env_ids), dtype=torch.bool, device=self.device)
            for terrain_idx in min_terrain_idxs:
                need_min |= self.env_class[env_ids].to(dtype=torch.long) == int(terrain_idx)
            if need_min.any():
                min_ids = env_ids[need_min]
                self.commands[min_ids, 0] = torch.clamp(self.commands[min_ids, 0], min=min_lin_vel_x)

        # parkour_step command distribution:
        #   1) sample the forward command directly in [0, 0.8] m/s;
        #   2) turn every value below 0.3 m/s into an exact zero command;
        #   3) override that zero-command option within 0.7 m of a terrain edge.
        # The guard uses the robot base, not the feet, and is intentionally
        # limited to parkour_step.  parkour_gap keeps the floor above unchanged.
        step_terrain_idx = int(getattr(self.cfg.commands, "step_terrain_idx", 18))
        if hasattr(self, "env_class"):
            step_mask = self.env_class[env_ids].to(dtype=torch.long) == step_terrain_idx
            if step_mask.any():
                step_ids = env_ids[step_mask]
                step_max_cmd = float(getattr(self.cfg.commands, "step_max_lin_vel_x", 0.8))
                zero_threshold = float(getattr(self.cfg.commands, "step_zero_command_threshold", 0.5))
                step_min_cmd = min(float(self.command_ranges["lin_vel_x"][0]), step_max_cmd)
                step_cmd = torch_rand_float(
                    step_min_cmd, step_max_cmd, (len(step_ids), 1), device=self.device
                ).squeeze(1)
                self.commands[step_ids, 0] = step_cmd * (step_cmd >= zero_threshold)

                if hasattr(self, "step_edge_guard_mask"):
                    base_xy = self.root_states[step_ids, :2]
                    base_grid = (
                        ((base_xy + self.terrain.cfg.border_size) / self.terrain.cfg.horizontal_scale)
                        .round()
                        .long()
                    )
                    base_grid[:, 0].clamp_(0, self.step_edge_guard_mask.shape[0] - 1)
                    base_grid[:, 1].clamp_(0, self.step_edge_guard_mask.shape[1] - 1)
                    near_step_edge = self.step_edge_guard_mask[base_grid[:, 0], base_grid[:, 1]]
                    if near_step_edge.any():
                        guard_ids = step_ids[near_step_edge]
                        guard_min_cmd = float(
                            getattr(self.cfg.commands, "step_edge_guard_min_lin_vel_x", 0.5)
                        )
                        self.commands[guard_ids, 0] = torch.clamp(
                            self.commands[guard_ids, 0], min=guard_min_cmd
                        )

    def _compute_torques(self, actions):
        """Apply PD position control to the legs and velocity control to the wheels.

        Args:
            actions (torch.Tensor): Actions [num_envs, num_actions]

        Returns:
            [torch.Tensor]: Torques sent to the simulation
        """
        # Leg position targets
        dof_err = self.default_dof_pos_all - self.dof_pos
        dof_err[:, self.wheel_indices] = 0

        actions_scaled = actions * self.cfg.control.action_scale
        actions_scaled[:, self.wheel_indices] = 0

        # Wheel velocity targets
        vel_ref = torch.zeros_like(actions_scaled)
        vel_tmp = actions * self.cfg.control.vel_scale
        vel_ref[:, self.wheel_indices] = vel_tmp[:, self.wheel_indices]

        control_type = self.cfg.control.control_type
        if control_type == "P":
            if not self.cfg.domain_rand.randomize_motor:
                # torques = P * (action_scaled + dof_err) + D * (vel_ref - dof_vel)
                torques = self.p_gains * (actions_scaled + dof_err) + self.d_gains * (vel_ref - self.dof_vel)
            else:
                torques = self.motor_strength[0] * self.p_gains * (
                    actions_scaled + dof_err
                ) + self.motor_strength[1] * self.d_gains * (vel_ref - self.dof_vel)
        elif control_type == "V":
            torques = (
                self.p_gains * (actions_scaled - self.dof_vel)
                - self.d_gains * (self.dof_vel - self.last_dof_vel) / self.sim_params.dt
            )
        elif control_type == "T":
            torques = actions_scaled
        else:
            raise NameError(f"Unknown controller type: {control_type}")

        return torch.clip(torques, -self.torque_limits, self.torque_limits)

    def _reset_dofs(self, env_ids):
        """Resets DOF position and velocities of selected environmments
        Positions are randomly selected within 0.5:1.5 x default positions.
        Velocities are set to zero.

        Args:
            env_ids (List[int]): Environemnt ids
        """
        self.dof_pos[env_ids] = self.default_dof_pos * torch_rand_float(
            0.75, 1.25, (len(env_ids), self.num_dof), device=self.device
        )
        self.dof_vel[env_ids] = 0.0

        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_dof_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.dof_state),
            gymtorch.unwrap_tensor(env_ids_int32),
            len(env_ids_int32),
        )

    def _reset_root_states(self, env_ids):
        """Resets ROOT states position and velocities of selected environmments
            Sets base position based on the curriculum
            Selects randomized base velocities within -0.5:0.5 [m/s, rad/s]
        Args:
            env_ids (List[int]): Environemnt ids
        """
        # base position
        if self.custom_origins:
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids]
            if self.cfg.env.randomize_start_pos:
                self.root_states[env_ids, :2] += torch_rand_float(
                    -0.3, 0.3, (len(env_ids), 2), device=self.device
                )  # xy position within 1m of the center
            if self.cfg.env.randomize_start_yaw:
                rand_yaw = self.cfg.env.rand_yaw_range * torch_rand_float(
                    -1, 1, (len(env_ids), 1), device=self.device
                ).squeeze(1)
                if self.cfg.env.randomize_start_pitch:
                    rand_pitch = self.cfg.env.rand_pitch_range * torch_rand_float(
                        -1, 1, (len(env_ids), 1), device=self.device
                    ).squeeze(1)
                else:
                    rand_pitch = torch.zeros(len(env_ids), device=self.device)
                quat = quat_from_euler_xyz(0 * rand_yaw, rand_pitch, rand_yaw)
                self.root_states[env_ids, 3:7] = quat[:, :]
            if self.cfg.env.randomize_start_y:
                self.root_states[env_ids, 1] += self.cfg.env.rand_y_range * torch_rand_float(
                    -1, 1, (len(env_ids), 1), device=self.device
                ).squeeze(1)

        else:
            self.root_states[env_ids] = self.base_init_state
            self.root_states[env_ids, :3] += self.env_origins[env_ids]
        env_ids_int32 = env_ids.to(dtype=torch.int32)
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim,
            gymtorch.unwrap_tensor(self.root_states),
            gymtorch.unwrap_tensor(env_ids_int32),
            len(env_ids_int32),
        )

    def _push_robots(self):
        """Random pushes the robots. Emulates an impulse by setting a randomized base velocity."""
        max_vel = self.cfg.domain_rand.max_push_vel_xy
        self.root_states[:, 7:9] = torch_rand_float(
            -max_vel, max_vel, (self.num_envs, 2), device=self.device
        )  # lin vel x/y
        self.gym.set_actor_root_state_tensor(self.sim, gymtorch.unwrap_tensor(self.root_states))

    def _init_curriculum_diag_buffers(self):
        self._log_curriculum_diag = (
            getattr(self.cfg.env, "log_curriculum_diag", False) and self.cfg.terrain.curriculum
        )
        if not self._log_curriculum_diag:
            return
        n = self.num_envs
        self.episode_diag = {
            "curriculum_progress": torch.zeros(n, device=self.device),
            "curriculum_move_up": torch.zeros(n, device=self.device),
            "curriculum_move_down": torch.zeros(n, device=self.device),
            "curriculum_hold": torch.zeros(n, device=self.device),
            "curriculum_level_before": torch.zeros(n, device=self.device),
            "term_height": torch.zeros(n, device=self.device),
            "term_timeout": torch.zeros(n, device=self.device),
            "term_roll_pitch": torch.zeros(n, device=self.device),
            "term_contact": torch.zeros(n, device=self.device),
        }
        self._term_contact = torch.zeros(n, dtype=torch.bool, device=self.device)
        self._term_roll_pitch = torch.zeros(n, dtype=torch.bool, device=self.device)
        self._term_height = torch.zeros(n, dtype=torch.bool, device=self.device)
        self._term_timeout = torch.zeros(n, dtype=torch.bool, device=self.device)
        self._curriculum_diag_acc = {}

    def _new_curriculum_diag_accumulator(self):
        return {
            "count": 0,
            "move_up": 0,
            "move_down": 0,
            "hold": 0,
            "progress_sum": 0.0,
            "progress_count": 0,
            "term_height": 0,
            "term_timeout": 0,
            "term_roll_pitch": 0,
            "term_contact": 0,
            "level_before_sum": 0.0,
        }

    def _curriculum_diag_cmd_floor(self):
        """Min cmd [m/s] for logging progress; avoids div-by-zero when flat cmd_x≈0."""
        return float(getattr(self.cfg.commands, "min_lin_vel_x_terrain", 0.5))

    def _curriculum_diag_threshold(self, env_ids):
        cmd = self.commands[env_ids, 0]
        cmd_eff = torch.maximum(
            cmd,
            torch.full_like(cmd, self._curriculum_diag_cmd_floor()),
        )
        return cmd_eff * self.cfg.env.episode_length_s

    def _curriculum_diag_flags(self, dis_to_origin, env_ids):
        """move_up/down/hold/progress for logging (uses cmd floor; curriculum logic unchanged)."""
        threshold = self._curriculum_diag_threshold(env_ids)
        move_up = dis_to_origin > 0.8 * threshold
        move_down = dis_to_origin < 0.4 * threshold
        hold = ~(move_up | move_down)
        progress = (dis_to_origin / threshold).clamp(0.0, 2.0)
        return progress, move_up, move_down, hold

    def _curriculum_diag_roles(self):
        cts_on = getattr(getattr(self.cfg, "cts", None), "enabled", False)
        if cts_on and getattr(self, "teacher_env_idxs", None) is not None:
            return ("teacher", "student")
        return ("all",)

    def _accumulate_curriculum_diag(
        self,
        acc,
        env_ids,
        mask,
        progress,
        move_up,
        move_down,
        hold,
    ):
        if not mask.any():
            return
        n_local = int(mask.sum().item())
        acc["count"] += n_local
        acc["move_up"] += int(move_up[mask].sum().item())
        acc["move_down"] += int(move_down[mask].sum().item())
        acc["hold"] += int(hold[mask].sum().item())
        acc["progress_sum"] += float(progress[mask].sum().item())
        acc["progress_count"] += n_local
        acc["term_height"] += int(self._term_height[env_ids][mask].sum().item())
        acc["term_timeout"] += int(self._term_timeout[env_ids][mask].sum().item())
        acc["term_roll_pitch"] += int(self._term_roll_pitch[env_ids][mask].sum().item())
        acc["term_contact"] += int(self._term_contact[env_ids][mask].sum().item())
        acc["level_before_sum"] += float(self.terrain_levels[env_ids][mask].float().sum().item())

    def _record_curriculum_diag(self, env_ids, progress, move_up, move_down, hold):
        self.episode_diag["curriculum_progress"][env_ids] = progress
        self.episode_diag["curriculum_move_up"][env_ids] = move_up.float()
        self.episode_diag["curriculum_move_down"][env_ids] = move_down.float()
        self.episode_diag["curriculum_hold"][env_ids] = hold.float()
        self.episode_diag["curriculum_level_before"][env_ids] = self.terrain_levels[env_ids].float()
        self.episode_diag["term_height"][env_ids] = self._term_height[env_ids].float()
        self.episode_diag["term_timeout"][env_ids] = self._term_timeout[env_ids].float()
        self.episode_diag["term_roll_pitch"][env_ids] = self._term_roll_pitch[env_ids].float()
        self.episode_diag["term_contact"][env_ids] = self._term_contact[env_ids].float()

        if not hasattr(self, "terrain_col_names"):
            return
        types = self.terrain_types[env_ids]
        try:
            from legged_gym.utils.terrain import terrain_dict_types_for_logging

            terrain_names = terrain_dict_types_for_logging(self.cfg.terrain)
        except Exception:
            terrain_names = []
        if not terrain_names:
            seen = []
            for col_name in self.terrain_col_names:
                if col_name not in seen:
                    seen.append(col_name)
            terrain_names = seen

        role_masks = []
        for role in self._curriculum_diag_roles():
            if role == "teacher":
                role_masks.append((role, torch.isin(env_ids, self.teacher_env_idxs)))
            elif role == "student":
                role_masks.append((role, torch.isin(env_ids, self.student_env_idxs)))
            else:
                role_masks.append(
                    (role, torch.ones(env_ids.shape[0], dtype=torch.bool, device=env_ids.device))
                )

        # Diagnostic-only fixed-shape reductions avoid CUDA scalar reads and
        # dynamic Boolean indexing on every reset. Each reset is reduced in FP32,
        # then accumulated in FP64, matching Python-float accumulation precision.
        values = torch.stack(
            (
                torch.ones_like(progress, dtype=torch.float32),
                move_up.to(dtype=torch.float32),
                move_down.to(dtype=torch.float32),
                hold.to(dtype=torch.float32),
                progress.to(dtype=torch.float32),
                self._term_height[env_ids].to(dtype=torch.float32),
                self._term_timeout[env_ids].to(dtype=torch.float32),
                self._term_roll_pitch[env_ids].to(dtype=torch.float32),
                self._term_contact[env_ids].to(dtype=torch.float32),
                self.terrain_levels[env_ids].to(dtype=torch.float32),
            ),
            dim=0,
        ).detach()

        for name in terrain_names:
            matching_cols = [j for j, col_name in enumerate(self.terrain_col_names) if col_name == name]
            if not matching_cols:
                continue
            col_idx_tensor = torch.tensor(matching_cols, device=types.device, dtype=types.dtype)
            terrain_mask = torch.isin(types, col_idx_tensor)
            for role, role_mask in role_masks:
                mask = terrain_mask & role_mask
                sums = torch.where(mask.unsqueeze(0), values, 0.0).sum(dim=1).to(dtype=torch.float64)
                role_acc = self._curriculum_diag_acc.setdefault(role, {})
                if name in role_acc:
                    role_acc[name].add_(sums)
                else:
                    role_acc[name] = sums

    def consume_curriculum_diag_by_terrain(self):
        """Return diagnostic stats; transfer all groups to CPU only once per log."""
        if not getattr(self, "_log_curriculum_diag", False):
            return {}, ""
        entries = [
            (role, name, values)
            for role, terrains in self._curriculum_diag_acc.items()
            for name, values in terrains.items()
        ]
        self._curriculum_diag_acc = {}
        if not entries:
            return {}, ""
        rows = torch.stack([values for _, _, values in entries]).cpu().tolist()
        stats = {}
        for (role, name, _), row in zip(entries, rows):
            count = int(row[0])
            if count == 0:
                continue
            acc = {
                "count": count,
                "move_up": int(row[1]),
                "move_down": int(row[2]),
                "hold": int(row[3]),
                "progress_sum": float(row[4]),
                "progress_count": count,
                "term_height": int(row[5]),
                "term_timeout": int(row[6]),
                "term_roll_pitch": int(row[7]),
                "term_contact": int(row[8]),
                "level_before_sum": float(row[9]),
            }
            stats.setdefault(role, {})[name] = acc
        return stats, self._format_curriculum_diag_by_terrain(stats)

    def _format_curriculum_diag_line(self, acc, pad, name):
        n = max(acc["count"], 1)
        prog_n = max(acc.get("progress_count", acc["count"]), 1)
        lines = [
            (
                f"{f'{name}:':<{pad}} n={acc['count']:4d}  "
                f"prog={acc['progress_sum'] / prog_n:.2f}  "
                f"up={acc['move_up'] / n:.2f}  down={acc['move_down'] / n:.2f}  "
                f"hold={acc['hold'] / n:.2f}  "
                f"lvl={acc['level_before_sum'] / n:.2f}"
            ),
            (
                f"{'':<{pad}} term: height={acc['term_height'] / n:.2f}  "
                f"timeout={acc['term_timeout'] / n:.2f}  "
                f"flip={acc['term_roll_pitch'] / n:.2f}  "
                f"contact={acc['term_contact'] / n:.2f}"
            ),
        ]
        return lines

    def _format_curriculum_diag_by_terrain(self, stats, pad=35):
        if not stats:
            return ""
        lines = []
        role_order = ("teacher", "student", "all")
        for role in role_order:
            if role not in stats or not stats[role]:
                continue
            title = f"[Curriculum diag - {role}] resets since last log"
            lines.append(f"{title:^{80}}")
            for name in sorted(stats[role].keys()):
                lines.extend(self._format_curriculum_diag_line(stats[role][name], pad, name))
            lines.append("-" * 80)
        if lines and lines[-1] == "-" * 80:
            lines.pop()
        return "\n".join(lines) + ("\n" if lines else "")

    def _update_terrain_curriculum(self, env_ids):
        """Implements the game-inspired curriculum.

        Args:
            env_ids (List[int]): ids of environments being reset
        """
        # Implement Terrain curriculum
        if not self.init_done:
            # don't change on initial reset
            return

        dis_to_origin = torch.norm(self.root_states[env_ids, :2] - self.env_origins[env_ids, :2], dim=1)
        threshold = self.commands[env_ids, 0] * self.cfg.env.episode_length_s
        move_up = dis_to_origin > 0.8 * threshold
        move_down = dis_to_origin < 0.4 * threshold

        # parkour_flat curriculum is based only on the maximum forward fraction
        # completed in this episode, never on waypoint completion or Euclidean
        # distance from the spawn point.
        flat_terrain_idx = int(getattr(self.cfg.commands, "flat_terrain_idx", 17))
        flat_mask = self.env_class[env_ids].to(dtype=torch.long) == flat_terrain_idx
        flat_progress = self.flat_episode_max_progress[env_ids]
        flat_success_progress = float(getattr(self.cfg.commands, "flat_success_progress", 0.90))
        flat_down_progress = float(getattr(self.cfg.commands, "flat_curriculum_down_progress", 0.40))
        flat_move_up = flat_progress >= flat_success_progress
        flat_move_down = flat_progress < flat_down_progress
        move_up = torch.where(flat_mask, flat_move_up, move_up)
        move_down = torch.where(flat_mask, flat_move_down, move_down)
        if getattr(self, "_log_curriculum_diag", False):
            progress, diag_up, diag_down, diag_hold = self._curriculum_diag_flags(dis_to_origin, env_ids)
            progress = torch.where(flat_mask, flat_progress, progress)
            diag_up = torch.where(flat_mask, flat_move_up, diag_up)
            diag_down = torch.where(flat_mask, flat_move_down, diag_down)
            diag_hold = ~(diag_up | diag_down)
            self._record_curriculum_diag(env_ids, progress, diag_up, diag_down, diag_hold)

        self.terrain_levels[env_ids] += 1 * move_up - 1 * move_down
        # # Robots that solve the last level are sent to a random one
        self.terrain_levels[env_ids] = torch.where(
            self.terrain_levels[env_ids] >= self.max_terrain_level,
            torch.randint_like(self.terrain_levels[env_ids], self.max_terrain_level),
            torch.clip(self.terrain_levels[env_ids], 0),
        )  # (the minumum level is zero)
        self.env_origins[env_ids] = self.terrain_origins[
            self.terrain_levels[env_ids], self.terrain_types[env_ids]
        ]
        self.env_class[env_ids] = self.terrain_class[
            self.terrain_levels[env_ids], self.terrain_types[env_ids]
        ]
        self.env_goal_count[env_ids] = self.terrain_goal_count[
            self.terrain_levels[env_ids], self.terrain_types[env_ids]
        ]

        temp = self.terrain_goals[self.terrain_levels, self.terrain_types]
        last_col = temp[:, -1].unsqueeze(1)
        self.env_goals[:] = torch.cat((temp, last_col.repeat(1, self.cfg.env.num_future_goal_obs, 1)), dim=1)[
            :
        ]
        self.cur_goals = self._gather_cur_goals()
        self.next_goals = self._gather_cur_goals(future=1)

    # ----------------------------------------
    def _init_buffers(self):
        """Initialize torch tensors which will contain simulation states and processed quantities"""
        # get gym GPU state tensors
        actor_root_state = self.gym.acquire_actor_root_state_tensor(self.sim)
        dof_state_tensor = self.gym.acquire_dof_state_tensor(self.sim)
        net_contact_forces = self.gym.acquire_net_contact_force_tensor(self.sim)
        force_sensor_tensor = self.gym.acquire_force_sensor_tensor(self.sim)
        rigid_body_state_tensor = self.gym.acquire_rigid_body_state_tensor(self.sim)
        self.gym.refresh_dof_state_tensor(self.sim)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        self.gym.refresh_force_sensor_tensor(self.sim)

        # create some wrapper tensors for different slices
        self.root_states = gymtorch.wrap_tensor(actor_root_state)
        self.rigid_body_states = gymtorch.wrap_tensor(rigid_body_state_tensor).view(self.num_envs, -1, 13)
        self.dof_state = gymtorch.wrap_tensor(dof_state_tensor)
        self.dof_pos = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 0]
        self.dof_vel = self.dof_state.view(self.num_envs, self.num_dof, 2)[..., 1]
        self.base_quat = self.root_states[:, 3:7]

        self.force_sensor_tensor = gymtorch.wrap_tensor(force_sensor_tensor).view(
            self.num_envs, 4, 6
        )  # for feet only, see create_env()
        self.contact_forces = gymtorch.wrap_tensor(net_contact_forces).view(
            self.num_envs, -1, 3
        )  # shape: num_envs, num_bodies, xyz axis

        # initialize some data used later on
        self.common_step_counter = 0
        self.extras = {}
        self.gravity_vec = to_torch(get_axis_params(-1.0, self.up_axis_idx), device=self.device).repeat(
            (self.num_envs, 1)
        )
        self.forward_vec = to_torch([1.0, 0.0, 0.0], device=self.device).repeat((self.num_envs, 1))
        self.torques = torch.zeros(
            self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.p_gains = torch.zeros(
            self.num_actions, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.d_gains = torch.zeros(
            self.num_actions, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.actions = torch.zeros(
            self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.last_actions = torch.zeros(
            self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.last_dof_vel = torch.zeros_like(self.dof_vel)
        self.last_torques = torch.zeros_like(self.torques)
        self.last_root_vel = torch.zeros_like(self.root_states[:, 7:13])

        self.reach_goal_timer = torch.zeros(
            self.num_envs, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.flat_sampled_heading = torch.zeros(
            self.num_envs, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.flat_episode_max_progress = torch.zeros(
            self.num_envs, dtype=torch.float, device=self.device, requires_grad=False
        )

        str_rng = self.cfg.domain_rand.motor_strength_range
        self.motor_strength = (str_rng[1] - str_rng[0]) * torch.rand(
            2, self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False
        ) + str_rng[0]
        if self.cfg.env.history_encoding:
            self.obs_history_buf = torch.zeros(
                self.num_envs,
                self.cfg.env.history_len,
                self.cfg.env.n_proprio,
                device=self.device,
                dtype=torch.float,
            )
        self.action_history_buf = torch.zeros(
            self.num_envs,
            self.cfg.domain_rand.action_buf_len,
            self.num_dofs,
            device=self.device,
            dtype=torch.float,
        )
        self.contact_buf = torch.zeros(
            self.num_envs, self.cfg.env.contact_buf_len, 4, device=self.device, dtype=torch.float
        )

        self.commands = torch.zeros(
            self.num_envs,
            self.cfg.commands.num_commands,
            dtype=torch.float,
            device=self.device,
            requires_grad=False,
        )  # x vel, y vel, yaw vel, heading
        self._resample_commands(torch.arange(self.num_envs, device=self.device, requires_grad=False))
        self.commands_scale = torch.tensor(
            [self.obs_scales.lin_vel, self.obs_scales.lin_vel, self.obs_scales.ang_vel],
            device=self.device,
            requires_grad=False,
        )
        self.feet_air_time = torch.zeros(
            self.num_envs,
            self.feet_indices.shape[0],
            dtype=torch.float,
            device=self.device,
            requires_grad=False,
        )
        self.last_contacts = torch.zeros(
            self.num_envs, len(self.feet_indices), dtype=torch.bool, device=self.device, requires_grad=False
        )
        self.base_lin_vel = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.base_ang_vel = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        self.projected_gravity = quat_rotate_inverse(self.base_quat, self.gravity_vec)
        if self.cfg.terrain.measure_heights:
            self.height_points = self._init_height_points()
        self.measured_heights = 0

        # joint positions offsets and PD gains
        self.default_dof_pos = torch.zeros(
            self.num_dof, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.default_dof_pos_all = torch.zeros(
            self.num_envs, self.num_dof, dtype=torch.float, device=self.device, requires_grad=False
        )
        for i in range(self.num_dofs):
            name = self.dof_names[i]
            angle = self.cfg.init_state.default_joint_angles[name]
            self.default_dof_pos[i] = angle
            found = False
            for dof_name in self.cfg.control.stiffness.keys():
                if dof_name in name:
                    self.p_gains[i] = self.cfg.control.stiffness[dof_name]
                    self.d_gains[i] = self.cfg.control.damping[dof_name]
                    found = True
            if not found:
                self.p_gains[i] = 0.0
                self.d_gains[i] = 0.0
                if self.cfg.control.control_type in ["P", "V"]:
                    print(f"PD gain of joint {name} were not defined, setting them to zero")
        self.default_dof_pos = self.default_dof_pos.unsqueeze(0)

        self.default_dof_pos_all[:] = self.default_dof_pos[0]

        self.height_update_interval = 1
        if hasattr(self.cfg.env, "height_update_dt"):
            self.height_update_interval = int(
                self.cfg.env.height_update_dt / (self.cfg.sim.dt * self.cfg.control.decimation)
            )

        if self.cfg.depth.use_camera:
            if getattr(getattr(self.cfg, "cts", None), "enabled", False):
                self.cts_depth_env_idxs = self._get_cts_depth_env_idxs()
                depth_env_count = self.cts_depth_env_idxs.numel()
            else:
                # Ordinary two-stage vision training renders every env. Use the
                # same index-map machinery with an identity global-env layout.
                self.cts_depth_env_idxs = torch.arange(
                    self.num_envs,
                    device=self.device,
                    dtype=torch.long,
                )
                self.cts_warp_depth_env_idxs = self.cts_depth_env_idxs.clone()
                depth_env_count = self.num_envs
            self.depth_buffer = torch.zeros(
                depth_env_count,
                self.cfg.depth.buffer_len,
                self.cfg.depth.resized[1],
                self.cfg.depth.resized[0],
                device=self.device,
            )
            # The first post_physics_step() runs immediately after _init_buffers().
            # Build the global-env -> depth-buffer mapping for both compact CTS
            # buffers and full non-CTS camera buffers before that first render.
            self._setup_cts_depth_index_maps()
            print(
                "[Go2W depth map] "
                f"cts_enabled={bool(getattr(getattr(self.cfg, 'cts', None), 'enabled', False))} "
                f"depth_rows={self.depth_buffer.shape[0]} "
                f"warp_envs={self.cts_warp_depth_env_idxs.numel()}"
            )
            if self._cts_full_depth_from_start():
                self.activate_full_depth_actor_mode()

    def _prepare_reward_function(self):
        """Prepares a list of reward functions, which will be called to compute the total reward.
        Looks for self._reward_<REWARD_NAME>, where <REWARD_NAME> are names of all non zero reward scales in the cfg.
        """
        # remove zero scales + multiply non-zero ones by dt
        for key in list(self.reward_scales.keys()):
            scale = self.reward_scales[key]
            if scale == 0:
                self.reward_scales.pop(key)
            else:
                self.reward_scales[key] *= self.dt
        # prepare list of functions
        self.reward_functions = []
        self.reward_names = []
        for name, scale in self.reward_scales.items():
            if name == "termination":
                continue
            self.reward_names.append(name)
            name = "_reward_" + name
            self.reward_functions.append(getattr(self, name))

        # reward episode sums
        self.episode_sums = {
            name: torch.zeros(self.num_envs, dtype=torch.float, device=self.device, requires_grad=False)
            for name in self.reward_scales.keys()
        }
        self._init_curriculum_diag_buffers()

    def _create_ground_plane(self):
        """Adds a ground plane to the simulation, sets friction and restitution based on the cfg."""
        plane_params = gymapi.PlaneParams()
        plane_params.normal = gymapi.Vec3(0.0, 0.0, 1.0)
        plane_params.static_friction = self.cfg.terrain.static_friction
        plane_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        plane_params.restitution = self.cfg.terrain.restitution
        self.gym.add_ground(self.sim, plane_params)

    def _create_heightfield(self):
        """Adds a heightfield terrain to the simulation, sets parameters based on the cfg."""
        hf_params = gymapi.HeightFieldParams()
        hf_params.column_scale = self.cfg.terrain.horizontal_scale
        hf_params.row_scale = self.cfg.terrain.horizontal_scale
        hf_params.vertical_scale = self.cfg.terrain.vertical_scale
        hf_params.nbRows = self.terrain.tot_cols
        hf_params.nbColumns = self.terrain.tot_rows
        hf_params.transform.p.x = -self.terrain.border
        hf_params.transform.p.y = -self.terrain.border
        hf_params.transform.p.z = 0.0
        hf_params.static_friction = self.cfg.terrain.static_friction
        hf_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        hf_params.restitution = self.cfg.terrain.restitution

        self.gym.add_heightfield(self.sim, self.terrain.heightsamples.flatten(order="C"), hf_params)
        self.height_samples = (
            torch.tensor(self.terrain.heightsamples)
            .view(self.terrain.tot_rows, self.terrain.tot_cols)
            .to(self.device)
        )

    def _create_trimesh(self):
        """Adds a triangle mesh terrain to the simulation, sets parameters based on the cfg.
        Very slow when horizontal_scale is small
        """
        tm_params = gymapi.TriangleMeshParams()
        tm_params.nb_vertices = self.terrain.vertices.shape[0]
        tm_params.nb_triangles = self.terrain.triangles.shape[0]

        tm_params.transform.p.x = -self.terrain.cfg.border_size
        tm_params.transform.p.y = -self.terrain.cfg.border_size
        tm_params.transform.p.z = 0.0
        tm_params.static_friction = self.cfg.terrain.static_friction
        tm_params.dynamic_friction = self.cfg.terrain.dynamic_friction
        tm_params.restitution = self.cfg.terrain.restitution
        print("Adding trimesh to simulation...")
        self.gym.add_triangle_mesh(
            self.sim,
            self.terrain.vertices.flatten(order="C"),
            self.terrain.triangles.flatten(order="C"),
            tm_params,
        )
        print("Trimesh added")
        self.height_samples = (
            torch.tensor(self.terrain.heightsamples)
            .view(self.terrain.tot_rows, self.terrain.tot_cols)
            .to(self.device)
        )
        self.x_edge_mask = (
            torch.tensor(self.terrain.x_edge_mask)
            .view(self.terrain.tot_rows, self.terrain.tot_cols)
            .to(self.device)
        )
        self.step_edge_guard_mask = torch.tensor(
            self.terrain.step_edge_guard_mask,
            dtype=torch.bool,
            device=self.device,
        ).view(self.terrain.tot_rows, self.terrain.tot_cols)

    def _init_warp_depth(self):
        """Register terrain mesh with Warp and build the GPU ray-casting pipeline."""
        assert hasattr(self, "terrain") and hasattr(self.terrain, "vertices"), (
            "Warp depth requires a trimesh or heightfield terrain with vertices"
        )
        print("Initializing Warp depth camera …")

        verts = self.terrain.vertices.copy().astype(np.float32)
        verts[:, 0] -= self.terrain.cfg.border_size
        verts[:, 1] -= self.terrain.cfg.border_size
        tris = self.terrain.triangles.copy().astype(np.int32)

        warp_depth_env_count = self._get_cts_warp_depth_env_count()

        self.warp_depth_cam = WarpDepthCamera(
            terrain_vertices=verts,
            terrain_triangles=tris,
            width=self.cfg.depth.original[0],
            height=self.cfg.depth.original[1],
            horizontal_fov_deg=self.cfg.depth.horizontal_fov,
            ray_cast_max_range=getattr(self.cfg.depth, "ray_cast_max_range", 10.0),
            num_envs=warp_depth_env_count,
            device=self.device,
        )

        self._warp_cam_pitch_angles = []
        self._warp_cam_position_offsets = []
        print(
            "[DONE] Warp depth camera ready "
            f"(mesh: {len(verts)} verts, {len(tris)} tris, batch: {warp_depth_env_count})"
        )

    def _resample_warp_camera_local_positions(self, env_ids: Tensor) -> None:
        """Uniform ball around ``cfg.depth.position``; used on reset when DR is enabled (Warp only)."""
        if env_ids.numel() == 0:
            return
        if hasattr(self, "_warp_camera_env_mask"):
            env_ids = env_ids[self._warp_camera_env_mask[env_ids]]
        if env_ids.numel() == 0:
            return
        if hasattr(self, "warp_env_global_to_slot") and self.cam_local_offset.shape[0] != self.num_envs:
            offset_idxs = self.warp_env_global_to_slot[env_ids]
            valid = offset_idxs >= 0
            if not valid.all():
                env_ids = env_ids[valid]
                offset_idxs = offset_idxs[valid]
        else:
            offset_idxs = env_ids
        n = offset_idxs.shape[0]
        rad = float(getattr(self.cfg.depth, "camera_position_radius", 0.01))
        base = torch.tensor(self.cfg.depth.position, dtype=torch.float32, device=self.device)
        if rad <= 0:
            self.cam_local_offset[offset_idxs] = base
            return
        direction = torch.randn(n, 3, device=self.device, dtype=torch.float32)
        direction = direction / direction.norm(dim=1, keepdim=True).clamp(min=1e-12)
        u = torch.rand(n, 1, device=self.device, dtype=torch.float32)
        r = rad * (u ** (1.0 / 3.0))
        self.cam_local_offset[offset_idxs] = base + direction * r

    def attach_camera(self, i, env_handle, actor_handle):
        if not self.cfg.depth.use_camera:
            return

        config = self.cfg.depth
        camera_angle = np.random.uniform(config.angle[0], config.angle[1])
        base_pos = np.array(config.position, dtype=np.float64)
        if getattr(config, "randomize_camera_position", False):
            rad = float(getattr(config, "camera_position_radius", 0.01))
            cam_pos_local = base_pos + _sample_point_uniform_in_sphere(rad)
        else:
            cam_pos_local = base_pos

        if self.use_warp_depth:
            if getattr(self, "_warp_camera_env_mask", None) is not None and not self._warp_camera_env_mask[i]:
                return
            self._warp_cam_pitch_angles.append(camera_angle)
            if getattr(config, "randomize_camera_position", False):
                self._warp_cam_position_offsets.append(cam_pos_local.astype(np.float32))
            return

        camera_props = gymapi.CameraProperties()
        camera_props.width = self.cfg.depth.original[0]
        camera_props.height = self.cfg.depth.original[1]
        camera_props.enable_tensors = True
        camera_props.horizontal_fov = self.cfg.depth.horizontal_fov

        camera_handle = self.gym.create_camera_sensor(env_handle, camera_props)
        self.cam_handles.append(camera_handle)

        local_transform = gymapi.Transform()
        local_transform.p = gymapi.Vec3(
            float(cam_pos_local[0]),
            float(cam_pos_local[1]),
            float(cam_pos_local[2]),
        )
        local_transform.r = gymapi.Quat.from_euler_zyx(0, np.radians(camera_angle), 0)
        root_handle = self.gym.get_actor_root_rigid_body_handle(env_handle, actor_handle)
        self.gym.attach_camera_to_body(
            camera_handle,
            env_handle,
            root_handle,
            local_transform,
            gymapi.FOLLOW_TRANSFORM,
        )

    def _create_envs(self):
        """Creates environments:
        1. loads the robot URDF/MJCF asset,
        2. For each environment
           2.1 creates the environment,
           2.2 calls DOF and Rigid shape properties callbacks,
           2.3 create actor with these properties and add them to the env
        3. Store indices of different bodies of the robot
        """
        asset_path = self.cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR)
        asset_root = os.path.dirname(asset_path)
        asset_file = os.path.basename(asset_path)

        asset_options = gymapi.AssetOptions()
        asset_options.default_dof_drive_mode = self.cfg.asset.default_dof_drive_mode
        asset_options.collapse_fixed_joints = self.cfg.asset.collapse_fixed_joints
        asset_options.replace_cylinder_with_capsule = self.cfg.asset.replace_cylinder_with_capsule
        asset_options.flip_visual_attachments = self.cfg.asset.flip_visual_attachments
        asset_options.fix_base_link = self.cfg.asset.fix_base_link
        asset_options.density = self.cfg.asset.density
        asset_options.angular_damping = self.cfg.asset.angular_damping
        asset_options.linear_damping = self.cfg.asset.linear_damping
        asset_options.max_angular_velocity = self.cfg.asset.max_angular_velocity
        asset_options.max_linear_velocity = self.cfg.asset.max_linear_velocity
        asset_options.armature = self.cfg.asset.armature
        asset_options.thickness = self.cfg.asset.thickness
        asset_options.disable_gravity = self.cfg.asset.disable_gravity

        robot_asset = self.gym.load_asset(self.sim, asset_root, asset_file, asset_options)
        self.num_dof = self.gym.get_asset_dof_count(robot_asset)
        self.num_bodies = self.gym.get_asset_rigid_body_count(robot_asset)
        dof_props_asset = self.gym.get_asset_dof_properties(robot_asset)
        rigid_shape_props_asset = self.gym.get_asset_rigid_shape_properties(robot_asset)

        # save body names from the asset
        body_names = self.gym.get_asset_rigid_body_names(robot_asset)
        self.dof_names = self.gym.get_asset_dof_names(robot_asset)
        self.num_bodies = len(body_names)
        self.num_dofs = len(self.dof_names)
        feet_names = [s for s in body_names if self.cfg.asset.foot_name in s]

        for s in ["FR_foot", "FL_foot", "RR_foot", "RL_foot"]:
            feet_idx = self.gym.find_asset_rigid_body_index(robot_asset, s)
            sensor_pose = gymapi.Transform(gymapi.Vec3(0.0, 0.0, 0.0))
            self.gym.create_asset_force_sensor(robot_asset, feet_idx, sensor_pose)

        penalized_contact_names = []
        for name in self.cfg.asset.penalize_contacts_on:
            penalized_contact_names.extend([s for s in body_names if name in s])
        termination_contact_names = []
        for name in self.cfg.asset.terminate_after_contacts_on:
            termination_contact_names.extend([s for s in body_names if name in s])
        # Debug helper: inspect which rigid bodies participate in contact termination.
        print(f"[Go2W] rigid body count: {len(body_names)}")
        print(f"[Go2W] rigid bodies: {body_names}")
        print(f"[Go2W] terminate_after_contacts_on keys: {self.cfg.asset.terminate_after_contacts_on}")
        print(f"[Go2W] termination_contact_names: {termination_contact_names}")

        base_init_state_list = (
            self.cfg.init_state.pos
            + self.cfg.init_state.rot
            + self.cfg.init_state.lin_vel
            + self.cfg.init_state.ang_vel
        )
        self.base_init_state = to_torch(base_init_state_list, device=self.device, requires_grad=False)
        start_pose = gymapi.Transform()
        start_pose.p = gymapi.Vec3(*self.base_init_state[:3])

        self._get_env_origins()
        env_lower = gymapi.Vec3(0.0, 0.0, 0.0)
        env_upper = gymapi.Vec3(0.0, 0.0, 0.0)
        self.actor_handles = []
        self.envs = []
        self.cam_handles = []
        self.cam_tensors = []
        self.mass_params_tensor = torch.zeros(
            self.num_envs, 4, dtype=torch.float, device=self.device, requires_grad=False
        )

        print("Creating env...")
        for i in tqdm(range(self.num_envs)):
            # create env instance
            env_handle = self.gym.create_env(self.sim, env_lower, env_upper, int(np.sqrt(self.num_envs)))
            pos = self.env_origins[i].clone()
            if self.cfg.env.randomize_start_pos:
                pos[:2] += torch_rand_float(-1.0, 1.0, (2, 1), device=self.device).squeeze(1)
            if self.cfg.env.randomize_start_yaw:
                rand_yaw_quat = gymapi.Quat.from_euler_zyx(
                    0.0, 0.0, self.cfg.env.rand_yaw_range * np.random.uniform(-1, 1)
                )
                start_pose.r = rand_yaw_quat
            start_pose.p = gymapi.Vec3(*(pos + self.base_init_state[:3]))

            rigid_shape_props = self._process_rigid_shape_props(rigid_shape_props_asset, i)
            self.gym.set_asset_rigid_shape_properties(robot_asset, rigid_shape_props)
            anymal_handle = self.gym.create_actor(
                env_handle, robot_asset, start_pose, "anymal", i, self.cfg.asset.self_collisions, 0
            )
            dof_props = self._process_dof_props(dof_props_asset, i)
            self.gym.set_actor_dof_properties(env_handle, anymal_handle, dof_props)
            body_props = self.gym.get_actor_rigid_body_properties(env_handle, anymal_handle)
            body_props, mass_params = self._process_rigid_body_props(body_props, i)
            self.gym.set_actor_rigid_body_properties(
                env_handle, anymal_handle, body_props, recomputeInertia=True
            )
            self.envs.append(env_handle)
            self.actor_handles.append(anymal_handle)

            self.attach_camera(i, env_handle, anymal_handle)

            self.mass_params_tensor[i, :] = torch.from_numpy(mass_params).to(self.device).to(torch.float)
        if self.cfg.domain_rand.randomize_friction:
            self.friction_coeffs_tensor = self.friction_coeffs.to(self.device).to(torch.float).squeeze(-1)
        else:
            self.friction_coeffs_tensor = torch.full(
                (self.num_envs, 1),
                float(self.cfg.terrain.static_friction),
                dtype=torch.float,
                device=self.device,
            )

        self.feet_indices = torch.zeros(
            len(feet_names), dtype=torch.long, device=self.device, requires_grad=False
        )
        for i in range(len(feet_names)):
            self.feet_indices[i] = self.gym.find_actor_rigid_body_handle(
                self.envs[0], self.actor_handles[0], feet_names[i]
            )

        self.penalised_contact_indices = torch.zeros(
            len(penalized_contact_names), dtype=torch.long, device=self.device, requires_grad=False
        )
        for i in range(len(penalized_contact_names)):
            self.penalised_contact_indices[i] = self.gym.find_actor_rigid_body_handle(
                self.envs[0], self.actor_handles[0], penalized_contact_names[i]
            )

        self.termination_contact_indices = torch.zeros(
            len(termination_contact_names), dtype=torch.long, device=self.device, requires_grad=False
        )
        for i in range(len(termination_contact_names)):
            self.termination_contact_indices[i] = self.gym.find_actor_rigid_body_handle(
                self.envs[0], self.actor_handles[0], termination_contact_names[i]
            )
        if len(termination_contact_names) > 0:
            print(f"[Go2W] termination_contact_indices: {self.termination_contact_indices.tolist()}")
            print(f"[Go2W] termination_contact_bodies: {termination_contact_names}")
        else:
            print(
                "[Go2W] termination_contact_names is empty. No contact-based termination bodies are configured."
            )

        hip_names = ["FR_hip_joint", "FL_hip_joint", "RR_hip_joint", "RL_hip_joint"]
        self.hip_indices = torch.zeros(
            len(hip_names), dtype=torch.long, device=self.device, requires_grad=False
        )
        for i, name in enumerate(hip_names):
            self.hip_indices[i] = self.dof_names.index(name)

        thigh_names = ["FR_thigh_joint", "FL_thigh_joint", "RR_thigh_joint", "RL_thigh_joint"]
        self.thigh_indices = torch.zeros(
            len(thigh_names), dtype=torch.long, device=self.device, requires_grad=False
        )
        for i, name in enumerate(thigh_names):
            self.thigh_indices[i] = self.dof_names.index(name)

        calf_names = ["FR_calf_joint", "FL_calf_joint", "RR_calf_joint", "RL_calf_joint"]
        self.calf_indices = torch.zeros(
            len(calf_names), dtype=torch.long, device=self.device, requires_grad=False
        )
        for i, name in enumerate(calf_names):
            self.calf_indices[i] = self.dof_names.index(name)

        wheel_names = []
        if hasattr(self.cfg.asset, "wheel_name"):
            for name in self.cfg.asset.wheel_name:
                wheel_names.extend([s for s in self.dof_names if name in s])

        self.wheel_indices = torch.zeros(
            len(wheel_names), dtype=torch.long, device=self.device, requires_grad=False
        )
        for i in range(len(wheel_names)):
            self.wheel_indices[i] = self.gym.find_actor_dof_handle(
                self.envs[0], self.actor_handles[0], wheel_names[i]
            )

        print("=" * 80)
        print(f"Go2W has {self.num_dofs} joints including {len(wheel_names)} wheels.")

        print("=" * 80)

        if self.use_warp_depth:
            n_warp = len(self._warp_cam_pitch_angles)
            expected_warp = (
                int(self._warp_camera_env_mask.sum().item())
                if hasattr(self, "_warp_camera_env_mask")
                else self.num_envs
            )
            assert n_warp == expected_warp, (
                f"warp camera count {n_warp} != expected {expected_warp} (fullmask envs skip warp)"
            )
            if n_warp == 0:
                self.warp_cam_local_quats = torch.zeros(0, 4, dtype=torch.float32, device=self.device)
                self.cam_local_offset = torch.zeros(0, 3, dtype=torch.float32, device=self.device)
            else:
                angles = np.array(self._warp_cam_pitch_angles, dtype=np.float64)
                self.warp_cam_local_quats = compute_camera_local_quats(angles).to(self.device)
                if getattr(self.cfg.depth, "randomize_camera_position", False):
                    assert len(self._warp_cam_position_offsets) == n_warp, (
                        "warp camera position list length must match warp env count when DR is on"
                    )
                    self.cam_local_offset = torch.tensor(
                        np.stack(self._warp_cam_position_offsets),
                        dtype=torch.float32,
                        device=self.device,
                    )
                else:
                    base = torch.tensor(
                        self.cfg.depth.position,
                        dtype=torch.float32,
                        device=self.device,
                    )
                    self.cam_local_offset = base.unsqueeze(0).repeat(n_warp, 1)

    def _get_env_origins(self):
        """Sets environment origins. On rough terrain the origins are defined by the terrain platforms.
        Otherwise create a grid.
        """
        if self.cfg.terrain.mesh_type in ["heightfield", "trimesh"]:
            self.custom_origins = True
            self.env_origins = torch.zeros(self.num_envs, 3, device=self.device, requires_grad=False)
            self.env_class = torch.zeros(self.num_envs, device=self.device, requires_grad=False)
            # put robots at the origins defined by the terrain
            max_init_level = self.cfg.terrain.max_init_terrain_level
            if not self.cfg.terrain.curriculum:
                max_init_level = self.cfg.terrain.num_rows - 1
            self.terrain_levels = torch.randint(0, max_init_level + 1, (self.num_envs,), device=self.device)
            if getattr(getattr(self.cfg, "cts", None), "enabled", False):
                num_cols = self.cfg.terrain.num_cols
                seed = getattr(self.cfg, "seed", None)
                self.terrain_col_names = build_col_terrain_names(self.terrain, self.cfg.terrain.num_cols)
                (
                    teacher_num_envs,
                    student_num_envs,
                    self.teacher_env_idxs,
                    self.student_env_idxs,
                ) = compute_cts_env_split(
                    self.num_envs,
                    getattr(self.cfg.cts, "teacher_env_ratio", 0.875),
                    self.device,
                )
                depth_count = self._get_cts_depth_env_count()
                self.depth_env_idxs = self.student_env_idxs[:depth_count]
                remaining_student_env_idxs = self.student_env_idxs[depth_count:]
                clear_frac = getattr(self.cfg.cts, "depth_clear_fraction", 2.0 / 3.0)
                self.depth_clear_env_idxs, self.depth_fullmask_env_idxs = split_depth_env_subsets(
                    self.depth_env_idxs, clear_frac
                )

                teacher_types = stratified_terrain_types(
                    teacher_num_envs,
                    num_cols,
                    self.device,
                    seed=seed,
                )
                n_clear = self.depth_clear_env_idxs.numel()
                n_full = self.depth_fullmask_env_idxs.numel()
                depth_clear_types = stratified_terrain_types(
                    n_clear,
                    num_cols,
                    self.device,
                    seed=(seed + 1) if seed is not None else None,
                )
                depth_fullmask_types = stratified_terrain_types_for_fullmask(
                    n_full,
                    self.terrain_col_names,
                    getattr(self.cfg.cts, "fullmask_terrain_dict", {}),
                    self.device,
                    seed=(seed + 2) if seed is not None else None,
                )
                remaining_student_types = stratified_terrain_types(
                    remaining_student_env_idxs.numel(),
                    num_cols,
                    self.device,
                    seed=(seed + 3) if seed is not None else None,
                )

                self.terrain_types = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
                self.terrain_types[self.teacher_env_idxs] = teacher_types
                if n_clear > 0:
                    self.terrain_types[self.depth_clear_env_idxs] = depth_clear_types
                if n_full > 0:
                    self.terrain_types[self.depth_fullmask_env_idxs] = depth_fullmask_types
                if remaining_student_env_idxs.numel() > 0:
                    self.terrain_types[remaining_student_env_idxs] = remaining_student_types
                self.cts_depth_env_idxs = self.depth_env_idxs
                self.cts_warp_depth_env_idxs = self.depth_clear_env_idxs.clone()
                self._setup_cts_depth_index_maps()
                self._init_depth_mask_curriculum()
                print(
                    f"[Go2W CTS depth] total={self.depth_env_idxs.numel()} "
                    f"warp(clear)={self.cts_warp_depth_env_idxs.numel()} "
                    f"fullmask(no warp)={self.depth_fullmask_env_idxs.numel()}"
                )
            else:
                self.teacher_env_idxs = None
                self.student_env_idxs = None
                self.depth_env_idxs = None
                self.terrain_types = torch.div(
                    torch.arange(self.num_envs, device=self.device),
                    (self.num_envs / self.cfg.terrain.num_cols),
                    rounding_mode="floor",
                ).to(torch.long)
            self.max_terrain_level = self.cfg.terrain.num_rows
            if not hasattr(self, "terrain_col_names"):
                self.terrain_col_names = build_col_terrain_names(self.terrain, self.cfg.terrain.num_cols)
            self.terrain_origins = torch.from_numpy(self.terrain.env_origins).to(self.device).to(torch.float)
            self.env_origins[:] = self.terrain_origins[self.terrain_levels, self.terrain_types]

            self.terrain_class = torch.from_numpy(self.terrain.terrain_type).to(self.device).to(torch.float)
            self.env_class[:] = self.terrain_class[self.terrain_levels, self.terrain_types]

            self.terrain_goals = torch.from_numpy(self.terrain.goals).to(self.device).to(torch.float)
            self.terrain_goal_count = (
                torch.from_numpy(self.terrain.goal_counts).to(self.device).to(torch.long)
            )
            self.env_goals = torch.zeros(
                self.num_envs,
                self.cfg.terrain.num_goals + self.cfg.env.num_future_goal_obs,
                3,
                device=self.device,
                requires_grad=False,
            )
            self.env_goal_count = self.terrain_goal_count[self.terrain_levels, self.terrain_types]
            self.cur_goal_idx = torch.zeros(
                self.num_envs, device=self.device, requires_grad=False, dtype=torch.long
            )
            temp = self.terrain_goals[self.terrain_levels, self.terrain_types]
            last_col = temp[:, -1].unsqueeze(1)
            self.env_goals[:] = torch.cat(
                (temp, last_col.repeat(1, self.cfg.env.num_future_goal_obs, 1)), dim=1
            )[:]
            self.cur_goals = self._gather_cur_goals()
            self.next_goals = self._gather_cur_goals(future=1)

        else:
            self.custom_origins = False
            self.env_origins = torch.zeros(self.num_envs, 3, device=self.device, requires_grad=False)
            self.env_goal_count = torch.full(
                (self.num_envs,),
                self.cfg.terrain.num_goals,
                device=self.device,
                dtype=torch.long,
                requires_grad=False,
            )
            # create a grid of robots
            num_cols = np.floor(np.sqrt(self.num_envs))
            num_rows = np.ceil(self.num_envs / num_cols)
            xx, yy = torch.meshgrid(torch.arange(num_rows), torch.arange(num_cols), indexing="ij")
            spacing = self.cfg.env.env_spacing
            self.env_origins[:, 0] = spacing * xx.flatten()[: self.num_envs]
            self.env_origins[:, 1] = spacing * yy.flatten()[: self.num_envs]
            self.env_origins[:, 2] = 0.0

    def _parse_cfg(self, cfg):
        self.dt = self.cfg.control.decimation * self.sim_params.dt
        self.obs_scales = self.cfg.normalization.obs_scales
        self.reward_scales = class_to_dict(self.cfg.rewards.scales)
        reward_norm_factor = 1  # np.sum(list(self.reward_scales.values()))
        for rew in self.reward_scales:
            self.reward_scales[rew] = self.reward_scales[rew] / reward_norm_factor
        if self.cfg.commands.curriculum:
            self.command_ranges = class_to_dict(self.cfg.commands.ranges)
        else:
            self.command_ranges = class_to_dict(self.cfg.commands.max_ranges)
        self._apply_zero_velocity_command_curriculum()
        if self.cfg.terrain.mesh_type not in ["heightfield", "trimesh"]:
            self.cfg.terrain.curriculum = False
        self.max_episode_length_s = self.cfg.env.episode_length_s
        self.max_episode_length = np.ceil(self.max_episode_length_s / self.dt)

        self.cfg.domain_rand.push_interval = np.ceil(self.cfg.domain_rand.push_interval_s / self.dt)

    def _draw_height_samples(self):
        """Draws visualizations for dubugging (slows down simulation a lot).
        Default behaviour: draws height measurement points
        """
        # draw height lines
        if not self.terrain.cfg.measure_heights:
            return
        self.gym.refresh_rigid_body_state_tensor(self.sim)
        sphere_geom = gymutil.WireframeSphereGeometry(0.02, 4, 4, None, color=(1, 1, 0))
        i = self.lookat_id
        base_pos = (self.root_states[i, :3]).cpu().numpy()
        heights = self.measured_heights[i].cpu().numpy()
        height_points = (
            quat_apply_yaw(self.base_quat[i].repeat(heights.shape[0]), self.height_points[i]).cpu().numpy()
        )
        for j in range(heights.shape[0]):
            x = height_points[j, 0] + base_pos[0]
            y = height_points[j, 1] + base_pos[1]
            z = heights[j]
            sphere_pose = gymapi.Transform(gymapi.Vec3(x, y, z), r=None)
            gymutil.draw_lines(sphere_geom, self.gym, self.viewer, self.envs[i], sphere_pose)

    def _draw_goals(self):
        sphere_geom = gymutil.WireframeSphereGeometry(0.1, 32, 32, None, color=(1, 0, 0))
        sphere_geom_cur = gymutil.WireframeSphereGeometry(0.1, 32, 32, None, color=(0, 0, 1))
        sphere_geom_reached = gymutil.WireframeSphereGeometry(
            self.cfg.env.next_goal_threshold, 32, 32, None, color=(0, 1, 0)
        )
        goals = (
            self.terrain_goals[self.terrain_levels[self.lookat_id], self.terrain_types[self.lookat_id]]
            .cpu()
            .numpy()
        )
        for i, goal in enumerate(goals):
            goal_xy = goal[:2] + self.terrain.cfg.border_size
            pts = (goal_xy / self.terrain.cfg.horizontal_scale).astype(int)
            goal_z = self.height_samples[pts[0], pts[1]].cpu().item() * self.terrain.cfg.vertical_scale
            pose = gymapi.Transform(gymapi.Vec3(goal[0], goal[1], goal_z), r=None)
            if i == self.cur_goal_idx[self.lookat_id].cpu().item():
                gymutil.draw_lines(sphere_geom_cur, self.gym, self.viewer, self.envs[self.lookat_id], pose)
                if self.reached_goal_ids[self.lookat_id]:
                    gymutil.draw_lines(
                        sphere_geom_reached, self.gym, self.viewer, self.envs[self.lookat_id], pose
                    )
            else:
                gymutil.draw_lines(sphere_geom, self.gym, self.viewer, self.envs[self.lookat_id], pose)

        if not self.cfg.depth.use_camera:
            sphere_geom_arrow = gymutil.WireframeSphereGeometry(0.02, 16, 16, None, color=(1, 0.35, 0.25))
            pose_robot = self.root_states[self.lookat_id, :3].cpu().numpy()
            for i in range(5):
                norm = torch.norm(self.target_pos_rel, dim=-1, keepdim=True)
                target_vec_norm = self.target_pos_rel / (norm + 1e-5)
                pose_arrow = (
                    pose_robot[:2] + 0.1 * (i + 3) * target_vec_norm[self.lookat_id, :2].cpu().numpy()
                )
                pose = gymapi.Transform(gymapi.Vec3(pose_arrow[0], pose_arrow[1], pose_robot[2]), r=None)
                gymutil.draw_lines(sphere_geom_arrow, self.gym, self.viewer, self.envs[self.lookat_id], pose)

            sphere_geom_arrow = gymutil.WireframeSphereGeometry(0.02, 16, 16, None, color=(0, 1, 0.5))
            for i in range(5):
                norm = torch.norm(self.next_target_pos_rel, dim=-1, keepdim=True)
                target_vec_norm = self.next_target_pos_rel / (norm + 1e-5)
                pose_arrow = (
                    pose_robot[:2] + 0.2 * (i + 3) * target_vec_norm[self.lookat_id, :2].cpu().numpy()
                )
                pose = gymapi.Transform(gymapi.Vec3(pose_arrow[0], pose_arrow[1], pose_robot[2]), r=None)
                gymutil.draw_lines(sphere_geom_arrow, self.gym, self.viewer, self.envs[self.lookat_id], pose)

    def _draw_feet(self):
        if hasattr(self, "feet_at_edge"):
            non_edge_geom = gymutil.WireframeSphereGeometry(0.02, 16, 16, None, color=(0, 1, 0))
            edge_geom = gymutil.WireframeSphereGeometry(0.02, 16, 16, None, color=(1, 0, 0))

            feet_pos = self.rigid_body_states[:, self.feet_indices, :3]
            env_id = self.lookat_id
            for i in range(4):
                pose = gymapi.Transform(
                    gymapi.Vec3(feet_pos[env_id, i, 0], feet_pos[env_id, i, 1], feet_pos[env_id, i, 2]),
                    r=None,
                )
                if self.feet_at_edge[env_id, i]:
                    gymutil.draw_lines(edge_geom, self.gym, self.viewer, self.envs[env_id], pose)
                else:
                    gymutil.draw_lines(non_edge_geom, self.gym, self.viewer, self.envs[env_id], pose)

    def _init_height_points(self):
        """Returns points at which the height measurments are sampled (in base frame)

        Returns:
            [torch.Tensor]: Tensor of shape (num_envs, self.num_height_points, 3)
        """
        y = torch.tensor(self.cfg.terrain.measured_points_y, device=self.device, requires_grad=False)
        x = torch.tensor(self.cfg.terrain.measured_points_x, device=self.device, requires_grad=False)
        grid_x, grid_y = torch.meshgrid(x, y, indexing="ij")

        self.num_height_points = grid_x.numel()
        points = torch.zeros(
            self.num_envs, self.num_height_points, 3, device=self.device, requires_grad=False
        )
        for i in range(self.num_envs):
            offset = torch_rand_float(
                -self.cfg.terrain.measure_horizontal_noise,
                self.cfg.terrain.measure_horizontal_noise,
                (self.num_height_points, 2),
                device=self.device,
            ).squeeze()
            xy_noise = (
                torch_rand_float(
                    -self.cfg.terrain.measure_horizontal_noise,
                    self.cfg.terrain.measure_horizontal_noise,
                    (self.num_height_points, 2),
                    device=self.device,
                ).squeeze()
                + offset
            )
            points[i, :, 0] = grid_x.flatten() + xy_noise[:, 0]
            points[i, :, 1] = grid_y.flatten() + xy_noise[:, 1]
        return points

    def get_foot_contacts(self):
        foot_contacts_bool = self.contact_forces[:, self.feet_indices, 2] > 10
        if self.cfg.env.include_foot_contacts:
            return foot_contacts_bool
        else:
            return torch.zeros_like(foot_contacts_bool).to(self.device)

    def _get_heights(self, env_ids=None):
        """Samples heights of the terrain at required points around each robot.
            The points are offset by the base's position and rotated by the base's yaw

        Args:
            env_ids (List[int], optional): Subset of environments for which to return the heights. Defaults to None.

        Raises:
            NameError: [description]

        Returns:
            [type]: [description]
        """
        if self.cfg.terrain.mesh_type == "plane":
            return torch.zeros(self.num_envs, self.num_height_points, device=self.device, requires_grad=False)
        elif self.cfg.terrain.mesh_type == "none":
            raise NameError("Can't measure height with terrain mesh type 'none'")

        if env_ids:
            points = quat_apply_yaw(
                self.base_quat[env_ids].repeat(1, self.num_height_points), self.height_points[env_ids]
            ) + (self.root_states[env_ids, :3]).unsqueeze(1)
        else:
            points = quat_apply_yaw(self.base_quat.repeat(1, self.num_height_points), self.height_points) + (
                self.root_states[:, :3]
            ).unsqueeze(1)

        points += self.terrain.cfg.border_size
        points = (points / self.terrain.cfg.horizontal_scale).long()
        px = points[:, :, 0].view(-1)
        py = points[:, :, 1].view(-1)
        px = torch.clip(px, 0, self.height_samples.shape[0] - 2)
        py = torch.clip(py, 0, self.height_samples.shape[1] - 2)

        heights1 = self.height_samples[px, py]
        heights2 = self.height_samples[px + 1, py]
        heights3 = self.height_samples[px, py + 1]
        heights = torch.min(heights1, heights2)
        heights = torch.min(heights, heights3)

        return heights.view(self.num_envs, -1) * self.terrain.cfg.vertical_scale

    def _get_heights_points(self, coords, env_ids=None):
        if env_ids:
            points = coords[env_ids]
        else:
            points = coords

        points = (points / self.terrain.cfg.horizontal_scale).long()
        px = points[:, :, 0].view(-1)
        py = points[:, :, 1].view(-1)
        px = torch.clip(px, 0, self.height_samples.shape[0] - 2)
        py = torch.clip(py, 0, self.height_samples.shape[1] - 2)

        heights1 = self.height_samples[px, py]
        heights2 = self.height_samples[px + 1, py]
        heights3 = self.height_samples[px, py + 1]
        heights = torch.min(heights1, heights2)
        heights = torch.min(heights, heights3)

        return heights.view(self.num_envs, -1) * self.terrain.cfg.vertical_scale

    ################## parkour rewards ##################

    # def _reward_tracking_goal_vel(self):
    #     norm = torch.norm(self.target_pos_rel, dim=-1, keepdim=True)
    #     rew = torch.minimum(torch.sum(target_vec_norm * cur_vel, dim=-1), self.commands[:, 0]) / (self.commands[:, 0] + 1e-5)
    #     return rew

    def _reward_termination(self):
        # Terminal reward / penalty
        return self.reset_buf * ~self.time_out_buf

    def _reward_tracking_goal_vel(self):
        norm = torch.norm(self.target_pos_rel, dim=-1, keepdim=True)
        target_vec_norm = self.target_pos_rel / (norm + 1e-5)
        cur_vel = self.root_states[:, 7:9]
        cmd = self.commands[:, 0]
        rew_move = torch.minimum(torch.sum(target_vec_norm * cur_vel, dim=-1), cmd) / (cmd + 1e-5)
        # Zero velocity command (Eq.6): encourage standstill when cx ≈ 0
        v = self.root_states[:, 7:9]
        rew_zero = 1.0 / (1.0 + torch.norm(v, dim=-1))
        eps = getattr(self.cfg.rewards, "zero_vel_cmd_eps", 1e-3)
        rew = torch.where(cmd > eps, rew_move, rew_zero)
        return rew

    def _reward_tracking_yaw(self):
        rew = torch.exp(-torch.abs(wrap_to_pi(self.target_yaw - self.yaw)))
        return rew

    def _reward_lin_vel_z(self):
        rew = torch.square(self.base_lin_vel[:, 2])
        rew[self.env_class != 17] *= 0.5  # Half weight off flat terrain.
        return rew

    def _reward_ang_vel_xy(self):
        return torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1)

    def _reward_orientation(self):
        rew = torch.sum(torch.square(self.projected_gravity[:, :2]), dim=1)
        rew[self.env_class == 21] = 0.0
        rew[self.env_class == 18] = 0.0
        rew[self.env_class == 19] = 0.0
        return rew

    def _reward_dof_acc(self):
        dof_acc = (self.last_dof_vel - self.dof_vel) / self.dt
        mask = torch.ones(self.num_dof, dtype=torch.bool, device=self.device)
        mask[self.wheel_indices] = False
        return torch.sum(torch.square(dof_acc[:, mask]), dim=1)

    def _reward_dof_vel(self):
        mask = torch.ones(self.num_dof, dtype=torch.bool, device=self.device)
        mask[self.wheel_indices] = False
        return torch.sum(torch.square(self.dof_vel[:, mask]), dim=1)

    def _reward_wheel_acc(self):
        wheel_acc = (self.last_dof_vel[:, self.wheel_indices] - self.dof_vel[:, self.wheel_indices]) / self.dt
        return torch.sum(torch.square(wheel_acc), dim=1)

    def _reward_wheel_vel(self):
        wheel_vel = self.dof_vel[:, self.wheel_indices]
        return torch.sum(torch.square(wheel_vel), dim=1)

    def _reward_collision(self):
        return torch.sum(
            1.0 * (torch.norm(self.contact_forces[:, self.penalised_contact_indices, :], dim=-1) > 0.1), dim=1
        )

    def _reward_action_rate(self):
        return torch.norm(self.last_actions - self.actions, dim=1)

    def _reward_delta_torques(self):
        return torch.sum(torch.square(self.torques - self.last_torques), dim=1)

    def _reward_torques(self):
        return torch.sum(torch.square(self.torques), dim=1)

    def _reward_power(self):
        return torch.sum(torch.abs(self.torques * self.dof_vel), dim=1)

    def _reward_torque_limits(self):
        return torch.sum(
            (torch.abs(self.torques) - self.torque_limits * self.cfg.rewards.soft_torque_limit).clip(min=0.0),
            dim=1,
        )

    def _reward_dof_vel_limits(self):
        return torch.sum(
            (torch.abs(self.dof_vel) - self.dof_vel_limits * self.cfg.rewards.soft_dof_vel_limit).clip(
                min=0.0, max=1.0
            ),
            dim=1,
        )

    def _reward_dof_pos_limits(self):
        # Penalize dof positions too close to the limit
        out_of_limits = -(self.dof_pos - self.dof_pos_limits[:, 0]).clip(max=0.0)  # lower limit
        out_of_limits += (self.dof_pos - self.dof_pos_limits[:, 1]).clip(min=0.0)
        return torch.sum(out_of_limits, dim=1)

    def _reward_hip_pos(self):
        return torch.sum(
            torch.square(self.dof_pos[:, self.hip_indices] - self.default_dof_pos[:, self.hip_indices]), dim=1
        )

    def _reward_dof_error(self):
        dof_error_vec = self.dof_pos - self.default_dof_pos
        dof_error_vec[:, self.wheel_indices] = 0
        dof_error = torch.sum(torch.square(dof_error_vec), dim=1)
        return dof_error

    def _reward_feet_stumble(self):
        # Penalize feet hitting vertical surfaces
        rew = torch.any(
            torch.norm(self.contact_forces[:, self.feet_indices, :2], dim=2)
            > 4 * torch.abs(self.contact_forces[:, self.feet_indices, 2]),
            dim=1,
        ).float()
        # On parkour_step terrain the wheel may legitimately push against a vertical
        # platform face, so suppress this penalty entirely for that terrain class.
        rew[self.env_class == 18] = 0.0
        rew[self.env_class == 19] = 0.0
        return rew

    def _reward_feet_edge(self):
        feet_pos_xy = (
            (
                (self.rigid_body_states[:, self.feet_indices, :2] + self.terrain.cfg.border_size)
                / self.cfg.terrain.horizontal_scale
            )
            .round()
            .long()
        )  # (num_envs, 4, 2)
        feet_pos_xy[..., 0] = torch.clip(feet_pos_xy[..., 0], 0, self.x_edge_mask.shape[0] - 1)
        feet_pos_xy[..., 1] = torch.clip(feet_pos_xy[..., 1], 0, self.x_edge_mask.shape[1] - 1)
        feet_at_edge = self.x_edge_mask[feet_pos_xy[..., 0], feet_pos_xy[..., 1]]

        self.feet_at_edge = self.contact_filt & feet_at_edge
        rew = (self.terrain_levels > 3) * torch.sum(self.feet_at_edge, dim=-1)
        rew[self.env_class == 21] = 0.0
        rew[self.env_class == 18] = 0.0
        return rew
