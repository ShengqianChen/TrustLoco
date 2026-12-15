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

import time
import os
import re
from collections import deque
import statistics

import torch
from copy import copy

from rsl_rl.algorithms import ParkourCTS
from rsl_rl.modules import ActorCriticRMA, Estimator, DepthAutoEncoder, RecurrentDepthBackboneTrustMHA
from rsl_rl.env import VecEnv


class OnPolicyRunner:
    def __init__(self, env: VecEnv, train_cfg, log_dir=None, metric_logger=None, device="cpu"):
        self.cfg = train_cfg["runner"]
        self.alg_cfg = train_cfg["algorithm"]
        self.policy_cfg = train_cfg["policy"]
        self.estimator_cfg = train_cfg["estimator"]
        self.depth_encoder_cfg = train_cfg["depth_encoder"]
        self.cts_cfg = train_cfg.get("cts", {})
        self.metric_logger = metric_logger
        if (
            self.cfg["algorithm_class_name"] != "ParkourCTS"
            or self.depth_encoder_cfg["fusion_type"] != "trust_mha"
        ):
            raise ValueError("TrustLoco uses ParkourCTS with the trust_mha encoder.")
        self.device = device
        self.env = env

        print("TrustLoco policy with privileged training observations")
        actor_critic: ActorCriticRMA = ActorCriticRMA(
            self.env.cfg.env.n_proprio,
            self.env.cfg.env.n_scan,
            self.env.num_obs,
            self.env.cfg.env.n_priv_latent,
            self.env.cfg.env.n_priv,
            self.env.cfg.env.history_len,
            self.env.num_actions,
            **self.policy_cfg,
        ).to(self.device)
        estimator = Estimator(
            input_dim=env.cfg.env.n_proprio,
            output_dim=env.cfg.env.n_priv,
            hidden_dims=self.estimator_cfg["hidden_dims"],
        ).to(self.device)
        # Depth encoder
        self.if_depth = self.depth_encoder_cfg["if_depth"]
        if self.if_depth:
            hist_len = getattr(getattr(env.cfg.depth, "mask", None), "proprio_hist_len", 5)
            depth_h, depth_w = env.cfg.depth.resized[1], env.cfg.depth.resized[0]
            depth_encoder = RecurrentDepthBackboneTrustMHA(
                env.cfg,
                proprio_hist_len=hist_len,
                d_model=int(self.depth_encoder_cfg.get("d_model", 8)),
                n_heads=int(self.depth_encoder_cfg.get("n_heads", 2)),
                num_patches=int(self.depth_encoder_cfg.get("num_patches", 25)),
                patch_grid=tuple(self.depth_encoder_cfg.get("patch_grid", (5, 5))),
                proprio_num_tokens=int(self.depth_encoder_cfg.get("proprio_num_tokens", 8)),
                proprio_hidden_dim=int(self.depth_encoder_cfg.get("proprio_hidden_dim", 64)),
                query_hidden_dim=int(self.depth_encoder_cfg.get("query_hidden_dim", 32)),
                gru_hidden_dim=int(self.depth_encoder_cfg.get("hidden_dims", 512)),
                use_key_padding_mask=bool(self.depth_encoder_cfg.get("use_key_padding_mask", True)),
                height=int(depth_h),
                width=int(depth_w),
            ).to(self.device)
            self.depth_encoder_cfg["d_fill"] = getattr(getattr(env.cfg.depth, "mask", None), "d_fill", -1.0)
            depth_actor = None
        else:
            raise ValueError("TrustLoco requires depth observations.")

        self.depth_ae_cfg = {
            "enabled": bool(self.cts_cfg.get("depth_ae_enabled", False)),
            "learning_rate": float(self.cts_cfg.get("depth_ae_learning_rate", 1e-4)),
            "loss_coef": float(self.cts_cfg.get("depth_ae_loss_coef", 1.0)),
            "latent_dim": int(self.cts_cfg.get("depth_ae_latent_dim", 32)),
            "minibatch": int(self.cts_cfg.get("depth_ae_minibatch", 512)),
        }
        if self.if_depth and self.depth_ae_cfg["enabled"]:
            depth_w, depth_h = env.cfg.depth.resized
            depth_ae = DepthAutoEncoder(
                image_shape=(depth_h, depth_w),
                latent_dim=self.depth_ae_cfg["latent_dim"],
            ).to(self.device)
        else:
            depth_ae = None

        estimator_cfg_cts = dict(self.estimator_cfg)
        estimator_cfg_cts["num_hist"] = env.cfg.env.history_len
        alg_kwargs = dict(self.alg_cfg)
        alg_kwargs.setdefault(
            "depth_mask_d_fill",
            float(getattr(getattr(env.cfg.depth, "mask", None), "d_fill", -1.0)),
        )
        self.alg = ParkourCTS(
            actor_critic,
            estimator,
            estimator_cfg_cts,
            depth_encoder,
            self.depth_encoder_cfg,
            depth_actor,
            self.env.num_envs,
            depth_ae=depth_ae,
            depth_ae_paras=self.depth_ae_cfg,
            device=self.device,
            **alg_kwargs,
        )
        if hasattr(self.alg, "set_env"):
            self.alg.set_env(self.env)
        self.num_steps_per_env = self.cfg["num_steps_per_env"]
        self.save_interval = self.cfg["save_interval"]
        self.dagger_update_freq = self.alg_cfg["dagger_update_freq"]

        self.alg.init_storage(
            self.env.num_envs,
            self.num_steps_per_env,
            [self.env.num_obs],
            [self.env.num_privileged_obs],
            [self.env.num_actions],
        )

        self.learn = self.learn_cts
        if hasattr(self.env, "set_cts_depth_env_idxs") and getattr(self.alg, "if_depth", False):
            if hasattr(self.env, "depth_env_idxs") and self.env.depth_env_idxs is not None:
                depth_idxs = self.env.depth_env_idxs
            else:
                depth_idxs = self.alg.depth_env_idxs
            if not torch.equal(depth_idxs, self.alg.depth_env_idxs):
                raise ValueError(
                    "CTS env/alg depth env indices mismatch: "
                    f"env={depth_idxs.tolist()[:5]}... alg={self.alg.depth_env_idxs.tolist()[:5]}..."
                )
            self.env.set_cts_depth_env_idxs(depth_idxs)
            warp_n = (
                int(self.env.cts_warp_depth_env_idxs.numel())
                if hasattr(self.env, "cts_warp_depth_env_idxs")
                and self.env.cts_warp_depth_env_idxs is not None
                else -1
            )
            print(
                "[CTS split] "
                f"teacher={self.alg.teacher_num_envs} "
                f"depth={self.alg.depth_num_envs} "
                f"depth_buffer={depth_idxs.numel()} "
                f"warp_render={warp_n} "
                f"teacher_ratio={self.alg.teacher_num_envs / max(self.env.num_envs, 1):.3f}"
            )
        # Log
        self.log_dir = log_dir
        self.tot_timesteps = 0
        self.tot_time = 0
        self.current_learning_iteration = 0
        self.reward_curriculum = self.cfg.get("reward_curriculum", [])
        self.curriculum_coef_values = {}

    def _add_depth_stack_info(self, infos):
        if not (self.if_depth and getattr(self.alg, "if_depth", False)):
            infos["depth_stack"] = None
            return infos
        if not infos.get("depth_frame_new", False):
            infos["depth_stack"] = None
            return infos
        if not self.depth_ae_cfg.get("enabled", False):
            infos["depth_stack"] = None
            return infos
        depth_buffer = getattr(self.env, "depth_buffer", None)
        if depth_buffer is None:
            infos["depth_stack"] = None
        else:
            # AE: latest frame only [N, 1, H, W]
            infos["depth_stack"] = depth_buffer[:, -1:].clone().to(self.device)
        return infos

    def _compute_linear_schedule_value(self, it, start_iter, end_iter, start_coef, end_coef):
        if it <= start_iter:
            return start_coef
        if it >= end_iter:
            return end_coef
        span = max(end_iter - start_iter, 1)
        alpha = float(it - start_iter) / float(span)
        return (1.0 - alpha) * start_coef + alpha * end_coef

    def _apply_reward_curriculum(self, it):
        # env.reward_scales stores dt-scaled coefficients.
        self.curriculum_coef_values = {}
        if not self.reward_curriculum:
            return

        for item in self.reward_curriculum:
            # Expected item format:
            # {
            #   "name": "torque_limits",
            #   "start_iter": 1000,
            #   "end_iter": 2000,
            #   "start_coef": 0.0,
            #   "end_coef": -10.0,
            # }
            name = item.get("name", None)
            if name is None:
                continue

            start_iter = int(item.get("start_iter", 0))
            end_iter = int(item.get("end_iter", start_iter))
            start_coef = float(item.get("start_coef", 0.0))
            end_coef = float(item.get("end_coef", start_coef))
            coef = self._compute_linear_schedule_value(it, start_iter, end_iter, start_coef, end_coef)
            self.curriculum_coef_values[name] = coef
            if hasattr(self.env, "reward_scales") and (name in self.env.reward_scales):
                self.env.reward_scales[name] = coef * self.env.dt

    def learn_cts(self, num_learning_iterations, init_at_random_ep_len=False):
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf,
                high=int(self.env.max_episode_length),
            )

        obs = self.env.get_observations().to(self.device)
        privileged_obs = self.env.get_privileged_observations()
        critic_obs = privileged_obs if privileged_obs is not None else obs
        critic_obs = critic_obs.to(self.device)
        infos = {}
        if self.if_depth and getattr(self.alg, "if_depth", False):
            depth = getattr(self.env, "depth_buffer", None)
            infos["depth"] = depth[:, -1].to(self.device) if depth is not None else None
            infos["depth_frame_new"] = infos["depth"] is not None
            if hasattr(self.env, "depth_mask_curriculum") and self.env.depth_mask_curriculum is not None:
                infos["depth_mask_patch"] = self.env.depth_mask_curriculum.mask_patch.clone()
                infos["depth_is_fullmask"] = self.env.depth_mask_curriculum.is_fullmask.clone()
            else:
                n_d = infos["depth"].shape[0] if infos["depth"] is not None else 0
                num_patches = int(getattr(getattr(self.env.cfg.depth, "mask", None), "num_patches", 25))
                infos["depth_mask_patch"] = torch.ones(n_d, num_patches, dtype=torch.bool, device=self.device)
                infos["depth_is_fullmask"] = torch.zeros(n_d, dtype=torch.bool, device=self.device)
        else:
            infos["depth"] = None
            infos["depth_frame_new"] = False
        self._add_depth_stack_info(infos)
        infos["delta_yaw_ok"] = torch.ones(self.env.num_envs, dtype=torch.bool, device=self.device)

        # CTS depth status banner (startup)
        depth_active = bool(self.if_depth and getattr(self.alg, "if_depth", False))
        print(
            "[CTS depth status] "
            f"use_camera(if_depth_cfg)={self.if_depth} "
            f"alg_if_depth={getattr(self.alg, 'if_depth', False)} "
            f"depth_active={depth_active} "
            f"teacher_envs={getattr(self.alg, 'teacher_num_envs', -1)} "
            f"student_envs={getattr(self.alg, 'student_num_envs', -1)} "
            f"depth_envs={getattr(self.alg, 'depth_num_envs', -1)} "
            f"depth_student_count={getattr(self.alg, 'depth_student_count', -1)} "
            f"teacher_ratio={getattr(self.alg, 'teacher_num_envs', 0) / max(self.env.num_envs, 1):.3f}"
        )
        if depth_active:
            depth_shape = tuple(infos["depth"].shape) if infos.get("depth") is not None else None
            print(
                "[CTS depth status] "
                f"depth_frame_new={bool(infos.get('depth_frame_new', False))} "
                f"depth_tensor_shape={depth_shape}"
            )

        self.alg.train_mode()
        ep_infos = []
        teacher_ep_infos = []
        student_ep_infos = []
        depth_ep_infos = []
        teacher_rewbuffer = deque(maxlen=100)
        teacher_lenbuffer = deque(maxlen=100)
        student_rewbuffer = deque(maxlen=100)
        student_lenbuffer = deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)
        cur_episode_length = torch.zeros(self.env.num_envs, dtype=torch.float, device=self.device)

        tot_iter = self.current_learning_iteration + num_learning_iterations
        self.start_learning_iteration = copy(self.current_learning_iteration)
        last_it = self.current_learning_iteration - 1
        for it in range(self.current_learning_iteration, tot_iter):
            setattr(self.env, "training_iteration", it)
            self._apply_reward_curriculum(it)
            start = time.time()

            for _ in range(self.num_steps_per_env):
                actions = self.alg.act(obs, critic_obs, infos, hist_encoding=False)
                obs, privileged_obs, rewards, dones, infos = self.env.step(actions)
                critic_obs = privileged_obs if privileged_obs is not None else obs
                obs = obs.to(self.device)
                critic_obs = critic_obs.to(self.device)
                rewards = rewards.to(self.device)
                dones = dones.to(self.device)
                self._add_depth_stack_info(infos)
                self.alg.process_env_step(rewards, dones, infos)

                if self.log_dir is not None:
                    cur_reward_sum += rewards
                    cur_episode_length += 1
                    new_ids = (dones > 0).nonzero(as_tuple=False).flatten()
                    if len(new_ids) > 0:
                        if "episode" in infos:
                            ep_infos.append(infos["episode"])
                        if "episode_teacher" in infos:
                            teacher_ep_infos.append(infos["episode_teacher"])
                        if "episode_student" in infos:
                            student_ep_infos.append(infos["episode_student"])
                        if "episode_depth" in infos:
                            depth_ep_infos.append(infos["episode_depth"])
                        ti = self.alg.teacher_env_idxs
                        teacher_ids = new_ids[torch.isin(new_ids, ti)]
                        teacher_rewbuffer.extend(cur_reward_sum[teacher_ids].cpu().numpy().tolist())
                        teacher_lenbuffer.extend(cur_episode_length[teacher_ids].cpu().numpy().tolist())
                        student_ids = new_ids[~torch.isin(new_ids, ti)]
                        student_rewbuffer.extend(cur_reward_sum[student_ids].cpu().numpy().tolist())
                        student_lenbuffer.extend(cur_episode_length[student_ids].cpu().numpy().tolist())
                        cur_reward_sum[new_ids] = 0
                        cur_episode_length[new_ids] = 0

            collection_time = time.time() - start
            start = time.time()
            self.alg.compute_returns(critic_obs)
            update_out = self.alg.update()
            (
                mean_value_loss,
                mean_surrogate_loss,
                mean_estimator_loss,
                mean_disc_loss,
                mean_disc_acc,
                mean_priv_reg_loss,
                priv_reg_coef,
                mean_hist_latent_loss,
                mean_depth_loss,
            ) = update_out[:9]
            mean_depth_ae_loss = update_out[9] if len(update_out) > 9 else 0.0
            learn_time = time.time() - start

            # CTS depth status summary (per iteration)
            if it == self.start_learning_iteration or (it + 1) % 20 == 0:
                dms = getattr(self.alg, "_depth_curriculum_stats", {})
                scan_grad_msg = ""
                if hasattr(self.alg, "scan_encoder_grad_stats"):
                    sg = self.alg.scan_encoder_grad_stats()
                    scan_grad_msg = (
                        f" scan_enc_grad_norm={float(sg.get('grad_norm', 0.0)):.6f}"
                        f" scan_train_ratio={float(sg.get('scan_encoder_train_sample_ratio', 0.0)):.3f}"
                    )
                sts_msg = ""
                if getattr(self.alg, "sts_enabled", False):
                    sp, tp, total = self.alg.sts_student_actor_env_counts()
                    sts_msg = (
                        f" sts_ratio={self.alg.sts_student_participation_ratio():.3f}"
                        f" student_actor={sp}/{total}"
                    )
                stage_msg = ""
                if hasattr(self.alg, "phase_status"):
                    stage_id, stage_name = self.alg.phase_status()
                    stage_msg = f" stage={stage_id}:{stage_name}"
                acts_msg = ""
                if hasattr(self.alg, "acts_status"):
                    acts = self.alg.acts_status()
                    acts_msg = (
                        f" acts_scan_ready={acts.get('scan_ready', 0.0):.0f}"
                        f" acts_scan_L={acts.get('scan_level', 0.0):.2f}"
                        f" acts_student_C={acts.get('student_competence', 0.0):.3f}"
                        f" acts_depth_C={acts.get('depth_competence', 0.0):.3f}"
                        f" acts_mask={acts.get('mask_enabled', 0.0):.0f}"
                    )
                print(
                    "[CTS iter] "
                    f"it={it} "
                    f"alg_if_depth={getattr(self.alg, 'if_depth', False)} "
                    f"depth_student_count={getattr(self.alg, 'depth_student_count', -1)} "
                    f"depth_frame_new={bool(infos.get('depth_frame_new', False))} "
                    f"mean_depth_loss={float(mean_depth_loss):.6f} "
                    f"mean_depth_ae_loss={float(mean_depth_ae_loss):.6f} "
                    f"n_fullmask={dms.get('n_fullmask', 'NA')} "
                    f"mean_visible_patches={dms.get('mean_visible_patches', 'NA')}"
                    f"{scan_grad_msg}"
                    f"{sts_msg}"
                    f"{stage_msg}"
                    f"{acts_msg}"
                )
            if getattr(self.alg, "sts_enabled", False) and (
                it == self.start_learning_iteration or (it + 1) % 100 == 0
            ):
                sp, tp, total = self.alg.sts_student_actor_env_counts()
                print(
                    "[STS status] "
                    f"iter={it} "
                    f"student_participation_ratio={self.alg.sts_student_participation_ratio():.3f} "
                    f"active_student_actor_envs={sp}/{total}"
                )

            if self.log_dir is not None:
                self.log_cts(locals())
                multiplier = 1 if it < 2500 else (2 if it < 5000 else 5)
                if it % (multiplier * self.save_interval) == 0 and it + 1 < tot_iter:
                    self.save(os.path.join(self.log_dir, f"model_{it}.pt"))
            ep_infos.clear()
            teacher_ep_infos.clear()
            student_ep_infos.clear()
            depth_ep_infos.clear()
            self.current_learning_iteration = it + 1
            last_it = it

        if last_it >= self.start_learning_iteration and self.log_dir is not None:
            self.save(os.path.join(self.log_dir, "model_{}.pt".format(last_it)))

    def _cts_terrain_names_for_logging(self):
        try:
            from legged_gym.utils.terrain import terrain_dict_types_for_logging

            names = terrain_dict_types_for_logging(self.env.cfg.terrain)
        except Exception:
            names = []
        if not names and hasattr(self.env, "terrain_col_names"):
            seen = []
            for name in self.env.terrain_col_names:
                if name not in seen:
                    seen.append(name)
            names = seen
        return names

    def _cts_terrain_type_stats(self, env_idxs, terrain_names):
        """Per sub-terrain name: env count and mean terrain level."""
        col_names = self.env.terrain_col_names
        types = self.env.terrain_types[env_idxs]
        levels = self.env.terrain_levels[env_idxs].float()
        stats = {}
        for name in terrain_names:
            matching_cols = [j for j, col_name in enumerate(col_names) if col_name == name]
            if not matching_cols:
                stats[name] = (0, None)
                continue
            col_idx_tensor = torch.tensor(matching_cols, device=types.device, dtype=types.dtype)
            mask = torch.isin(types, col_idx_tensor)
            n = int(mask.sum().item())
            if n > 0:
                stats[name] = (n, float(levels[mask].mean().item()))
            else:
                stats[name] = (0, None)
        return stats

    def _format_cts_terrain_distribution(self, role_label, env_idxs, terrain_names, pad=35):
        if env_idxs is None or len(env_idxs) == 0 or not terrain_names:
            return "", {}
        stats = self._cts_terrain_type_stats(env_idxs, terrain_names)
        prefix = role_label.lower().replace(" ", "_")
        metrics = {}
        lines = [f"{'[' + role_label + ' terrain type] env_count / mean_level':^{80}}"]
        for name in terrain_names:
            n, lvl = stats[name]
            wandb_key = name.replace(" ", "_")
            metrics[f"Terrain_{prefix}/{wandb_key}_count"] = n
            if lvl is not None:
                metrics[f"Terrain_{prefix}/{wandb_key}_mean_level"] = lvl
            lvl_s = f"{lvl:.2f}" if lvl is not None else "-"
            lines.append(f"{f'{name}:':<{pad}} env_count={n:4d}  mean_level={lvl_s}")
        return "\n".join(lines) + "\n", metrics

    def _log_depth_mask_group_distribution(self, pad=35):
        """Log depth fullmask/non-fullmask counts and per-terrain level stats."""
        if not (
            hasattr(self.env, "terrain_types")
            and hasattr(self.env, "terrain_levels")
            and hasattr(self.env, "terrain_col_names")
            and hasattr(self.env, "depth_env_idxs")
            and self.env.depth_env_idxs is not None
            and len(self.env.depth_env_idxs) > 0
        ):
            return "", {}

        depth_env_idxs = self.env.depth_env_idxs
        n_depth = int(depth_env_idxs.numel())
        if n_depth <= 0:
            return "", {}

        # Priority: dynamic curriculum mask state; fallback to static fullmask split.
        if hasattr(self.env, "depth_mask_curriculum") and self.env.depth_mask_curriculum is not None:
            local_fullmask = self.env.depth_mask_curriculum.is_fullmask
            if local_fullmask is None or local_fullmask.numel() != n_depth:
                local_fullmask = torch.zeros(n_depth, dtype=torch.bool, device=depth_env_idxs.device)
        elif hasattr(self.env, "depth_fullmask_env_idxs") and self.env.depth_fullmask_env_idxs is not None:
            fullmask_set = set(int(x) for x in self.env.depth_fullmask_env_idxs.tolist())
            local_fullmask = torch.tensor(
                [int(g.item()) in fullmask_set for g in depth_env_idxs],
                dtype=torch.bool,
                device=depth_env_idxs.device,
            )
        else:
            local_fullmask = torch.zeros(n_depth, dtype=torch.bool, device=depth_env_idxs.device)

        fullmask_env_idxs = depth_env_idxs[local_fullmask]
        non_fullmask_env_idxs = depth_env_idxs[~local_fullmask]

        terrain_names = self._cts_terrain_names_for_logging()
        fullmask_s, fullmask_w = self._format_cts_terrain_distribution(
            "Depth Fullmask", fullmask_env_idxs, terrain_names, pad=pad
        )
        non_fullmask_s, non_fullmask_w = self._format_cts_terrain_distribution(
            "Depth NonFullmask", non_fullmask_env_idxs, terrain_names, pad=pad
        )

        metrics = {
            "DepthMask/fullmask_envs": int(fullmask_env_idxs.numel()),
            "DepthMask/non_fullmask_envs": int(non_fullmask_env_idxs.numel()),
        }
        metrics.update(fullmask_w)
        metrics.update(non_fullmask_w)
        text = (
            f"{'Depth fullmask/non-fullmask:':<{pad}} "
            f"{int(fullmask_env_idxs.numel())}/{int(non_fullmask_env_idxs.numel())}\n"
            + fullmask_s
            + non_fullmask_s
        )
        return text, metrics

    def _log_cts_terrain_distribution(self):
        if not (
            hasattr(self.env, "terrain_types")
            and hasattr(self.env, "terrain_levels")
            and hasattr(self.env, "terrain_col_names")
            and hasattr(self.env, "teacher_env_idxs")
            and self.env.teacher_env_idxs is not None
        ):
            return "", {}
        terrain_names = self._cts_terrain_names_for_logging()
        teacher_s, teacher_w = self._format_cts_terrain_distribution(
            "Teacher",
            self.env.teacher_env_idxs,
            terrain_names,
        )
        student_s, student_w = "", {}
        if hasattr(self.env, "student_env_idxs") and self.env.student_env_idxs is not None:
            student_s, student_w = self._format_cts_terrain_distribution(
                "Student",
                self.env.student_env_idxs,
                terrain_names,
            )
        metrics = {}
        metrics.update(teacher_w)
        metrics.update(student_w)
        return teacher_s + student_s, metrics

    def _log_curriculum_diag(self, pad=35):
        if not hasattr(self.env, "consume_curriculum_diag_by_terrain"):
            return "", {}
        stats, text = self.env.consume_curriculum_diag_by_terrain()
        metrics = {
            "CurriculumDiag/simplify_grid": float(getattr(self.env.cfg.terrain, "simplify_grid", False)),
        }
        for role, role_stats in stats.items():
            for name, acc in role_stats.items():
                n = max(acc["count"], 1)
                prog_n = max(acc.get("progress_count", acc["count"]), 1)
                terrain_key = name.replace(" ", "_")
                prefix = f"CurriculumDiag/{role}/{terrain_key}"
                metrics[f"{prefix}_resets"] = acc["count"]
                metrics[f"{prefix}_progress"] = acc["progress_sum"] / prog_n
                metrics[f"{prefix}_move_up_rate"] = acc["move_up"] / n
                metrics[f"{prefix}_move_down_rate"] = acc["move_down"] / n
                metrics[f"{prefix}_hold_rate"] = acc["hold"] / n
                metrics[f"{prefix}_level_before"] = acc["level_before_sum"] / n
                metrics[f"{prefix}_term_height_rate"] = acc["term_height"] / n
                metrics[f"{prefix}_term_timeout_rate"] = acc["term_timeout"] / n
                metrics[f"{prefix}_term_roll_pitch_rate"] = acc["term_roll_pitch"] / n
                metrics[f"{prefix}_term_contact_rate"] = acc["term_contact"] / n
        return text, metrics

    def _aggregate_ep_infos(self, ep_infos, metric_prefix="Episode_rew/", pad=35):
        ep_string = ""
        metrics = {}
        if not ep_infos:
            return ep_string, metrics
        for key in ep_infos[0]:
            infotensor = torch.tensor([], device=self.device)
            for ep_info in ep_infos:
                if not isinstance(ep_info[key], torch.Tensor):
                    ep_info[key] = torch.Tensor([ep_info[key]])
                if len(ep_info[key].shape) == 0:
                    ep_info[key] = ep_info[key].unsqueeze(0)
                infotensor = torch.cat((infotensor, ep_info[key].to(self.device)))
            value = torch.mean(infotensor)
            key_prefix = metric_prefix
            if key.startswith(("curriculum_", "term_")):
                key_prefix = metric_prefix.replace("Episode_rew_", "Episode_diag_")
            metrics[key_prefix + key] = value.item()
            ep_string += f"""{f"Mean episode {key}:":>{pad}} {value:.4f}\n"""
        return ep_string, metrics

    def log_cts(self, locs, width=80, pad=35):
        self.tot_timesteps += self.num_steps_per_env * self.env.num_envs
        self.tot_time += locs["collection_time"] + locs["learn_time"]
        iteration_time = locs["collection_time"] + locs["learn_time"]
        fps = int(self.num_steps_per_env * self.env.num_envs / max(iteration_time, 1e-6))
        mean_std = self.alg.actor_critic.std.mean()

        metrics = {
            "Train/iteration": locs["it"],
            "Train/total_timesteps": self.tot_timesteps,
            "Loss/value_function": locs["mean_value_loss"],
            "Loss/surrogate": locs["mean_surrogate_loss"],
            "Loss/estimator": locs["mean_estimator_loss"],
            "Loss/priv_regularization": locs["mean_priv_reg_loss"],
            "Loss/hist_latent": locs["mean_hist_latent_loss"],
            "Loss/hist_latent_loss": locs["mean_hist_latent_loss"],
            "Loss/depth_latent": locs["mean_depth_loss"],
            "Loss_depth/depth_ae": float(locs.get("mean_depth_ae_loss", 0.0)),
            "Loss/priv_reg_coef": locs["priv_reg_coef"],
            "Policy/mean_noise_std": mean_std.item(),
            "Train/teacher_envs": self.alg.teacher_num_envs,
            "Train/student_envs": self.alg.student_num_envs,
        }
        tbptt_stats = getattr(self.alg, "_depth_tbptt_stats", {})
        if tbptt_stats:
            metrics["Loss/depth_tbptt_buffer_frames"] = int(tbptt_stats.get("buffer_frames", 0))
            metrics["Loss/depth_tbptt_ran"] = int(tbptt_stats.get("ran", 0))
            metrics["Loss/depth_tbptt_updates"] = int(tbptt_stats.get("tbptt_updates", 0))
        metrics["Train/full_depth_actor_active"] = int(getattr(self.alg, "full_depth_actor_active", False))
        if hasattr(self.alg, "phase_status"):
            stage_id, _ = self.alg.phase_status()
            metrics["Train/cts_phase"] = int(stage_id)
        metrics["Loss/hist_latent_active"] = int(self.alg.student_num_envs > 0)
        if hasattr(self.alg, "scan_encoder_grad_stats"):
            scan_grad = self.alg.scan_encoder_grad_stats()
            metrics["Grad/scan_encoder_norm"] = float(scan_grad.get("grad_norm", 0.0))
            metrics["Grad/scan_encoder_max"] = float(scan_grad.get("grad_max", 0.0))
            metrics["Grad/scan_encoder_active_steps"] = int(scan_grad.get("grad_active_steps", 0))
            metrics["Grad/teacher_scan_new_frame_ratio"] = float(
                scan_grad.get("teacher_scan_new_frame_ratio", 0.0)
            )
            metrics["Grad/scan_encoder_train_sample_ratio"] = float(
                scan_grad.get("scan_encoder_train_sample_ratio", 0.0)
            )
            metrics["Grad/scan_encoder_frozen"] = float(scan_grad.get("frozen", 0.0))
        if getattr(self.alg, "sts_enabled", False):
            sp, tp, total = self.alg.sts_student_actor_env_counts()
            metrics["STS/participation_ratio"] = float(self.alg.sts_student_participation_ratio())
            metrics["STS/student_latent_envs"] = int(sp)
            metrics["STS/teacher_latent_envs"] = int(tp)
            metrics["STS/total_student_envs"] = int(total)
        if hasattr(self.env, "depth_clear_env_idxs") and self.env.depth_clear_env_idxs is not None:
            metrics["Train/depth_clear_envs"] = int(self.env.depth_clear_env_idxs.numel())
            metrics["Train/depth_fullmask_envs"] = int(
                getattr(self.env, "depth_fullmask_env_idxs", torch.tensor([])).numel()
            )
        dms = getattr(self.alg, "_depth_curriculum_stats", {})
        if dms:
            metrics["DepthMask/n_fullmask_batch"] = dms.get("n_fullmask", 0)
            metrics["DepthMask/mean_visible_patches"] = dms.get("mean_visible_patches", 0.0)
        dmc = getattr(self.env, "depth_mask_curriculum", None)
        if dmc is not None and hasattr(dmc, "last_stats"):
            lst = dmc.last_stats or {}
            if lst:
                metrics["DepthMaskResample/resampled"] = 1 if lst.get("resampled", False) else 0
                metrics["DepthMaskResample/phase"] = int(lst.get("phase", 0))
                metrics["DepthMaskResample/gap_envs"] = int(lst.get("gap_envs", 0))
                metrics["DepthMaskResample/always_clear_envs"] = int(lst.get("always_clear_envs", 0))
                metrics["DepthMaskResample/always_fullmask_envs"] = int(lst.get("always_fullmask_envs", 0))
                metrics["DepthMaskResample/random_partial_envs"] = int(lst.get("random_partial_envs", 0))
                metrics["DepthMaskResample/gap_mean_masked_patches"] = float(
                    lst.get("gap_mean_masked_patches", 0.0)
                )
                metrics["DepthMaskResample/random_mean_masked_patches"] = float(
                    lst.get("random_mean_masked_patches", 0.0)
                )
                metrics["DepthMaskResample/min_masked_patches"] = int(lst.get("min_masked_patches", 0))
                metrics["DepthMaskResample/max_masked_patches"] = int(lst.get("max_masked_patches", 0))
        if len(locs["teacher_rewbuffer"]) > 0:
            metrics["Train/mean_teacher_reward"] = statistics.mean(locs["teacher_rewbuffer"])
            metrics["Train/mean_teacher_episode_length"] = statistics.mean(locs["teacher_lenbuffer"])
        if len(locs.get("student_rewbuffer", [])) > 0:
            metrics["Train/mean_student_reward"] = statistics.mean(locs["student_rewbuffer"])
            metrics["Train/mean_student_episode_length"] = statistics.mean(locs["student_lenbuffer"])
        teacher_ep_string, teacher_wandb = self._aggregate_ep_infos(
            locs.get("teacher_ep_infos", []),
            metric_prefix="Episode_rew_teacher/",
        )
        student_ep_string, student_wandb = "", {}
        student_ep_string, student_wandb = self._aggregate_ep_infos(
            locs.get("student_ep_infos", []),
            metric_prefix="Episode_rew_student/",
        )
        metrics.update(teacher_wandb)
        metrics.update(student_wandb)
        terrain_string, terrain_wandb = self._log_cts_terrain_distribution()
        metrics.update(terrain_wandb)
        curriculum_diag_string, curriculum_diag_wandb = self._log_curriculum_diag()
        metrics.update(curriculum_diag_wandb)
        depth_mask_group_string, depth_mask_group_wandb = self._log_depth_mask_group_distribution()
        metrics.update(depth_mask_group_wandb)
        for rew_name, coef in self.curriculum_coef_values.items():
            metrics[f"Curriculum/{rew_name}_coef"] = coef
        if self.metric_logger is not None:
            self.metric_logger(metrics, step=locs["it"])

        header = f" \033[1m CTS learning iteration {locs['it']}/{locs['tot_iter']} \033[0m "
        env_count_line = (
            f"{'Teacher/student envs:':>{pad}} {self.alg.teacher_num_envs}/{self.alg.student_num_envs}\n"
        )
        log_string = (
            f"{'#' * width}\n"
            f"{header.center(width, ' ')}\n\n"
            f"{'Computation:':>{pad}} {fps:.0f} steps/s (collection: {locs['collection_time']:.3f}s, learning {locs['learn_time']:.3f}s)\n"
            f"{env_count_line}"
            f"{'Value function loss:':>{pad}} {locs['mean_value_loss']:.4f}\n"
            f"{'Surrogate loss:':>{pad}} {locs['mean_surrogate_loss']:.4f}\n"
            f"{'Estimator loss:':>{pad}} {locs['mean_estimator_loss']:.4f}\n"
            f"{'History latent loss:':>{pad}} {locs['mean_hist_latent_loss']:.4f}\n"
            f"{'Depth latent loss:':>{pad}} {locs['mean_depth_loss']:.4f}\n"
            f"{'Depth AE loss:':>{pad}} {float(locs.get('mean_depth_ae_loss', 0.0)):.4f}\n"
            f"{'Mean action noise std:':>{pad}} {mean_std.item():.2f}\n"
        )
        if len(locs["teacher_rewbuffer"]) > 0:
            log_string += (
                f"{'Mean teacher reward:':>{pad}} {statistics.mean(locs['teacher_rewbuffer']):.2f}\n"
            )
            log_string += (
                f"{'Mean teacher ep length:':>{pad}} {statistics.mean(locs['teacher_lenbuffer']):.2f}\n"
            )
        if len(locs.get("student_rewbuffer", [])) > 0:
            log_string += (
                f"{'Mean student reward:':>{pad}} {statistics.mean(locs['student_rewbuffer']):.2f}\n"
            )
            log_string += (
                f"{'Mean student ep length:':>{pad}} {statistics.mean(locs['student_lenbuffer']):.2f}\n"
            )
        if teacher_ep_string:
            log_string += f"{'-' * width}\n"
            log_string += f"{'[Teacher envs]':^{width}}\n"
            log_string += teacher_ep_string
        if student_ep_string:
            log_string += f"{'-' * width}\n"
            log_string += f"{'[Student envs]':^{width}}\n"
            log_string += student_ep_string
        if terrain_string:
            log_string += f"{'-' * width}\n"
            log_string += terrain_string
        if curriculum_diag_string:
            log_string += f"{'-' * width}\n"
            log_string += curriculum_diag_string
        if depth_mask_group_string:
            log_string += f"{'-' * width}\n"
            log_string += depth_mask_group_string
        curr_it = locs["it"] - self.start_learning_iteration
        eta = self.tot_time / (curr_it + 1) * (locs["num_learning_iterations"] - curr_it)
        log_string += (
            f"{'-' * width}\n"
            f"{'Total timesteps:':>{pad}} {self.tot_timesteps}\n"
            f"{'Iteration time:':>{pad}} {iteration_time:.2f}s\n"
            f"{'Total time:':>{pad}} {self.tot_time:.2f}s\n"
            f"{'ETA:':>{pad}} {eta // 60:.0f} mins {eta % 60:.1f} s\n"
        )
        if torch.cuda.is_available() and str(self.device).startswith("cuda"):
            peak_mem = torch.cuda.max_memory_allocated(self.device) / (1024**2)
            log_string += f"{'CUDA peak memory:':>{pad}} {peak_mem:.1f} MiB\n"
        print(log_string)

    def save(self, path, infos=None):
        state_dict = {
            "model_state_dict": self.alg.actor_critic.state_dict(),
            "estimator_state_dict": self.alg.estimator.state_dict(),
            "optimizer_state_dict": self.alg.optimizer.state_dict(),
            "hist_encoder_optimizer_state_dict": self.alg.hist_encoder_optimizer.state_dict(),
            "iter": self.alg.counter,
            "learning_rate": self.alg.learning_rate,
            "estimator_optimizer_state_dict": self.alg.estimator_optimizer.state_dict(),
            "alg_counter": getattr(self.alg, "counter", self.current_learning_iteration),
            "scan_encoder_frozen": bool(getattr(self.alg, "scan_encoder_frozen", False)),
            "full_depth_actor_active": bool(getattr(self.alg, "full_depth_actor_active", False)),
            "infos": infos,
        }
        if self.if_depth and getattr(self.alg, "depth_encoder", None) is not None:
            state_dict["depth_encoder_state_dict"] = self.alg.depth_encoder.state_dict()
            if getattr(self.alg, "depth_encoder_optimizer", None) is not None:
                state_dict["depth_encoder_optimizer_state_dict"] = (
                    self.alg.depth_encoder_optimizer.state_dict()
                )
            if getattr(self.alg, "depth_actor", None) is not None:
                state_dict["depth_actor_state_dict"] = self.alg.depth_actor.state_dict()
            if getattr(self.alg, "depth_ae", None) is not None:
                state_dict["depth_ae_state_dict"] = self.alg.depth_ae.state_dict()
                if getattr(self.alg, "depth_ae_optimizer", None) is not None:
                    state_dict["depth_ae_optimizer_state_dict"] = self.alg.depth_ae_optimizer.state_dict()
        temporary = os.fspath(path) + ".tmp"
        torch.save(state_dict, temporary)
        os.replace(temporary, path)

    @staticmethod
    def _checkpoint_next_iter_from_path(path):
        match = re.search(r"model_(\d+)\.pt", os.path.basename(path))
        if match is None:
            return 0
        return int(match.group(1)) + 1

    def _restore_training_progress(self, loaded_dict, path):
        saved_iter = int(loaded_dict.get("iter", 0) or 0)
        path_iter = self._checkpoint_next_iter_from_path(path)
        self.current_learning_iteration = int(loaded_dict.get("alg_counter", saved_iter or path_iter))
        self.tot_timesteps = self.current_learning_iteration * self.num_steps_per_env * self.env.num_envs
        if hasattr(self.alg, "counter"):
            self.alg.counter = int(loaded_dict.get("alg_counter", self.current_learning_iteration))
        if hasattr(self.alg, "_maybe_freeze_scan_encoder"):
            if loaded_dict.get("scan_encoder_frozen", False):
                self.alg._freeze_scan_encoder()
            else:
                self.alg._maybe_freeze_scan_encoder()
        if loaded_dict.get("full_depth_actor_active", False):
            self.alg.full_depth_actor_active = False
        if hasattr(self.alg, "activate_full_depth_actor_from_resume"):
            self.alg.activate_full_depth_actor_from_resume()
        if (
            getattr(self.alg, "full_depth_actor_active", False)
            and hasattr(self.env, "activate_full_depth_actor_mode")
            and not getattr(self.env, "_full_depth_actor_active", False)
        ):
            self.env.activate_full_depth_actor_mode()
        print(
            f"[Resume] next_learning_iteration={self.current_learning_iteration} "
            f"alg_counter={getattr(self.alg, 'counter', 'NA')} "
            f"scan_encoder_frozen={getattr(self.alg, 'scan_encoder_frozen', False)} "
            f"full_depth_actor_active={getattr(self.alg, 'full_depth_actor_active', False)}"
        )

    def load(self, path, load_optimizer=True):
        print("*" * 80)
        print("Loading model from {}...".format(path))
        loaded_dict = torch.load(path, map_location=self.device, weights_only=True)
        self.alg.actor_critic.load_state_dict(loaded_dict["model_state_dict"])
        self.alg.estimator.load_state_dict(loaded_dict["estimator_state_dict"])
        self.alg.depth_encoder.load_state_dict(loaded_dict["depth_encoder_state_dict"])
        self.alg.depth_ae.load_state_dict(loaded_dict["depth_ae_state_dict"])
        if load_optimizer:
            self.alg.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
            self.alg.learning_rate = float(
                loaded_dict.get("learning_rate", self.alg.optimizer.param_groups[0]["lr"])
            )
            if "estimator_optimizer_state_dict" in loaded_dict:
                self.alg.estimator_optimizer.load_state_dict(loaded_dict["estimator_optimizer_state_dict"])
            if "hist_encoder_optimizer_state_dict" in loaded_dict:
                self.alg.hist_encoder_optimizer.load_state_dict(
                    loaded_dict["hist_encoder_optimizer_state_dict"]
                )
            if (
                getattr(self.alg, "depth_encoder_optimizer", None) is not None
                and "depth_encoder_optimizer_state_dict" in loaded_dict
            ):
                self.alg.depth_encoder_optimizer.load_state_dict(
                    loaded_dict["depth_encoder_optimizer_state_dict"]
                )
            if (
                getattr(self.alg, "depth_ae_optimizer", None) is not None
                and "depth_ae_optimizer_state_dict" in loaded_dict
            ):
                self.alg.depth_ae_optimizer.load_state_dict(loaded_dict["depth_ae_optimizer_state_dict"])
        self._restore_training_progress(loaded_dict, path)
        print("*" * 80)
        return loaded_dict.get("infos")

    def get_inference_policy(self, device=None):
        self.alg.actor_critic.eval()  # switch to evaluation mode (dropout for example)
        if device is not None:
            self.alg.actor_critic.to(device)
        return self.alg.actor_critic.act_inference

    def get_estimator_inference_policy(self, device=None):
        self.alg.estimator.eval()  # switch to evaluation mode (dropout for example)
        if device is not None:
            self.alg.estimator.to(device)
        return self.alg.estimator.inference

    def get_depth_encoder_inference_policy(self, device=None):
        if getattr(self.alg, "depth_encoder", None) is None:
            raise RuntimeError("Depth encoder is not available in this run.")
        self.alg.depth_encoder.eval()
        if device is not None:
            self.alg.depth_encoder.to(device)
        return self.alg.depth_encoder
