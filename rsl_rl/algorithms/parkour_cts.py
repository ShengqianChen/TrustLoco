# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import itertools

import torch
import torch.nn as nn
import torch.optim as optim

from rsl_rl.modules import ActorCriticRMA
from rsl_rl.storage import RolloutStorageCTS
from rsl_rl.utils.cts_env import compute_cts_env_split
from rsl_rl.utils.depth_patch_utils import (
    apply_patch_mask_to_encoder_in,
    fullmask_encoder_in,
)


class ParkourCTS:
    actor_critic: ActorCriticRMA

    def __init__(
        self,
        actor_critic,
        estimator,
        estimator_paras,
        depth_encoder,
        depth_encoder_paras,
        depth_actor,
        num_envs,
        depth_ae=None,
        depth_ae_paras=None,
        num_learning_epochs=1,
        num_mini_batches=1,
        clip_param=0.2,
        gamma=0.998,
        lam=0.95,
        value_loss_coef=1.0,
        entropy_coef=0.0,
        learning_rate=1e-3,
        max_grad_norm=1.0,
        use_clipped_value_loss=True,
        schedule="fixed",
        desired_kl=0.01,
        device="cpu",
        dagger_update_freq=20,
        priv_reg_coef_schedual=None,
        teacher_env_ratio=0.875,
        distill_loss_coef=1.0,
        depth_distill_loss_coef=1.0,
        student_depth_enabled=False,
        max_student_envs_with_depth=0,
        store_depth_in_rollout=False,
        depth_mask_d_fill=-1.0,
        depth_tbptt_len=8,
        depth_tbptt_minibatches=1,
        depth_tbptt_epochs=1,
        depth_train_online=False,
        depth_mask_num_patches=25,
        depth_mask_patch_grid=(5, 5),
        teacher_scan_latent_hold=False,
        sts_enabled=False,
        sts_student_start_iter=4000,
        sts_student_ramp_iters=4000,
        sts_student_final_ratio=1.0,
        scan_encoder_freeze_after_iter=None,
        scan_encoder_freeze_from_start=False,
        full_depth_actor_after_iter=None,
        **kwargs,
    ):
        self.device = device
        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate

        self.actor_critic = actor_critic.to(self.device)
        self.estimator = estimator.to(self.device)
        self.depth_encoder = depth_encoder.to(self.device) if depth_encoder is not None else None
        self.if_depth = self.depth_encoder is not None and student_depth_enabled
        self.depth_encoder_paras = depth_encoder_paras
        self.depth_actor = depth_actor
        self.depth_ae = depth_ae.to(self.device) if depth_ae is not None else None
        self.depth_ae_paras = depth_ae_paras or {}
        self.depth_ae_loss_coef = float(self.depth_ae_paras.get("loss_coef", 1.0))
        self.depth_ae_minibatch = max(0, int(self.depth_ae_paras.get("minibatch", 512)))

        history_params = set(map(id, self.actor_critic.actor.history_encoder.parameters()))
        policy_params = [p for p in self.actor_critic.parameters() if id(p) not in history_params]
        self.optimizer = optim.Adam(policy_params, lr=learning_rate)
        self.hist_encoder_optimizer = optim.Adam(
            self.actor_critic.actor.history_encoder.parameters(), lr=learning_rate
        )
        self.estimator_optimizer = optim.Adam(
            self.estimator.parameters(), lr=estimator_paras["learning_rate"]
        )
        self.depth_encoder_optimizer = (
            optim.Adam(self.depth_encoder.parameters(), lr=depth_encoder_paras["learning_rate"])
            if self.if_depth
            else None
        )
        self.depth_ae_optimizer = (
            optim.Adam(
                self.depth_ae.parameters(),
                lr=float(self.depth_ae_paras.get("learning_rate", 1e-4)),
            )
            if self.depth_ae is not None
            else None
        )
        self.storage = None
        self.transition = RolloutStorageCTS.Transition()

        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.dagger_update_freq = dagger_update_freq
        self.priv_reg_coef_schedual = priv_reg_coef_schedual or [0, 0, 0, 1]
        self.counter = 0

        self.priv_states_dim = estimator_paras["priv_states_dim"]
        self.num_prop = estimator_paras["num_prop"]
        self.num_scan = estimator_paras["num_scan"]
        self.num_hist = estimator_paras.get("num_hist", self.actor_critic.actor.num_hist)
        self.train_with_estimated_states = estimator_paras["train_with_estimated_states"]

        self.distill_loss_coef = distill_loss_coef
        self.depth_distill_loss_coef = depth_distill_loss_coef
        self.store_depth_in_rollout = store_depth_in_rollout
        if self.store_depth_in_rollout:
            raise ValueError("CTS intentionally does not support storing depth frames in rollout storage.")

        self._init_env_split(num_envs, teacher_env_ratio, max_student_envs_with_depth)
        self.num_envs = int(num_envs)

        self._last_depth_loss = 0.0
        self._last_depth_updates = 0
        self._last_depth_ae_loss = 0.0
        self._last_depth_ae_updates = 0
        self._depth_tbptt_stats = {
            "buffer_frames": 0,
            "tbptt_updates": 0,
            "ran": 0,
        }
        self._last_scan_encoder_grad_norm = 0.0
        self._last_scan_encoder_grad_max = 0.0
        self._last_scan_encoder_grad_active_steps = 0
        self._last_teacher_scan_new_frame_ratio = 0.0
        self._last_scan_encoder_train_sample_ratio = 0.0
        self.last_depth_scan_latent = None
        self.depth_latent_valid = None
        self.d_fill = float(depth_mask_d_fill)
        self._depth_curriculum_stats = {}
        self.depth_tbptt_len = max(1, int(depth_tbptt_len))
        self.depth_tbptt_minibatches = max(1, int(depth_tbptt_minibatches))
        self.depth_tbptt_epochs = max(1, int(depth_tbptt_epochs))
        self.depth_train_online = bool(depth_train_online)
        self.depth_mask_num_patches = int(depth_mask_num_patches)
        self.depth_mask_patch_grid = tuple(depth_mask_patch_grid)
        self._depth_tbptt_encoder_in = []
        self._depth_tbptt_obs = []
        self._depth_tbptt_resets = []
        self._depth_tbptt_mask_patch = []
        self._depth_tbptt_is_fullmask = []
        self._pending_depth_reset = None
        self.teacher_scan_latent_hold = bool(teacher_scan_latent_hold)
        self.last_teacher_scan_latent = None
        self.teacher_scan_latent_valid = None
        self.sts_enabled = bool(sts_enabled)
        self.sts_student_start_iter = int(sts_student_start_iter)
        self.sts_student_ramp_iters = int(sts_student_ramp_iters)
        self.sts_student_final_ratio = float(sts_student_final_ratio)
        freeze_after = scan_encoder_freeze_after_iter
        self.scan_encoder_freeze_after_iter = (
            int(freeze_after) if freeze_after is not None and int(freeze_after) > 0 else None
        )
        self.scan_encoder_freeze_from_start = bool(scan_encoder_freeze_from_start)
        self.scan_encoder_frozen = False
        after_full_depth = full_depth_actor_after_iter
        self.full_depth_actor_after_iter = (
            int(after_full_depth) if after_full_depth is not None and int(after_full_depth) > 0 else None
        )
        self.full_depth_actor_active = False
        self._env = None
        self.last_student_teacher_path_scan_latent = None
        self.student_teacher_path_scan_valid = None

    def set_env(self, env):
        self._env = env
        if (
            getattr(env, "_full_depth_actor_active", False)
            and getattr(env, "depth_env_idxs", None) is not None
        ):
            self._sync_full_depth_actor_indices(env.depth_env_idxs, expand_buffers=False)

    def _sync_full_depth_actor_indices(self, depth_idxs, expand_buffers=True):
        """Match alg depth block to env after full-depth layout is already active."""
        depth_idxs = depth_idxs.to(self.device).long()
        if depth_idxs.numel() != self.num_envs:
            return
        self.full_depth_actor_active = True
        self.depth_env_idxs = depth_idxs
        self.depth_num_envs = int(depth_idxs.numel())
        self.depth_student_count = int(depth_idxs.numel())
        if expand_buffers:
            self._expand_depth_hold_buffers()
            if self.depth_encoder is not None and hasattr(self.depth_encoder, "reset_hidden"):
                self.depth_encoder.hidden_states = None
        if (
            self.scan_encoder_freeze_from_start
            or self.scan_encoder_freeze_after_iter is None
            or self.counter >= self.scan_encoder_freeze_after_iter
        ):
            self._freeze_scan_encoder()

    def _effective_depth_count(self):
        if self.full_depth_actor_active:
            return self.num_envs
        return self.depth_student_count

    def _sts_effective_enabled(self):
        return self.sts_enabled and not self.full_depth_actor_active

    def _ppo_teacher_num_envs(self):
        if self.full_depth_actor_active:
            return 0
        return self.teacher_num_envs

    def _maybe_activate_full_depth_actor(self):
        if self.full_depth_actor_active:
            return
        if self.full_depth_actor_after_iter is None:
            return
        if self.counter < self.full_depth_actor_after_iter:
            return
        env = self._env
        if env is not None and hasattr(env, "activate_full_depth_actor_mode"):
            env.activate_full_depth_actor_mode()
            depth_idxs = getattr(env, "depth_env_idxs", None)
            if depth_idxs is not None:
                self._sync_full_depth_actor_indices(depth_idxs)
            else:
                all_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
                self._sync_full_depth_actor_indices(all_ids)
        else:
            all_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
            self._sync_full_depth_actor_indices(all_ids)
        print(
            f"[ParkourCTS] full_depth_actor ACTIVE at counter={self.counter} "
            f"(after_iter={self.full_depth_actor_after_iter}): "
            f"all {self.num_envs} envs warp+depth actor; scan_encoder TBPTT target only"
        )

    def activate_full_depth_actor_from_resume(self):
        """Resume past full_depth_actor_after_iter: switch env+alg without waiting for counter."""
        if self.full_depth_actor_after_iter is None:
            return
        if self.counter < self.full_depth_actor_after_iter:
            return
        self.full_depth_actor_active = False
        self._maybe_activate_full_depth_actor()

    def _expand_depth_hold_buffers(self):
        n = self._effective_depth_count()
        if n <= 0:
            return
        scan_dim = self.actor_critic.actor.scan_encoder_output_dim
        new_latent = torch.zeros(n, scan_dim, device=self.device)
        new_valid = torch.zeros(n, dtype=torch.bool, device=self.device)
        old_latent = self.last_depth_scan_latent
        if old_latent is not None and self.depth_env_idxs is not None and old_latent.numel() > 0:
            if self.full_depth_actor_active and n == self.num_envs:
                for li in range(min(old_latent.shape[0], self.depth_env_idxs.numel())):
                    gid = int(self.depth_env_idxs[li].item())
                    if gid < n:
                        new_latent[gid] = old_latent[li]
                        if self.depth_latent_valid is not None and li < self.depth_latent_valid.numel():
                            new_valid[gid] = self.depth_latent_valid[li]
            else:
                m = min(old_latent.shape[0], n)
                new_latent[:m] = old_latent[:m]
                if self.depth_latent_valid is not None:
                    new_valid[:m] = self.depth_latent_valid[:m]
        self.last_depth_scan_latent = new_latent
        self.depth_latent_valid = new_valid
        pending_n = self._pending_depth_reset.numel() if self._pending_depth_reset is not None else 0
        if pending_n != n:
            self._pending_depth_reset = torch.zeros(n, dtype=torch.bool, device=self.device)

    def _store_scan_latents_in_rollout(self):
        return self.if_depth or self.teacher_scan_latent_hold

    def _store_scan_frame_new_in_rollout(self):
        return self.teacher_scan_latent_hold

    def _store_actor_role_mask(self):
        return self._sts_effective_enabled() and self.student_num_envs > 0

    def sts_student_participation_ratio(self):
        """Fraction of student envs that use the student actor path (hist_encoding=True)."""
        if not self._sts_effective_enabled() or self.student_num_envs <= 0:
            return 1.0
        c = self.counter
        if c < self.sts_student_start_iter:
            return 0.0
        if self.sts_student_ramp_iters <= 0:
            return self.sts_student_final_ratio
        progress = min(
            1.0,
            float(c - self.sts_student_start_iter) / float(self.sts_student_ramp_iters),
        )
        return progress * self.sts_student_final_ratio

    def _sts_student_path_env_mask(self):
        """Boolean mask over student env block: True => student actor path."""
        n = self.student_num_envs
        if n <= 0:
            return torch.zeros(0, dtype=torch.bool, device=self.device)
        if not self._sts_effective_enabled():
            return torch.ones(n, dtype=torch.bool, device=self.device)
        ratio = self.sts_student_participation_ratio()
        k = int(round(n * ratio))
        mask = torch.zeros(n, dtype=torch.bool, device=self.device)
        if k > 0:
            mask[:k] = True
        return mask

    def sts_student_actor_env_counts(self):
        """Return (student_path_envs, teacher_path_envs, total_student_envs)."""
        n = self.student_num_envs
        if n <= 0:
            return 0, 0, 0
        student_path = int(self._sts_student_path_env_mask().sum().item())
        return student_path, n - student_path, n

    def phase_status(self):
        """Human-readable four-stage scan-to-depth curriculum status."""
        mask_switch = None
        dmc = getattr(self._env, "depth_mask_curriculum", None)
        if dmc is not None:
            mask_switch = getattr(dmc, "switch_iter", None)
        if self.full_depth_actor_active:
            if mask_switch is not None and self.counter >= int(mask_switch):
                return 4, "mask_curriculum"
            return 3, "full_depth_frozen_scan_target"
        if not self._sts_effective_enabled():
            return 0, "fixed_cts"
        ratio = self.sts_student_participation_ratio()
        if self._sts_effective_enabled() and ratio <= 0.0:
            return 1, "scan_actor_depth_distill"
        if self._sts_effective_enabled() and ratio < self.sts_student_final_ratio:
            return 2, "sts_ramp_depth_actor"
        return 2, "sts_depth_actor_full_ratio"

    def _is_scan_frame_new(self, info):
        if info is None:
            return False
        if info.get("scan_frame_new", False):
            return True
        return bool(info.get("depth_frame_new", False))

    def _init_teacher_scan_hold_buffers(self):
        n = self.teacher_num_envs
        if n <= 0:
            return
        scan_dim = self.actor_critic.actor.scan_encoder_output_dim
        self.last_teacher_scan_latent = torch.zeros(n, scan_dim, device=self.device)
        self.teacher_scan_latent_valid = torch.zeros(n, dtype=torch.bool, device=self.device)

    def _ensure_teacher_scan_hold_buffers(self):
        if self.teacher_scan_latent_hold and self.last_teacher_scan_latent is None:
            self._init_teacher_scan_hold_buffers()

    def _reset_teacher_scan_hold_on_dones(self, teacher_dones):
        if not self.teacher_scan_latent_hold or teacher_dones is None:
            return
        self._ensure_teacher_scan_hold_buffers()
        n = self.teacher_num_envs
        if teacher_dones.numel() > n:
            teacher_dones = teacher_dones[:n]
        if not teacher_dones.any():
            return
        done_ids = teacher_dones.nonzero(as_tuple=False).flatten()
        self.teacher_scan_latent_valid[done_ids] = False
        self.last_teacher_scan_latent[done_ids] = 0.0

    def _teacher_scan_latent_step(self, obs_teacher, info):
        """10Hz: scan_encoder; 50Hz hold: reuse last teacher scan latent."""
        if not self.teacher_scan_latent_hold or self.teacher_num_envs <= 0:
            return None

        self._ensure_teacher_scan_hold_buffers()
        n = self.teacher_num_envs

        if not self._is_scan_frame_new(info):
            return self.last_teacher_scan_latent[:n].clone()

        with torch.no_grad():
            scan_latent = self.actor_critic.actor.infer_scandots_latent(obs_teacher[:n])
        self.last_teacher_scan_latent[:n] = scan_latent.detach()
        self.teacher_scan_latent_valid[:n] = True
        return self.last_teacher_scan_latent[:n].clone()

    def _init_student_teacher_path_hold_buffers(self):
        n = self.student_num_envs
        if n <= 0:
            return
        scan_dim = self.actor_critic.actor.scan_encoder_output_dim
        self.last_student_teacher_path_scan_latent = torch.zeros(n, scan_dim, device=self.device)
        self.student_teacher_path_scan_valid = torch.zeros(n, dtype=torch.bool, device=self.device)

    def _ensure_student_teacher_path_hold_buffers(self):
        if self.last_student_teacher_path_scan_latent is None and self.student_num_envs > 0:
            self._init_student_teacher_path_hold_buffers()

    def _reset_student_teacher_path_hold_on_dones(self, student_dones):
        if student_dones is None or self.student_num_envs <= 0:
            return
        self._ensure_student_teacher_path_hold_buffers()
        n = self.student_num_envs
        if student_dones.numel() > n:
            student_dones = student_dones[:n]
        if not student_dones.any():
            return
        done_ids = student_dones.nonzero(as_tuple=False).flatten()
        self.student_teacher_path_scan_valid[done_ids] = False
        self.last_student_teacher_path_scan_latent[done_ids] = 0.0

    def _teacher_path_scan_latent_for_student_envs(self, obs_student, info, teacher_path_mask):
        """10Hz teacher scan latent for STS student envs on teacher actor path."""
        if not teacher_path_mask.any():
            return None
        self._ensure_student_teacher_path_hold_buffers()
        n = obs_student.shape[0]
        scan_dim = self.actor_critic.actor.scan_encoder_output_dim

        if not self.teacher_scan_latent_hold:
            out = torch.zeros(n, scan_dim, device=self.device)
            out[teacher_path_mask] = self.actor_critic.actor.infer_scandots_latent(
                obs_student[teacher_path_mask]
            )
            return out

        if not self._is_scan_frame_new(info):
            return self.last_student_teacher_path_scan_latent.clone()

        with torch.no_grad():
            scan_latent = self.actor_critic.actor.infer_scandots_latent(obs_student[teacher_path_mask])
        self.last_student_teacher_path_scan_latent[teacher_path_mask] = scan_latent.detach()
        self.student_teacher_path_scan_valid[teacher_path_mask] = True
        return self.last_student_teacher_path_scan_latent.clone()

    def _teacher_scan_latent_for_ppo_update(self, obs_teacher, stored_latents, scan_frame_new):
        """PPO re-eval: 10Hz grad through scan_encoder on new frames; hold frames use stored latent."""
        if stored_latents is None:
            return None
        if not self.teacher_scan_latent_hold or scan_frame_new is None:
            return stored_latents

        out = stored_latents.clone()
        new_mask = scan_frame_new
        if new_mask.any():
            if self.scan_encoder_frozen:
                with torch.no_grad():
                    fresh = self.actor_critic.actor.infer_scandots_latent(obs_teacher[new_mask])
            else:
                fresh = self.actor_critic.actor.infer_scandots_latent(obs_teacher[new_mask])
            out[new_mask] = fresh
        return out

    def _freeze_scan_encoder(self):
        params = self._scan_encoder_parameters()
        if not params:
            return
        for param in params:
            param.requires_grad = False
        self.scan_encoder_frozen = True
        print(
            f"[ParkourCTS] scan_encoder frozen at counter={self.counter} "
            f"(freeze_after_iter={self.scan_encoder_freeze_after_iter})"
        )

    def _maybe_freeze_scan_encoder(self):
        if self.scan_encoder_frozen:
            return
        if self.scan_encoder_freeze_from_start:
            self._freeze_scan_encoder()
            return
        if self.scan_encoder_freeze_after_iter is None or self.counter < self.scan_encoder_freeze_after_iter:
            return
        self._freeze_scan_encoder()

    @staticmethod
    def _param_grad_norm(params):
        grads = [param.grad.detach() for param in params if param.grad is not None]
        if not grads:
            return (0.0, 0.0, False)
        # Each original reduction remains FP32; combine diagnostic scalars in
        # FP64, matching Python-float accumulation without device-to-host waits.
        norm_sq = torch.stack([g.pow(2).sum().double() for g in grads]).sum()
        max_abs = torch.stack([g.abs().max().double() for g in grads]).max()
        return (norm_sq.sqrt(), max_abs, True)

    def _scan_encoder_parameters(self):
        actor = self.actor_critic.actor
        if not getattr(actor, "if_scan_encode", False):
            return []
        return list(actor.scan_encoder.parameters())

    def scan_encoder_grad_stats(self):
        """Mean grad stats from the latest PPO update (for logging)."""
        return {
            "grad_norm": self._last_scan_encoder_grad_norm,
            "grad_max": self._last_scan_encoder_grad_max,
            "grad_active_steps": self._last_scan_encoder_grad_active_steps,
            "teacher_scan_new_frame_ratio": self._last_teacher_scan_new_frame_ratio,
            "scan_encoder_train_sample_ratio": self._last_scan_encoder_train_sample_ratio,
            "frozen": float(self.scan_encoder_frozen),
        }

    def _scan_encoder_train_sample_mask(
        self, batch_size, teacher_samples, scan_frame_new_batch, actor_role_mask_batch
    ):
        """Samples where PPO backprops through scan_encoder (teacher path + scan_frame_new)."""
        if scan_frame_new_batch is None or batch_size <= 0:
            return None
        mask = torch.zeros(batch_size, dtype=torch.bool, device=self.device)
        if teacher_samples > 0:
            mask[:teacher_samples] = scan_frame_new_batch[:teacher_samples]
        if batch_size > teacher_samples and actor_role_mask_batch is not None:
            student_slice = slice(teacher_samples, batch_size)
            teacher_path_st = ~actor_role_mask_batch[student_slice]
            mask[student_slice] = scan_frame_new_batch[student_slice] & teacher_path_st
        return mask

    def _depth_encoder_uses_trust(self):
        enc = self.depth_encoder
        return getattr(enc, "fusion_type", "fuse_mlp") in ("trust_mha", "Attention") or hasattr(
            enc, "patch_encoder"
        )

    def _init_depth_hold_buffers(self):
        n = self._effective_depth_count()
        if n <= 0:
            return
        scan_dim = self.actor_critic.actor.scan_encoder_output_dim
        self.last_depth_scan_latent = torch.zeros(n, scan_dim, device=self.device)
        self.depth_latent_valid = torch.zeros(n, dtype=torch.bool, device=self.device)

    def _ensure_depth_hold_buffers(self):
        if self.if_depth and self.last_depth_scan_latent is None:
            self._init_depth_hold_buffers()

    def _resolve_depth_batch(self, obs_depth, depth):
        n = self._effective_depth_count()
        depth = depth.to(self.device)
        if depth.shape[0] == n:
            return depth, obs_depth[:n]
        if depth.shape[0] == self.student_num_envs:
            return depth[:n], obs_depth[:n]
        return depth[:n], obs_depth[:n]

    def _resolve_depth_stack_batch(self, depth_stack):
        if depth_stack is None:
            return None
        n = self._effective_depth_count()
        depth_stack = depth_stack.to(self.device)
        if depth_stack.shape[0] == n:
            return depth_stack
        return depth_stack[:n]

    def _update_depth_ae(self, depth_stack):
        if (
            self.depth_ae is None
            or self.depth_ae_optimizer is None
            or not self.depth_ae.training
            or depth_stack is None
        ):
            return

        depth_stack = self._resolve_depth_stack_batch(depth_stack)
        if depth_stack is None or depth_stack.numel() == 0:
            return
        if depth_stack.dim() != 4:
            raise ValueError(f"depth_stack should be [B,1,H,W], got {tuple(depth_stack.shape)}")
        depth_stack = depth_stack.detach()
        batch_size = depth_stack.shape[0]
        mb = batch_size if self.depth_ae_minibatch <= 0 else min(self.depth_ae_minibatch, batch_size)

        self.depth_ae_optimizer.zero_grad()
        total_loss = 0.0
        for start in range(0, batch_size, mb):
            end = min(start + mb, batch_size)
            chunk = depth_stack[start:end]
            recon = self.depth_ae(chunk)
            chunk_loss = (recon - chunk).pow(2).mean()
            weight = (end - start) / batch_size
            (self.depth_ae_loss_coef * weight * chunk_loss).backward()
            total_loss += chunk_loss.detach().double() * weight

        nn.utils.clip_grad_norm_(self.depth_ae.parameters(), self.max_grad_norm)
        self.depth_ae_optimizer.step()
        self._last_depth_ae_loss += total_loss
        self._last_depth_ae_updates += 1

    def _reset_depth_hold_on_dones(self, depth_dones):
        if not self.if_depth or depth_dones is None:
            return
        self._ensure_depth_hold_buffers()
        n = self._effective_depth_count()
        if depth_dones.numel() > n:
            depth_dones = depth_dones[:n]
        if not depth_dones.any():
            return
        done_ids = depth_dones.nonzero(as_tuple=False).flatten()
        self.depth_latent_valid[done_ids] = False
        self.last_depth_scan_latent[done_ids] = 0.0
        if self.depth_encoder is not None and hasattr(self.depth_encoder, "reset_hidden"):
            self.depth_encoder.reset_hidden(depth_dones)

    def _accumulate_depth_reset_mask(self, depth_dones):
        depth_n = self._effective_depth_count()
        if depth_dones is None or depth_n <= 0:
            return
        depth_dones = depth_dones[:depth_n].to(self.device).bool().detach()
        if self._pending_depth_reset is None or self._pending_depth_reset.numel() != depth_n:
            self._pending_depth_reset = torch.zeros(depth_n, dtype=torch.bool, device=self.device)
        self._pending_depth_reset |= depth_dones

    def _consume_depth_reset_mask(self, n):
        depth_n = self._effective_depth_count()
        if self._pending_depth_reset is None or self._pending_depth_reset.numel() != depth_n:
            return torch.zeros(n, dtype=torch.bool, device=self.device)
        reset = self._pending_depth_reset[:n].clone()
        self._pending_depth_reset.zero_()
        return reset

    def _push_depth_tbptt_sample(
        self,
        encoder_in,
        obs_for_depth,
        reset_mask,
        mask_patch=None,
        is_fullmask=None,
    ):
        if not self.if_depth or self.depth_tbptt_len <= 1:
            return
        self._depth_tbptt_encoder_in.append(encoder_in.detach())
        self._depth_tbptt_obs.append(obs_for_depth.detach())
        self._depth_tbptt_resets.append(reset_mask.detach())
        if self._depth_encoder_uses_trust():
            if mask_patch is None:
                mask_patch = torch.ones(
                    encoder_in.shape[0],
                    self.depth_mask_num_patches,
                    dtype=torch.bool,
                    device=encoder_in.device,
                )
            if is_fullmask is None:
                is_fullmask = torch.zeros(encoder_in.shape[0], dtype=torch.bool, device=encoder_in.device)
            self._depth_tbptt_mask_patch.append(mask_patch.detach())
            self._depth_tbptt_is_fullmask.append(is_fullmask.detach())

    def notify_env_dones(self, dones):
        """Reset held depth latents / GRU hidden after env.step."""
        if self.if_depth and self._effective_depth_count() > 0:
            if self.full_depth_actor_active:
                depth_dones = dones
            else:
                depth_dones = dones[self.depth_env_idxs]
            self._reset_depth_hold_on_dones(depth_dones)
            self._accumulate_depth_reset_mask(depth_dones)
        if self.teacher_scan_latent_hold and self.teacher_num_envs > 0 and not self.full_depth_actor_active:
            self._reset_teacher_scan_hold_on_dones(dones[self.teacher_env_idxs])
        if self._sts_effective_enabled() and self.student_num_envs > 0:
            self._reset_student_teacher_path_hold_on_dones(dones[self.student_env_idxs])

    def _build_encoder_in(self, depth, mask_patch, is_fullmask):
        """depth: [B,H,W] or None; mask_patch: [B,num_patches]; is_fullmask: [B] bool."""
        n = mask_patch.shape[0]
        h, w = depth.shape[-2], depth.shape[-1]
        patch_grid = self.depth_mask_patch_grid
        rows, cols = patch_grid
        # Fixed-shape masking avoids one GPU -> CPU wait per patch. Retain the
        # existing path for nonuniform grids and non-FP32 callers.
        if depth.dtype == torch.float32 and h % rows == 0 and w % cols == 0:
            visible = (mask_patch & ~is_fullmask[:, None]).reshape(n, rows, cols)
            visible = visible.repeat_interleave(h // rows, dim=1).repeat_interleave(w // cols, dim=2)
            ch0 = torch.where(visible, depth, self.d_fill)
            return torch.stack((ch0, visible.to(depth.dtype)), dim=1)
        if is_fullmask.all():
            return fullmask_encoder_in(n, h, w, self.d_fill, device=self.device)
        if not is_fullmask.any():
            return apply_patch_mask_to_encoder_in(
                depth,
                mask_patch,
                self.d_fill,
                patch_grid=patch_grid,
            )
        out = fullmask_encoder_in(n, h, w, self.d_fill, device=self.device, dtype=depth.dtype)
        vis = ~is_fullmask
        if vis.any():
            out[vis] = apply_patch_mask_to_encoder_in(
                depth[vis],
                mask_patch[vis],
                self.d_fill,
                patch_grid=patch_grid,
            )
        return out

    def _update_depth_latent_from_frame(self, obs_for_depth, encoder_in, mask_patch=None, is_fullmask=None):
        n = obs_for_depth.shape[0]
        scan_dim = self.actor_critic.actor.scan_encoder_output_dim

        with torch.no_grad():
            if self._depth_encoder_uses_trust():
                depth_latent = self.depth_encoder(
                    encoder_in,
                    obs_for_depth,
                    mask_patch=mask_patch,
                    is_fullmask=is_fullmask,
                )
            else:
                depth_latent = self.depth_encoder(encoder_in, obs_for_depth)
        if depth_latent.shape[-1] != scan_dim:
            raise ValueError(
                f"depth_encoder output dim {depth_latent.shape[-1]} != scan latent dim {scan_dim}"
            )

        if self.depth_encoder.training and not self.depth_train_online:
            reset_mask = self._consume_depth_reset_mask(n)
            self._push_depth_tbptt_sample(
                encoder_in,
                obs_for_depth,
                reset_mask,
                mask_patch=mask_patch,
                is_fullmask=is_fullmask,
            )

        self.last_depth_scan_latent[:n] = depth_latent.detach()
        self.depth_latent_valid[:n] = True

    def _depth_scan_latent_step(self, obs_depth, info):
        """10Hz: depth_encoder + distill; 50Hz hold: reuse last latent, no teacher scan fallback."""
        depth_n = self._effective_depth_count()
        if not self.if_depth or depth_n <= 0:
            return None

        self._ensure_depth_hold_buffers()
        n = depth_n

        if not info.get("depth_frame_new", False):
            return self.last_depth_scan_latent[:n].clone()

        obs_for_depth = obs_depth[:n]
        mask_patch = info.get("depth_mask_patch")
        is_fullmask = info.get("depth_is_fullmask")
        if mask_patch is None:
            mask_patch = torch.ones(n, self.depth_mask_num_patches, dtype=torch.bool, device=self.device)
        else:
            mask_patch = mask_patch.to(self.device)
        if is_fullmask is None:
            is_fullmask = torch.zeros(n, dtype=torch.bool, device=self.device)
        else:
            is_fullmask = is_fullmask.to(self.device)

        depth = info.get("depth")
        if depth is not None:
            depth, obs_for_depth = self._resolve_depth_batch(obs_for_depth, depth)
        else:
            w, h = self.depth_encoder_paras.get("depth_shape", (85, 55))
            depth = torch.zeros(n, h, w, device=self.device)

        self._update_depth_ae(info.get("depth_stack"))

        encoder_in = self._build_encoder_in(depth, mask_patch, is_fullmask)
        # TCF receives depth as [B, H, W] and the trust masks separately.
        encoder_in = encoder_in[:, 0]
        self._update_depth_latent_from_frame(
            obs_for_depth,
            encoder_in,
            mask_patch=mask_patch,
            is_fullmask=is_fullmask,
        )

        self._depth_curriculum_stats = {
            "n_fullmask": int(is_fullmask.sum().item()),
            "mean_visible_patches": float(mask_patch.float().mean().item()),
        }

        return self.last_depth_scan_latent[:n].clone()

    def depth_scan_latent_for_inference(self, obs_depth, info):
        """Use the training-time depth refresh and hold schedule during collection."""
        return self._depth_scan_latent_step(obs_depth, info)

    def _init_env_split(self, num_envs, teacher_env_ratio, max_student_envs_with_depth):
        self.max_student_envs_with_depth = max_student_envs_with_depth or 0
        (
            self.teacher_num_envs,
            self.student_num_envs,
            self.teacher_env_idxs,
            self.student_env_idxs,
        ) = compute_cts_env_split(num_envs, teacher_env_ratio, self.device)
        cap = self.max_student_envs_with_depth or self.student_num_envs
        self.depth_student_count = min(self.student_num_envs, cap)
        self.depth_num_envs = self.depth_student_count
        self.depth_env_idxs = self.student_env_idxs[: self.depth_student_count]

    def init_storage(
        self, num_envs, num_transitions_per_env, actor_obs_shape, critic_obs_shape, action_shape
    ):
        if self.if_depth:
            self._init_depth_hold_buffers()
        if self.teacher_scan_latent_hold:
            self._init_teacher_scan_hold_buffers()
        if self.sts_enabled and self.student_num_envs > 0:
            self._init_student_teacher_path_hold_buffers()
        scan_latent_shape = None
        if self._store_scan_latents_in_rollout():
            scan_latent_shape = [self.actor_critic.actor.scan_encoder_output_dim]
        self.storage = RolloutStorageCTS(
            num_envs,
            self.teacher_num_envs,
            num_transitions_per_env,
            actor_obs_shape,
            critic_obs_shape,
            action_shape,
            scan_latent_shape=scan_latent_shape,
            store_scan_frame_new=self._store_scan_frame_new_in_rollout(),
            store_actor_role_mask=self._store_actor_role_mask(),
            device=self.device,
        )

    def test_mode(self):
        self.actor_critic.eval()
        self.estimator.eval()
        if self.depth_encoder is not None:
            self.depth_encoder.eval()
        if self.depth_ae is not None:
            self.depth_ae.eval()

    def train_mode(self):
        self.actor_critic.train()
        self.estimator.train()
        if self.depth_encoder is not None:
            self.depth_encoder.train()
        if self.depth_ae is not None:
            self.depth_ae.train()

    def _obs_with_estimated_states(self, obs):
        if not self.train_with_estimated_states:
            return obs
        obs_est = obs.clone()
        with torch.no_grad():
            priv_states_estimated = self.estimator(obs_est[:, : self.num_prop])
        start = self.num_prop + self.num_scan
        obs_est[:, start : start + self.priv_states_dim] = priv_states_estimated
        return obs_est

    def _actor_results(self, obs, critic_obs, hist_encoding, scan_latent=None):
        if obs.shape[0] == 0:
            num_actions = self.actor_critic.actor.num_actions
            return (
                torch.zeros(0, num_actions, device=self.device),
                torch.zeros(0, 1, device=self.device),
                torch.zeros(0, device=self.device),
                torch.zeros(0, num_actions, device=self.device),
                torch.zeros(0, num_actions, device=self.device),
            )
        actions = self.actor_critic.act(
            obs, hist_encoding=hist_encoding, scandots_latent=scan_latent
        ).detach()
        return (
            actions,
            self.actor_critic.evaluate(critic_obs).detach(),
            self.actor_critic.get_actions_log_prob(actions).detach(),
            self.actor_critic.action_mean.detach(),
            self.actor_critic.action_std.detach(),
        )

    def _empty_eval_results(self, num_actions):
        return (
            torch.zeros(0, device=self.device),
            torch.zeros(0, 1, device=self.device),
            torch.zeros(0, num_actions, device=self.device),
            torch.zeros(0, num_actions, device=self.device),
            torch.zeros(0, device=self.device),
        )

    def _history_obs_slice(self, obs):
        return obs[:, -self.num_hist * self.num_prop :]

    def _student_scan_latent_step_legacy(self, obs_student, info):
        """Depth prefix of student block + scan latent for any non-depth student tail."""
        scan_dim = self.actor_critic.actor.scan_encoder_output_dim
        out = torch.zeros(self.student_num_envs, scan_dim, device=self.device)
        if self.if_depth and self.depth_student_count > 0:
            depth_part = self._depth_scan_latent_step(obs_student[: self.depth_student_count], info)
            if depth_part is not None:
                out[: self.depth_student_count] = depth_part
        if self.depth_student_count < self.student_num_envs:
            with torch.no_grad():
                out[self.depth_student_count :] = self.actor_critic.actor.infer_scandots_latent(
                    obs_student[self.depth_student_count :]
                )
        return out

    def _student_scan_latent_step(self, obs, info):
        if not self.if_depth or self.depth_student_count <= 0:
            return None
        return self._student_scan_latent_step_legacy(obs[self.student_env_idxs], info)

    def _trim_depth_tbptt_buffer(self, start_idx):
        self._depth_tbptt_encoder_in = self._depth_tbptt_encoder_in[start_idx:]
        self._depth_tbptt_obs = self._depth_tbptt_obs[start_idx:]
        self._depth_tbptt_resets = self._depth_tbptt_resets[start_idx:]
        if self._depth_encoder_uses_trust():
            self._depth_tbptt_mask_patch = self._depth_tbptt_mask_patch[start_idx:]
            self._depth_tbptt_is_fullmask = self._depth_tbptt_is_fullmask[start_idx:]

    def _stack_tbptt_minibatch(self, frame_list, start, end, mb_start, mb_end):
        """Stack [T,B,...] for env slice only — avoid materializing full [T, num_envs, ...]."""
        return torch.stack(
            [frame_list[t][mb_start:mb_end] for t in range(start, end)],
            dim=0,
        )

    def _update_depth_encoder_tbptt(self):
        self._depth_tbptt_stats = {
            "buffer_frames": len(self._depth_tbptt_encoder_in),
            "tbptt_updates": 0,
            "ran": 0,
        }
        if (
            not self.if_depth
            or self.depth_encoder_optimizer is None
            or self.depth_tbptt_len <= 1
            or len(self._depth_tbptt_encoder_in) < self.depth_tbptt_len
        ):
            return 0.0

        self._depth_tbptt_stats["ran"] = 1

        n_frames = len(self._depth_tbptt_encoder_in)
        n_train_frames = (n_frames // self.depth_tbptt_len) * self.depth_tbptt_len
        if n_train_frames <= 0:
            return 0.0

        total_loss = 0.0
        num_updates = 0
        scan_dim = self.actor_critic.actor.scan_encoder_output_dim
        batch_size = int(self._depth_tbptt_encoder_in[0].shape[0])
        mb = max(1, min(self.depth_tbptt_minibatches, batch_size))
        mb_size = (batch_size + mb - 1) // mb
        use_trust = self._depth_encoder_uses_trust()

        for _epoch in range(self.depth_tbptt_epochs):
            for mb_start in range(0, batch_size, mb_size):
                mb_end = min(mb_start + mb_size, batch_size)
                hidden = None
                self.depth_encoder_optimizer.zero_grad(set_to_none=True)
                for start in range(0, n_train_frames, self.depth_tbptt_len):
                    end = start + self.depth_tbptt_len
                    encoder_chunk = self._stack_tbptt_minibatch(
                        self._depth_tbptt_encoder_in,
                        start,
                        end,
                        mb_start,
                        mb_end,
                    )
                    obs_chunk = self._stack_tbptt_minibatch(
                        self._depth_tbptt_obs,
                        start,
                        end,
                        mb_start,
                        mb_end,
                    )
                    reset_chunk = self._stack_tbptt_minibatch(
                        self._depth_tbptt_resets,
                        start,
                        end,
                        mb_start,
                        mb_end,
                    )
                    with torch.no_grad():
                        target_chunk = self.actor_critic.actor.infer_scandots_latent(
                            obs_chunk.reshape(-1, obs_chunk.shape[-1])
                        ).view(obs_chunk.shape[0], obs_chunk.shape[1], scan_dim)
                    enc_kwargs = {
                        "encoder_in": encoder_chunk,
                        "obs": obs_chunk,
                        "hidden_states": hidden,
                        "masks": reset_chunk,
                        "return_hidden": True,
                    }
                    if use_trust and len(self._depth_tbptt_mask_patch) >= end:
                        mask_chunk = self._stack_tbptt_minibatch(
                            self._depth_tbptt_mask_patch,
                            start,
                            end,
                            mb_start,
                            mb_end,
                        )
                        fullmask_chunk = self._stack_tbptt_minibatch(
                            self._depth_tbptt_is_fullmask,
                            start,
                            end,
                            mb_start,
                            mb_end,
                        )
                        enc_kwargs["mask_patch"] = mask_chunk
                        enc_kwargs["is_fullmask"] = fullmask_chunk
                    pred_seq, hidden = self.depth_encoder(**enc_kwargs)
                    if pred_seq.shape[-1] != scan_dim:
                        raise ValueError(
                            f"depth_encoder output dim {pred_seq.shape[-1]} != scan latent dim {scan_dim}"
                        )
                    depth_loss = (target_chunk - pred_seq).pow(2).mean()
                    (self.depth_distill_loss_coef * depth_loss).backward()
                    hidden = hidden.detach() if hidden is not None else None
                    total_loss += depth_loss.detach().double()
                    num_updates += 1
                    del encoder_chunk, obs_chunk, reset_chunk, target_chunk, pred_seq, depth_loss
                nn.utils.clip_grad_norm_(self.depth_encoder.parameters(), self.max_grad_norm)
                self.depth_encoder_optimizer.step()

        self._trim_depth_tbptt_buffer(n_train_frames)
        self._depth_tbptt_stats["tbptt_updates"] = num_updates
        return total_loss / max(num_updates, 1)

    def act(self, obs, critic_obs, info, hist_encoding=False):
        self._maybe_activate_full_depth_actor()
        if self.full_depth_actor_active:
            obs_policy = self._obs_with_estimated_states(obs)
            scan_latent = self._depth_scan_latent_step(obs_policy, info)
            results = self._actor_results(
                obs_policy,
                critic_obs,
                hist_encoding=True,
                scan_latent=scan_latent,
            )
            self.transition.observations = obs
            self.transition.critic_observations = critic_obs
            self.transition.actions = results[0]
            self.transition.values = results[1]
            self.transition.actions_log_prob = results[2]
            self.transition.action_mean = results[3]
            self.transition.action_sigma = results[4]
            if self._store_scan_latents_in_rollout() and scan_latent is not None:
                self.transition.scan_latents = scan_latent
            if self._store_scan_frame_new_in_rollout():
                is_new = self._is_scan_frame_new(info)
                self.transition.scan_frame_new = torch.full(
                    (obs.shape[0],),
                    is_new,
                    dtype=torch.bool,
                    device=self.device,
                )
            self.transition.actor_role_mask = None
            return results[0]

        ti = self.teacher_env_idxs
        obs_policy = self._obs_with_estimated_states(obs)
        si = self.student_env_idxs
        teacher_scan_latent = self._teacher_scan_latent_step(obs_policy[ti], info)
        teacher_results = self._actor_results(
            obs_policy[ti],
            critic_obs[ti],
            hist_encoding=False,
            scan_latent=teacher_scan_latent,
        )
        student_scan_latent = self._student_scan_latent_step(obs_policy, info)
        student_path_mask = None
        if self.student_num_envs > 0:
            if self._sts_effective_enabled():
                student_path_mask = self._sts_student_path_env_mask()
                obs_student = obs_policy[si]
                critic_student = critic_obs[si]
                teacher_path_mask = ~student_path_mask
                teacher_path_scan = self._teacher_path_scan_latent_for_student_envs(
                    obs_student, info, teacher_path_mask
                )
                scan_dim = self.actor_critic.actor.scan_encoder_output_dim
                merged_scan = torch.zeros(self.student_num_envs, scan_dim, device=self.device)
                if student_scan_latent is not None and student_path_mask.any():
                    merged_scan[student_path_mask] = student_scan_latent[student_path_mask]
                if teacher_path_scan is not None and teacher_path_mask.any():
                    merged_scan[teacher_path_mask] = teacher_path_scan[teacher_path_mask]

                num_actions = teacher_results[0].shape[-1]
                actions = torch.zeros(self.student_num_envs, num_actions, device=self.device)
                values = torch.zeros(self.student_num_envs, 1, device=self.device)
                actions_log_prob = torch.zeros(self.student_num_envs, device=self.device)
                action_mean = torch.zeros(self.student_num_envs, num_actions, device=self.device)
                action_sigma = torch.zeros(self.student_num_envs, num_actions, device=self.device)

                if teacher_path_mask.any():
                    tp_results = self._actor_results(
                        obs_student[teacher_path_mask],
                        critic_student[teacher_path_mask],
                        hist_encoding=False,
                        scan_latent=merged_scan[teacher_path_mask],
                    )
                    actions[teacher_path_mask] = tp_results[0]
                    values[teacher_path_mask] = tp_results[1]
                    actions_log_prob[teacher_path_mask] = tp_results[2]
                    action_mean[teacher_path_mask] = tp_results[3]
                    action_sigma[teacher_path_mask] = tp_results[4]

                if student_path_mask.any():
                    sp_results = self._actor_results(
                        obs_student[student_path_mask],
                        critic_student[student_path_mask],
                        hist_encoding=True,
                        scan_latent=merged_scan[student_path_mask],
                    )
                    actions[student_path_mask] = sp_results[0]
                    values[student_path_mask] = sp_results[1]
                    actions_log_prob[student_path_mask] = sp_results[2]
                    action_mean[student_path_mask] = sp_results[3]
                    action_sigma[student_path_mask] = sp_results[4]

                student_results = (actions, values, actions_log_prob, action_mean, action_sigma)
            else:
                student_results = self._actor_results(
                    obs_policy[si],
                    critic_obs[si],
                    hist_encoding=True,
                    scan_latent=student_scan_latent,
                )
            results = [torch.cat([t, s], dim=0) for t, s in zip(teacher_results, student_results)]
            self.transition.observations = torch.cat([obs[ti], obs[si]], dim=0)
            self.transition.critic_observations = torch.cat([critic_obs[ti], critic_obs[si]], dim=0)
        else:
            results = teacher_results
            self.transition.observations = obs[ti]
            self.transition.critic_observations = critic_obs[ti]
        idx_order = (ti, si)

        self.transition.actions = results[0]
        self.transition.values = results[1]
        self.transition.actions_log_prob = results[2]
        self.transition.action_mean = results[3]
        self.transition.action_sigma = results[4]

        if self._store_scan_latents_in_rollout():
            scan_latents = torch.zeros(
                obs.shape[0],
                self.actor_critic.actor.scan_encoder_output_dim,
                device=self.device,
            )
            if teacher_scan_latent is not None:
                scan_latents[ti] = teacher_scan_latent
            if student_scan_latent is not None and self.student_num_envs > 0:
                if self._sts_effective_enabled() and student_path_mask is not None:
                    scan_dim = self.actor_critic.actor.scan_encoder_output_dim
                    student_latents = torch.zeros(self.student_num_envs, scan_dim, device=self.device)
                    teacher_path_mask = ~student_path_mask
                    if teacher_path_mask.any():
                        tp_scan = self._teacher_path_scan_latent_for_student_envs(
                            obs_policy[si], info, teacher_path_mask
                        )
                        if tp_scan is not None:
                            student_latents[teacher_path_mask] = tp_scan[teacher_path_mask]
                    if student_path_mask.any():
                        student_latents[student_path_mask] = student_scan_latent[student_path_mask]
                    scan_latents[si] = student_latents
                else:
                    scan_latents[si] = student_scan_latent
            parts = [scan_latents[idx] for idx in idx_order]
            self.transition.scan_latents = torch.cat(parts, dim=0)

        if self._store_scan_frame_new_in_rollout():
            is_new = self._is_scan_frame_new(info)
            scan_flags = torch.zeros(obs.shape[0], dtype=torch.bool, device=self.device)
            if self.teacher_num_envs > 0:
                scan_flags[ti] = is_new
            if self.sts_enabled and self.student_num_envs > 0:
                student_path_mask = self._sts_student_path_env_mask()
                teacher_path_mask = ~student_path_mask
                if teacher_path_mask.any():
                    scan_flags[si[teacher_path_mask]] = is_new
            parts = [scan_flags[idx] for idx in idx_order]
            self.transition.scan_frame_new = torch.cat(parts, dim=0)

        if self._store_actor_role_mask():
            role_mask = torch.zeros(
                self.teacher_num_envs + self.student_num_envs, dtype=torch.bool, device=self.device
            )
            if student_path_mask is not None:
                role_mask[self.teacher_num_envs :] = student_path_mask
            self.transition.actor_role_mask = role_mask

        real_actions = torch.zeros_like(self.transition.actions)
        offset = 0
        for idx in idx_order:
            n = len(idx)
            real_actions[idx] = self.transition.actions[offset : offset + n]
            offset += n
        return real_actions

    def process_env_step(self, rewards, dones, infos):
        if self.full_depth_actor_active:
            self.transition.rewards = rewards.clone()
            self.transition.dones = dones
            if "time_outs" in infos:
                self.transition.rewards += self.gamma * torch.squeeze(
                    self.transition.values * infos["time_outs"].unsqueeze(1).to(self.device), 1
                )
            self.storage.add_transitions(self.transition)
            self.transition.clear()
            self.actor_critic.reset(dones)
            if self.if_depth and self._effective_depth_count() > 0:
                self._reset_depth_hold_on_dones(dones)
                self._accumulate_depth_reset_mask(dones)
            return rewards

        ti, si = self.teacher_env_idxs, self.student_env_idxs
        idx_order = (ti, si)

        rewards_total = rewards.clone()
        self.transition.rewards = torch.cat([rewards_total[idx] for idx in idx_order], dim=0)
        self.transition.dones = torch.cat([dones[idx] for idx in idx_order], dim=0)
        if "time_outs" in infos:
            time_outs = torch.cat([infos["time_outs"][idx] for idx in idx_order], dim=0)
            self.transition.rewards += self.gamma * torch.squeeze(
                self.transition.values * time_outs.unsqueeze(1).to(self.device), 1
            )

        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.actor_critic.reset(dones)
        if self.if_depth and self.depth_student_count > 0:
            depth_dones = dones[self.depth_env_idxs]
            self._reset_depth_hold_on_dones(depth_dones)
            self._accumulate_depth_reset_mask(depth_dones)
        if self.teacher_scan_latent_hold and self.teacher_num_envs > 0:
            self._reset_teacher_scan_hold_on_dones(dones[self.teacher_env_idxs])
        if self.sts_enabled and self.student_num_envs > 0:
            self._reset_student_teacher_path_hold_on_dones(dones[si])
        return rewards_total

    def compute_returns(self, last_critic_obs):
        if self.full_depth_actor_active:
            last_values = self.actor_critic.evaluate(last_critic_obs).detach()
            self.storage.compute_returns(last_values, self.gamma, self.lam)
            return

        ti, si = self.teacher_env_idxs, self.student_env_idxs
        idx_order = (ti, si)

        last_values = torch.cat(
            [self.actor_critic.evaluate(last_critic_obs[idx]).detach() for idx in idx_order],
            dim=0,
        )
        self.storage.compute_returns(last_values, self.gamma, self.lam)

    def _evaluate_batch(
        self,
        obs_batch,
        critic_obs_batch,
        actions_batch,
        teacher_samples,
        student_scan_latents=None,
        teacher_scan_frame_new=None,
        actor_role_mask=None,
    ):
        if self.full_depth_actor_active:
            self.actor_critic.act(
                obs_batch,
                hist_encoding=True,
                scandots_latent=student_scan_latents,
            )
            return (
                self.actor_critic.get_actions_log_prob(actions_batch),
                self.actor_critic.evaluate(critic_obs_batch),
                self.actor_critic.action_mean,
                self.actor_critic.action_std,
                self.actor_critic.entropy,
            )

        if actor_role_mask is not None:
            return self._evaluate_batch_masked(
                obs_batch,
                critic_obs_batch,
                actions_batch,
                teacher_samples,
                student_scan_latents,
                teacher_scan_frame_new,
                actor_role_mask,
            )

        teacher_end = teacher_samples
        teacher_scan = None
        student_scan = None
        if student_scan_latents is not None:
            teacher_stored = student_scan_latents[:teacher_end]
            teacher_frame_new = None
            if teacher_scan_frame_new is not None:
                teacher_frame_new = teacher_scan_frame_new[:teacher_end]
            teacher_scan = self._teacher_scan_latent_for_ppo_update(
                obs_batch[:teacher_end],
                teacher_stored,
                teacher_frame_new,
            )
            if teacher_end < student_scan_latents.shape[0]:
                student_scan = student_scan_latents[teacher_end:]
        if teacher_end > 0:
            self.actor_critic.act(
                obs_batch[:teacher_end],
                hist_encoding=False,
                scandots_latent=teacher_scan,
            )
            teacher_results = (
                self.actor_critic.get_actions_log_prob(actions_batch[:teacher_end]),
                self.actor_critic.evaluate(critic_obs_batch[:teacher_end]),
                self.actor_critic.action_mean,
                self.actor_critic.action_std,
                self.actor_critic.entropy,
            )
        else:
            teacher_results = self._empty_eval_results(actions_batch.shape[-1])

        if teacher_end >= obs_batch.shape[0]:
            return teacher_results

        scan_latent = student_scan
        self.actor_critic.act(obs_batch[teacher_end:], hist_encoding=True, scandots_latent=scan_latent)
        student_results = (
            self.actor_critic.get_actions_log_prob(actions_batch[teacher_end:]),
            self.actor_critic.evaluate(critic_obs_batch[teacher_end:]),
            self.actor_critic.action_mean,
            self.actor_critic.action_std,
            self.actor_critic.entropy,
        )
        return [torch.cat([t, s], dim=0) for t, s in zip(teacher_results, student_results)]

    def _evaluate_batch_masked(
        self,
        obs_batch,
        critic_obs_batch,
        actions_batch,
        teacher_samples,
        student_scan_latents,
        teacher_scan_frame_new,
        actor_role_mask,
    ):
        teacher_end = teacher_samples
        teacher_stored = None
        teacher_frame_new = None
        if student_scan_latents is not None:
            teacher_stored = student_scan_latents[:teacher_end]
            if teacher_scan_frame_new is not None:
                teacher_frame_new = teacher_scan_frame_new[:teacher_end]
        teacher_scan = self._teacher_scan_latent_for_ppo_update(
            obs_batch[:teacher_end],
            teacher_stored,
            teacher_frame_new,
        )
        if teacher_end > 0:
            self.actor_critic.act(
                obs_batch[:teacher_end],
                hist_encoding=False,
                scandots_latent=teacher_scan,
            )
            teacher_results = (
                self.actor_critic.get_actions_log_prob(actions_batch[:teacher_end]),
                self.actor_critic.evaluate(critic_obs_batch[:teacher_end]),
                self.actor_critic.action_mean,
                self.actor_critic.action_std,
                self.actor_critic.entropy,
            )
        else:
            teacher_results = self._empty_eval_results(actions_batch.shape[-1])

        if teacher_end >= obs_batch.shape[0]:
            return teacher_results

        obs_st = obs_batch[teacher_end:]
        critic_st = critic_obs_batch[teacher_end:]
        actions_st = actions_batch[teacher_end:]
        role_st = actor_role_mask[teacher_end:]
        stored_st = student_scan_latents[teacher_end:] if student_scan_latents is not None else None
        frame_st = teacher_scan_frame_new[teacher_end:] if teacher_scan_frame_new is not None else None
        tp_mask = ~role_st
        sp_mask = role_st
        n_st = obs_st.shape[0]
        num_actions = actions_st.shape[-1]

        actions_log_prob = torch.zeros(n_st, device=self.device)
        values = torch.zeros(n_st, 1, device=self.device)
        action_mean = torch.zeros(n_st, num_actions, device=self.device)
        action_sigma = torch.zeros(n_st, num_actions, device=self.device)
        entropy = torch.zeros(n_st, device=self.device)

        if tp_mask.any():
            scan_tp = self._teacher_scan_latent_for_ppo_update(
                obs_st[tp_mask],
                stored_st[tp_mask] if stored_st is not None else None,
                frame_st[tp_mask] if frame_st is not None else None,
            )
            self.actor_critic.act(obs_st[tp_mask], hist_encoding=False, scandots_latent=scan_tp)
            actions_log_prob[tp_mask] = self.actor_critic.get_actions_log_prob(actions_st[tp_mask])
            values[tp_mask] = self.actor_critic.evaluate(critic_st[tp_mask])
            action_mean[tp_mask] = self.actor_critic.action_mean
            action_sigma[tp_mask] = self.actor_critic.action_std
            entropy[tp_mask] = self.actor_critic.entropy

        if sp_mask.any():
            scan_sp = stored_st[sp_mask] if stored_st is not None else None
            self.actor_critic.act(obs_st[sp_mask], hist_encoding=True, scandots_latent=scan_sp)
            actions_log_prob[sp_mask] = self.actor_critic.get_actions_log_prob(actions_st[sp_mask])
            values[sp_mask] = self.actor_critic.evaluate(critic_st[sp_mask])
            action_mean[sp_mask] = self.actor_critic.action_mean
            action_sigma[sp_mask] = self.actor_critic.action_std
            entropy[sp_mask] = self.actor_critic.entropy

        student_results = (actions_log_prob, values, action_mean, action_sigma, entropy)
        return [torch.cat([t, s], dim=0) for t, s in zip(teacher_results, student_results)]

    def update(self):
        self._maybe_freeze_scan_encoder()
        self._maybe_activate_full_depth_actor()
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_estimator_loss = 0
        mean_priv_reg_loss = 0
        mean_hist_latent_loss = 0
        mean_depth_loss = self._last_depth_loss / max(self._last_depth_updates, 1)
        mean_depth_ae_loss = self._last_depth_ae_loss / max(self._last_depth_ae_updates, 1)
        self._last_depth_loss = 0.0
        self._last_depth_updates = 0
        self._last_depth_ae_loss = 0.0
        self._last_depth_ae_updates = 0
        self._scan_encoder_grad_norm_acc = torch.zeros((), device=self.device, dtype=torch.float64)
        self._scan_encoder_grad_max_acc = torch.zeros((), device=self.device, dtype=torch.float64)
        self._scan_encoder_grad_active_steps = torch.zeros((), device=self.device, dtype=torch.float64)
        self._teacher_scan_new_frame_ratio_acc = 0.0
        self._scan_encoder_train_sample_ratio_acc = 0.0

        data = list(
            self.storage.mini_batch_generator(
                self.num_mini_batches,
                self.num_learning_epochs,
                teacher_num_envs_override=self._ppo_teacher_num_envs(),
                student_num_envs_override=self.num_envs if self.full_depth_actor_active else None,
            )
        )
        ppo_teacher_envs = self._ppo_teacher_num_envs()
        teacher_samples = ppo_teacher_envs * self.storage.num_transitions_per_env // self.num_mini_batches
        if self.full_depth_actor_active:
            student_samples = self.num_envs * self.storage.num_transitions_per_env // self.num_mini_batches
        else:
            student_samples = (
                self.student_num_envs * self.storage.num_transitions_per_env // self.num_mini_batches
            )

        for sample in data:
            (
                obs_batch,
                critic_obs_batch,
                actions_batch,
                target_values_batch,
                advantages_batch,
                returns_batch,
                old_actions_log_prob_batch,
                old_mu_batch,
                old_sigma_batch,
                scan_latents_batch,
                hid_states_batch,
                scan_frame_new_batch,
                actor_role_mask_batch,
            ) = sample

            obs_policy_batch = self._obs_with_estimated_states(obs_batch)
            actions_log_prob_batch, value_batch, mu_batch, sigma_batch, entropy_batch = self._evaluate_batch(
                obs_policy_batch,
                critic_obs_batch,
                actions_batch,
                teacher_samples,
                student_scan_latents=scan_latents_batch,
                teacher_scan_frame_new=scan_frame_new_batch,
                actor_role_mask=actor_role_mask_batch,
            )

            priv_states_predicted = self.estimator(obs_batch[:, : self.num_prop])
            start = self.num_prop + self.num_scan
            estimator_loss = (
                (priv_states_predicted - obs_batch[:, start : start + self.priv_states_dim]).pow(2).mean()
            )
            self.estimator_optimizer.zero_grad()
            estimator_loss.backward()
            nn.utils.clip_grad_norm_(self.estimator.parameters(), self.max_grad_norm)
            self.estimator_optimizer.step()

            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = torch.sum(
                        torch.log(sigma_batch / old_sigma_batch + 1.0e-5)
                        + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
                        / (2.0 * torch.square(sigma_batch))
                        - 0.5,
                        axis=-1,
                    )
                    kl_mean = torch.mean(kl)
                    if kl_mean > self.desired_kl * 2.0:
                        self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                    elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                        self.learning_rate = min(1e-2, self.learning_rate * 1.5)
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                    -self.clip_param, self.clip_param
                )
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()

            with torch.inference_mode():
                hist_latent_batch = self.actor_critic.actor.infer_hist_latent(obs_batch)
            priv_latent_batch = self.actor_critic.actor.infer_priv_latent(obs_batch)
            priv_reg_loss = (priv_latent_batch - hist_latent_batch.detach()).norm(p=2, dim=1).mean()
            priv_reg_stage = min(
                max((self.counter - self.priv_reg_coef_schedual[2]), 0) / self.priv_reg_coef_schedual[3], 1
            )
            priv_reg_coef = (
                priv_reg_stage * (self.priv_reg_coef_schedual[1] - self.priv_reg_coef_schedual[0])
                + self.priv_reg_coef_schedual[0]
            )

            loss = (
                surrogate_loss
                + self.value_loss_coef * value_loss
                - self.entropy_coef * entropy_batch.mean()
                + priv_reg_coef * priv_reg_loss
            )
            self.optimizer.zero_grad()
            loss.backward()
            scan_params = self._scan_encoder_parameters()
            if scan_params:
                grad_norm, grad_max, has_grad = self._param_grad_norm(scan_params)
                self._scan_encoder_grad_norm_acc += grad_norm
                self._scan_encoder_grad_max_acc = torch.maximum(
                    self._scan_encoder_grad_max_acc,
                    torch.as_tensor(grad_max, dtype=torch.float64, device=self.device),
                )
                if has_grad:
                    self._scan_encoder_grad_active_steps += (grad_norm > 0.0).double()
            train_mask = self._scan_encoder_train_sample_mask(
                obs_batch.shape[0],
                teacher_samples,
                scan_frame_new_batch,
                actor_role_mask_batch,
            )
            if train_mask is not None:
                self._scan_encoder_train_sample_ratio_acc += train_mask.float().mean().detach().double()
                if teacher_samples > 0 and scan_frame_new_batch is not None:
                    self._teacher_scan_new_frame_ratio_acc += (
                        scan_frame_new_batch[:teacher_samples].float().mean().detach().double()
                    )
            params_to_clip = itertools.chain.from_iterable(g["params"] for g in self.optimizer.param_groups)
            nn.utils.clip_grad_norm_(params_to_clip, self.max_grad_norm)
            self.optimizer.step()

            mean_value_loss += value_loss.detach().double()
            mean_surrogate_loss += surrogate_loss.detach().double()
            mean_estimator_loss += estimator_loss.detach().double()
            mean_priv_reg_loss += priv_reg_loss.detach().double()

        if student_samples > 0:
            for sample in data:
                obs_batch = sample[0]
                student_obs = obs_batch[teacher_samples : teacher_samples + student_samples]
                with torch.no_grad():
                    priv_latent = self.actor_critic.actor.infer_priv_latent(student_obs)
                hist_latent = self.actor_critic.actor.infer_hist_latent(student_obs)
                hist_latent_loss = (priv_latent.detach() - hist_latent).norm(p=2, dim=1).mean()
                self.hist_encoder_optimizer.zero_grad()
                (self.distill_loss_coef * hist_latent_loss).backward()
                nn.utils.clip_grad_norm_(
                    self.actor_critic.actor.history_encoder.parameters(), self.max_grad_norm
                )
                self.hist_encoder_optimizer.step()
                mean_hist_latent_loss += hist_latent_loss.detach().double()

        mean_depth_loss = self._update_depth_encoder_tbptt()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_estimator_loss /= num_updates
        mean_priv_reg_loss /= num_updates
        if student_samples > 0:
            mean_hist_latent_loss /= num_updates
        else:
            mean_hist_latent_loss = 0.0
        self._last_scan_encoder_grad_norm = self._scan_encoder_grad_norm_acc / max(num_updates, 1)
        self._last_scan_encoder_grad_max = self._scan_encoder_grad_max_acc
        self._last_scan_encoder_grad_active_steps = self._scan_encoder_grad_active_steps
        self._last_teacher_scan_new_frame_ratio = self._teacher_scan_new_frame_ratio_acc / max(num_updates, 1)
        self._last_scan_encoder_train_sample_ratio = self._scan_encoder_train_sample_ratio_acc / max(
            num_updates, 1
        )
        # Diagnostics are detached from all optimizer graphs. Transfer once,
        # after all updates; leave adaptive-KL control-flow synchronizations intact.
        diagnostic_values = [
            mean_value_loss,
            mean_surrogate_loss,
            mean_estimator_loss,
            mean_priv_reg_loss,
            mean_hist_latent_loss,
            mean_depth_loss,
            mean_depth_ae_loss,
            self._last_scan_encoder_grad_norm,
            self._last_scan_encoder_grad_max,
            self._last_scan_encoder_grad_active_steps,
            self._last_teacher_scan_new_frame_ratio,
            self._last_scan_encoder_train_sample_ratio,
        ]
        diagnostic_values = (
            torch.stack(
                [
                    torch.as_tensor(value, dtype=torch.float64, device=self.device)
                    for value in diagnostic_values
                ]
            )
            .cpu()
            .tolist()
        )
        (
            mean_value_loss,
            mean_surrogate_loss,
            mean_estimator_loss,
            mean_priv_reg_loss,
            mean_hist_latent_loss,
            mean_depth_loss,
            mean_depth_ae_loss,
            self._last_scan_encoder_grad_norm,
            self._last_scan_encoder_grad_max,
            grad_active,
            self._last_teacher_scan_new_frame_ratio,
            self._last_scan_encoder_train_sample_ratio,
        ) = diagnostic_values
        self._last_scan_encoder_grad_active_steps = int(grad_active)
        self.storage.clear()
        self.update_counter()
        return (
            mean_value_loss,
            mean_surrogate_loss,
            mean_estimator_loss,
            0.0,
            0.0,
            mean_priv_reg_loss,
            priv_reg_coef,
            mean_hist_latent_loss,
            mean_depth_loss,
            mean_depth_ae_loss,
        )

    def update_counter(self):
        self.counter += 1
