# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause


import torch


class RolloutStorageCTS:
    class Transition:
        def __init__(self):
            self.observations = None
            self.critic_observations = None
            self.actions = None
            self.rewards = None
            self.dones = None
            self.values = None
            self.actions_log_prob = None
            self.action_mean = None
            self.action_sigma = None
            self.scan_latents = None
            self.scan_frame_new = None
            self.actor_role_mask = None
            self.hidden_states = None

        def clear(self):
            self.__init__()

    def __init__(
        self,
        num_envs,
        teacher_num_envs,
        num_transitions_per_env,
        obs_shape,
        privileged_obs_shape,
        actions_shape,
        scan_latent_shape=None,
        store_scan_frame_new=False,
        store_actor_role_mask=False,
        device="cpu",
    ):
        self.device = device
        self.obs_shape = obs_shape
        self.privileged_obs_shape = privileged_obs_shape
        self.actions_shape = actions_shape
        self.teacher_num_envs = teacher_num_envs
        self.student_num_envs = num_envs - teacher_num_envs

        self.observations = torch.zeros(num_transitions_per_env, num_envs, *obs_shape, device=self.device)
        if privileged_obs_shape[0] is not None:
            self.privileged_observations = torch.zeros(
                num_transitions_per_env, num_envs, *privileged_obs_shape, device=self.device
            )
        else:
            self.privileged_observations = None
        self.rewards = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.actions = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)
        self.dones = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device).byte()

        self.actions_log_prob = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.values = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.returns = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.advantages = torch.zeros(num_transitions_per_env, num_envs, 1, device=self.device)
        self.mu = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)
        self.sigma = torch.zeros(num_transitions_per_env, num_envs, *actions_shape, device=self.device)
        if scan_latent_shape is not None:
            self.scan_latents = torch.zeros(
                num_transitions_per_env, num_envs, *scan_latent_shape, device=self.device
            )
        else:
            self.scan_latents = None
        if store_scan_frame_new:
            self.scan_frame_new = torch.zeros(
                num_transitions_per_env, num_envs, dtype=torch.bool, device=self.device
            )
        else:
            self.scan_frame_new = None
        if store_actor_role_mask:
            self.actor_role_mask = torch.zeros(
                num_transitions_per_env, num_envs, dtype=torch.bool, device=self.device
            )
        else:
            self.actor_role_mask = None

        self.num_transitions_per_env = num_transitions_per_env
        self.num_envs = num_envs
        self.step = 0

    def add_transitions(self, transition: Transition):
        if self.step >= self.num_transitions_per_env:
            raise AssertionError("Rollout buffer overflow")
        self.observations[self.step].copy_(transition.observations)
        if self.privileged_observations is not None:
            self.privileged_observations[self.step].copy_(transition.critic_observations)
        self.actions[self.step].copy_(transition.actions)
        self.rewards[self.step].copy_(transition.rewards.view(-1, 1))
        self.dones[self.step].copy_(transition.dones.view(-1, 1))
        self.values[self.step].copy_(transition.values)
        self.actions_log_prob[self.step].copy_(transition.actions_log_prob.view(-1, 1))
        self.mu[self.step].copy_(transition.action_mean)
        self.sigma[self.step].copy_(transition.action_sigma)
        if self.scan_latents is not None:
            self.scan_latents[self.step].copy_(transition.scan_latents)
        if self.scan_frame_new is not None and transition.scan_frame_new is not None:
            self.scan_frame_new[self.step].copy_(transition.scan_frame_new)
        if self.actor_role_mask is not None and transition.actor_role_mask is not None:
            self.actor_role_mask[self.step].copy_(transition.actor_role_mask)
        self.step += 1

    def clear(self):
        self.step = 0

    def compute_returns(self, last_values, gamma, lam):
        advantage = 0
        for step in reversed(range(self.num_transitions_per_env)):
            if step == self.num_transitions_per_env - 1:
                next_values = last_values
            else:
                next_values = self.values[step + 1]
            next_is_not_terminal = 1.0 - self.dones[step].float()
            delta = self.rewards[step] + next_is_not_terminal * gamma * next_values - self.values[step]
            advantage = delta + next_is_not_terminal * gamma * lam * advantage
            self.returns[step] = advantage + self.values[step]

        self.advantages = self.returns - self.values
        self.advantages = (self.advantages - self.advantages.mean()) / (self.advantages.std() + 1e-8)

    def mini_batch_generator(
        self, num_mini_batches, num_epochs=8, teacher_num_envs_override=None, student_num_envs_override=None
    ):
        teacher_num_envs = (
            self.teacher_num_envs if teacher_num_envs_override is None else int(teacher_num_envs_override)
        )
        student_num_envs = (
            self.student_num_envs if student_num_envs_override is None else int(student_num_envs_override)
        )
        teacher_samples_num = teacher_num_envs * self.num_transitions_per_env
        student_samples_num = student_num_envs * self.num_transitions_per_env
        teacher_mini_batch_size = teacher_samples_num // num_mini_batches
        student_mini_batch_size = student_samples_num // num_mini_batches
        teacher_indices = torch.randperm(teacher_samples_num, requires_grad=False, device=self.device)
        student_indices = teacher_samples_num + torch.randperm(
            student_samples_num, requires_grad=False, device=self.device
        )

        obs_dims = list(range(2, self.observations.dim()))
        observations = self.observations.permute(1, 0, *obs_dims).flatten(0, 1)
        if self.privileged_observations is not None:
            critic_dims = list(range(2, self.privileged_observations.dim()))
            critic_observations = self.privileged_observations.permute(1, 0, *critic_dims).flatten(0, 1)
        else:
            critic_observations = observations

        action_dims = list(range(2, self.actions.dim()))
        actions = self.actions.permute(1, 0, *action_dims).flatten(0, 1)
        old_mu = self.mu.permute(1, 0, *action_dims).flatten(0, 1)
        old_sigma = self.sigma.permute(1, 0, *action_dims).flatten(0, 1)
        values = self.values.permute(1, 0, 2).flatten(0, 1)
        returns = self.returns.permute(1, 0, 2).flatten(0, 1)
        old_actions_log_prob = self.actions_log_prob.permute(1, 0, 2).flatten(0, 1)
        advantages = self.advantages.permute(1, 0, 2).flatten(0, 1)
        if self.scan_latents is not None:
            latent_dims = list(range(2, self.scan_latents.dim()))
            scan_latents = self.scan_latents.permute(1, 0, *latent_dims).flatten(0, 1)
        else:
            scan_latents = None
        if self.scan_frame_new is not None:
            scan_frame_new = self.scan_frame_new.permute(1, 0).flatten(0, 1)
        else:
            scan_frame_new = None
        if self.actor_role_mask is not None:
            actor_role_mask = self.actor_role_mask.permute(1, 0).flatten(0, 1)
        else:
            actor_role_mask = None

        def get_teacher_student_samples(data, sample_slice):
            (i1, i2), (j1, j2) = sample_slice
            return torch.cat([data[teacher_indices[i1:i2]], data[student_indices[j1:j2]]], 0).detach()

        for _ in range(num_epochs):
            for i in range(num_mini_batches):
                sample_slice = (
                    (i * teacher_mini_batch_size, (i + 1) * teacher_mini_batch_size),
                    (i * student_mini_batch_size, (i + 1) * student_mini_batch_size),
                )
                obs_batch = get_teacher_student_samples(observations, sample_slice)
                critic_observations_batch = get_teacher_student_samples(critic_observations, sample_slice)
                actions_batch = get_teacher_student_samples(actions, sample_slice)
                target_values_batch = get_teacher_student_samples(values, sample_slice)
                returns_batch = get_teacher_student_samples(returns, sample_slice)
                old_actions_log_prob_batch = get_teacher_student_samples(old_actions_log_prob, sample_slice)
                advantages_batch = get_teacher_student_samples(advantages, sample_slice)
                old_mu_batch = get_teacher_student_samples(old_mu, sample_slice)
                old_sigma_batch = get_teacher_student_samples(old_sigma, sample_slice)
                if scan_latents is not None:
                    scan_latents_batch = get_teacher_student_samples(scan_latents, sample_slice)
                else:
                    scan_latents_batch = None
                if scan_frame_new is not None:
                    scan_frame_new_batch = get_teacher_student_samples(scan_frame_new, sample_slice)
                else:
                    scan_frame_new_batch = None
                if actor_role_mask is not None:
                    actor_role_mask_batch = get_teacher_student_samples(actor_role_mask, sample_slice)
                else:
                    actor_role_mask_batch = None
                yield (
                    obs_batch,
                    critic_observations_batch,
                    actions_batch,
                    target_values_batch,
                    advantages_batch,
                    returns_batch,
                    old_actions_log_prob_batch,
                    old_mu_batch,
                    old_sigma_batch,
                    scan_latents_batch,
                    (None, None),
                    scan_frame_new_batch,
                    actor_role_mask_batch,
                )
