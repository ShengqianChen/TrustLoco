"""Smoke test ParkourCTS teacher/depth act/update without Isaac Gym."""

import torch
from rsl_rl.algorithms.parkour_cts import ParkourCTS
from rsl_rl.modules import ActorCriticRMA
from rsl_rl.modules.depth_backbone import (
    DepthOnlyFCBackbone58x87,
    RecurrentDepthBackbone,
    RecurrentDepthBackboneTrustMHA,
)


def test_parkour_cts_two_way_one_update():
    device = "cpu"
    num_envs = 15
    n_prop, n_scan, n_priv, n_priv_latent, history_len = 57, 176, 3, 41, 10
    num_obs = n_prop + n_scan + n_priv + n_priv_latent + n_prop * history_len
    num_actions = 16

    policy_cfg = dict(
        scan_encoder_dims=[128, 64, 32],
        actor_hidden_dims=[512, 256, 128],
        priv_encoder_dims=[64, 20],
        activation="elu",
        tanh_encoder_output=False,
    )
    actor_critic = ActorCriticRMA(
        n_prop, n_scan, num_obs, n_priv_latent, n_priv, history_len, num_actions, **policy_cfg
    ).to(device)
    estimator = torch.nn.Linear(n_prop, n_priv).to(device)

    class _Cfg:
        class env:
            n_proprio = n_prop

    depth_backbone = DepthOnlyFCBackbone58x87(n_prop, 32, 512, in_channels=1)
    depth_encoder = RecurrentDepthBackbone(depth_backbone, _Cfg, proprio_hist_len=5).to(device)
    alg = ParkourCTS(
        actor_critic,
        estimator,
        {
            "priv_states_dim": n_priv,
            "num_prop": n_prop,
            "num_scan": n_scan,
            "num_hist": history_len,
            "train_with_estimated_states": False,
            "learning_rate": 1e-3,
        },
        depth_encoder,
        {"learning_rate": 1e-3},
        None,
        num_envs,
        teacher_env_ratio=0.5,
        student_depth_enabled=True,
        device=device,
        num_steps_per_env=2,
        depth_tbptt_len=2,
        depth_mask_num_patches=25,
        depth_mask_patch_grid=(5, 5),
    )
    assert alg.teacher_num_envs == 7 and alg.depth_num_envs == 8

    alg.init_storage(num_envs, 2, [num_obs], [num_obs], [num_actions])

    obs = torch.randn(num_envs, num_obs, device=device)
    critic_obs = obs.clone()
    depth = torch.randn(alg.depth_num_envs, 55, 85, device=device)
    mask_patch = torch.ones(alg.depth_num_envs, 25, dtype=torch.bool, device=device)
    info = {
        "depth": depth,
        "depth_frame_new": True,
        "depth_mask_patch": mask_patch,
        "depth_is_fullmask": torch.zeros(alg.depth_num_envs, dtype=torch.bool, device=device),
    }

    alg.act(obs, critic_obs, info)
    rewards = torch.randn(num_envs, device=device)
    dones = torch.zeros(num_envs, device=device)
    alg.process_env_step(rewards, dones, {})
    # second new frame completes one TBPTT chunk
    alg.act(obs, critic_obs, info)
    alg.process_env_step(rewards, dones, {})
    alg.compute_returns(critic_obs)
    out = alg.update()
    assert len(out) == 10
    assert out[8] > 0  # depth loss tracked from TBPTT update
    print(f"smoke ok depth_loss={out[8]:.4f}")


def test_parkour_cts_trust_mha_one_update():
    device = "cpu"
    num_envs = 15
    n_prop, n_scan, n_priv, n_priv_latent, history_len = 57, 176, 3, 41, 10
    num_obs = n_prop + n_scan + n_priv + n_priv_latent + n_prop * history_len
    num_actions = 16
    num_patches = 25

    policy_cfg = dict(
        scan_encoder_dims=[128, 64, 32],
        actor_hidden_dims=[512, 256, 128],
        priv_encoder_dims=[64, 20],
        activation="elu",
        tanh_encoder_output=False,
    )
    actor_critic = ActorCriticRMA(
        n_prop, n_scan, num_obs, n_priv_latent, n_priv, history_len, num_actions, **policy_cfg
    ).to(device)
    estimator = torch.nn.Linear(n_prop, n_priv).to(device)

    class _Cfg:
        class env:
            n_proprio = n_prop

    depth_encoder = RecurrentDepthBackboneTrustMHA(
        _Cfg(),
        proprio_hist_len=5,
        num_patches=num_patches,
        patch_grid=(5, 5),
    ).to(device)

    alg = ParkourCTS(
        actor_critic,
        estimator,
        {
            "priv_states_dim": n_priv,
            "num_prop": n_prop,
            "num_scan": n_scan,
            "num_hist": history_len,
            "train_with_estimated_states": False,
            "learning_rate": 1e-3,
        },
        depth_encoder,
        {"learning_rate": 1e-3},
        None,
        num_envs,
        teacher_env_ratio=0.5,
        student_depth_enabled=True,
        device=device,
        num_steps_per_env=2,
        depth_tbptt_len=2,
        depth_mask_num_patches=num_patches,
        depth_mask_patch_grid=(5, 5),
    )

    alg.init_storage(num_envs, 2, [num_obs], [num_obs], [num_actions])

    obs = torch.randn(num_envs, num_obs, device=device)
    critic_obs = obs.clone()
    depth = torch.randn(alg.depth_num_envs, 55, 85, device=device)
    mask_patch = torch.ones(alg.depth_num_envs, num_patches, dtype=torch.bool, device=device)
    info = {
        "depth": depth,
        "depth_frame_new": True,
        "depth_mask_patch": mask_patch,
        "depth_is_fullmask": torch.zeros(alg.depth_num_envs, dtype=torch.bool, device=device),
    }

    alg.act(obs, critic_obs, info)
    rewards = torch.randn(num_envs, device=device)
    dones = torch.zeros(num_envs, device=device)
    alg.process_env_step(rewards, dones, {})
    alg.act(obs, critic_obs, info)
    alg.process_env_step(rewards, dones, {})
    alg.compute_returns(critic_obs)
    out = alg.update()
    assert len(out) == 10
    assert out[8] > 0


def test_teacher_scan_latent_hold():
    device = "cpu"
    num_envs = 8
    n_prop, n_scan, n_priv, n_priv_latent, history_len = 57, 176, 3, 41, 10
    num_obs = n_prop + n_scan + n_priv + n_priv_latent + n_prop * history_len
    num_actions = 16

    policy_cfg = dict(
        scan_encoder_dims=[128, 64, 32],
        actor_hidden_dims=[512, 256, 128],
        priv_encoder_dims=[64, 20],
        activation="elu",
        tanh_encoder_output=False,
    )
    actor_critic = ActorCriticRMA(
        n_prop, n_scan, num_obs, n_priv_latent, n_priv, history_len, num_actions, **policy_cfg
    ).to(device)
    estimator = torch.nn.Linear(n_prop, n_priv).to(device)

    alg = ParkourCTS(
        actor_critic,
        estimator,
        {
            "priv_states_dim": n_priv,
            "num_prop": n_prop,
            "num_scan": n_scan,
            "num_hist": history_len,
            "train_with_estimated_states": False,
            "learning_rate": 1e-3,
        },
        None,
        {"learning_rate": 1e-3},
        None,
        num_envs,
        teacher_env_ratio=1.0,
        student_depth_enabled=False,
        teacher_scan_latent_hold=True,
        device=device,
    )
    assert alg.teacher_num_envs == num_envs
    alg.init_storage(num_envs, 2, [num_obs], [num_obs], [num_actions])
    assert alg.storage.scan_latents is not None

    obs = torch.randn(num_envs, num_obs, device=device)
    critic_obs = obs.clone()
    info_new = {"scan_frame_new": True}
    info_hold = {"scan_frame_new": False}

    alg.act(obs, critic_obs, info_new)
    latent_new = alg.last_teacher_scan_latent.clone()
    alg.act(obs, critic_obs, info_hold)
    latent_hold = alg.last_teacher_scan_latent.clone()
    assert torch.allclose(latent_new, latent_hold)


def _teacher_only_hold_alg(device="cpu", num_envs=8, num_transitions=4):
    n_prop, n_scan, n_priv, n_priv_latent, history_len = 57, 176, 3, 41, 10
    num_obs = n_prop + n_scan + n_priv + n_priv_latent + n_prop * history_len
    num_actions = 16
    policy_cfg = dict(
        scan_encoder_dims=[128, 64, 32],
        actor_hidden_dims=[512, 256, 128],
        priv_encoder_dims=[64, 20],
        activation="elu",
        tanh_encoder_output=False,
    )
    actor_critic = ActorCriticRMA(
        n_prop, n_scan, num_obs, n_priv_latent, n_priv, history_len, num_actions, **policy_cfg
    ).to(device)
    estimator = torch.nn.Linear(n_prop, n_priv).to(device)
    alg = ParkourCTS(
        actor_critic,
        estimator,
        {
            "priv_states_dim": n_priv,
            "num_prop": n_prop,
            "num_scan": n_scan,
            "num_hist": history_len,
            "train_with_estimated_states": False,
            "learning_rate": 1e-3,
        },
        None,
        {"learning_rate": 1e-3},
        None,
        num_envs,
        teacher_env_ratio=1.0,
        student_depth_enabled=False,
        teacher_scan_latent_hold=True,
        device=device,
    )
    alg.init_storage(num_envs, num_transitions, [num_obs], [num_obs], [num_actions])
    return alg, num_obs, num_actions


def test_teacher_scan_latent_hold_ppo_updates_encoder_on_new_frame():
    device = "cpu"
    alg, num_obs, _ = _teacher_only_hold_alg()
    assert alg.storage.scan_frame_new is not None

    obs = torch.randn(alg.teacher_num_envs, num_obs, device=device)
    critic_obs = obs.clone()
    rewards = torch.zeros(alg.teacher_num_envs, 1, device=device)
    dones = torch.zeros(alg.teacher_num_envs, 1, dtype=torch.bool, device=device)

    before = alg.actor_critic.actor.scan_encoder[0].weight.clone()
    for _ in range(alg.storage.num_transitions_per_env):
        alg.act(obs, critic_obs, {"scan_frame_new": True})
        alg.process_env_step(rewards, dones, {})
    alg.compute_returns(critic_obs)
    alg.update()
    after = alg.actor_critic.actor.scan_encoder[0].weight
    assert (after - before).abs().max().item() > 0.0
    stats = alg.scan_encoder_grad_stats()
    assert stats["grad_norm"] > 0.0
    assert stats["teacher_scan_new_frame_ratio"] > 0.0


def test_teacher_scan_latent_hold_ppo_skips_encoder_on_hold_frame():
    device = "cpu"
    alg, num_obs, _ = _teacher_only_hold_alg()
    obs = torch.randn(alg.teacher_num_envs, num_obs, device=device)
    critic_obs = obs.clone()
    rewards = torch.zeros(alg.teacher_num_envs, 1, device=device)
    dones = torch.zeros(alg.teacher_num_envs, 1, dtype=torch.bool, device=device)

    before = alg.actor_critic.actor.scan_encoder[0].weight.clone()
    for _ in range(alg.storage.num_transitions_per_env):
        alg.act(obs, critic_obs, {"scan_frame_new": False})
        alg.process_env_step(rewards, dones, {})
    alg.compute_returns(critic_obs)
    alg.update()
    after = alg.actor_critic.actor.scan_encoder[0].weight
    assert (after - before).abs().max().item() == 0.0
    stats = alg.scan_encoder_grad_stats()
    assert stats["grad_norm"] == 0.0
    assert stats["grad_active_steps"] == 0
    assert stats["teacher_scan_new_frame_ratio"] == 0.0


def _sts_alg(device="cpu", num_envs=16, counter=0):
    n_prop, n_scan, n_priv, n_priv_latent, history_len = 57, 176, 3, 41, 10
    num_obs = n_prop + n_scan + n_priv + n_priv_latent + n_prop * history_len
    num_actions = 16
    policy_cfg = dict(
        scan_encoder_dims=[128, 64, 32],
        actor_hidden_dims=[512, 256, 128],
        priv_encoder_dims=[64, 20],
        activation="elu",
        tanh_encoder_output=False,
    )
    actor_critic = ActorCriticRMA(
        n_prop, n_scan, num_obs, n_priv_latent, n_priv, history_len, num_actions, **policy_cfg
    ).to(device)
    estimator = torch.nn.Linear(n_prop, n_priv).to(device)

    class _Cfg:
        class env:
            n_proprio = n_prop

    depth_backbone = DepthOnlyFCBackbone58x87(n_prop, 32, 512, in_channels=1)
    depth_encoder = RecurrentDepthBackbone(depth_backbone, _Cfg, proprio_hist_len=5).to(device)

    alg = ParkourCTS(
        actor_critic,
        estimator,
        {
            "priv_states_dim": n_priv,
            "num_prop": n_prop,
            "num_scan": n_scan,
            "num_hist": history_len,
            "train_with_estimated_states": False,
            "learning_rate": 1e-3,
        },
        depth_encoder,
        {"learning_rate": 1e-3},
        None,
        num_envs,
        teacher_env_ratio=0.5,
        student_depth_enabled=True,
        teacher_scan_latent_hold=True,
        sts_enabled=True,
        sts_student_start_iter=4000,
        sts_student_ramp_iters=4000,
        sts_student_final_ratio=1.0,
        device=device,
        depth_tbptt_len=2,
        depth_mask_num_patches=25,
        depth_mask_patch_grid=(5, 5),
    )
    alg.counter = counter
    alg.init_storage(num_envs, 2, [num_obs], [num_obs], [num_actions])
    return alg, num_obs, num_actions


def test_sts_early_phase_all_student_envs_use_teacher_path():
    device = "cpu"
    alg, num_obs, _ = _sts_alg(counter=0)
    assert alg.sts_student_participation_ratio() == 0.0
    sp, tp, total = alg.sts_student_actor_env_counts()
    assert sp == 0 and tp == total == alg.student_num_envs
    assert alg.storage.actor_role_mask is not None

    obs = torch.randn(alg.teacher_num_envs + alg.student_num_envs, num_obs, device=device)
    critic_obs = obs.clone()
    depth = torch.randn(alg.depth_num_envs, 55, 85, device=device)
    info = {
        "scan_frame_new": True,
        "depth": depth,
        "depth_frame_new": True,
        "depth_mask_patch": torch.ones(alg.depth_num_envs, 25, dtype=torch.bool, device=device),
        "depth_is_fullmask": torch.zeros(alg.depth_num_envs, dtype=torch.bool, device=device),
    }
    alg.act(obs, critic_obs, info)
    assert alg.transition.actor_role_mask is not None
    assert not alg.transition.actor_role_mask[alg.teacher_num_envs :].any()


def test_sts_post_ramp_student_path_active():
    alg, num_obs, _ = _sts_alg(counter=6000)
    assert alg.sts_student_participation_ratio() == 0.5
    sp, tp, total = alg.sts_student_actor_env_counts()
    assert sp == total // 2 and tp == total - sp


def test_sts_early_phase_scan_encoder_gets_grad():
    device = "cpu"
    alg, num_obs, _ = _sts_alg(counter=0)
    obs = torch.randn(alg.teacher_num_envs + alg.student_num_envs, num_obs, device=device)
    critic_obs = obs.clone()
    depth = torch.randn(alg.depth_num_envs, 55, 85, device=device)
    rewards = torch.zeros(obs.shape[0], device=device)
    dones = torch.zeros(obs.shape[0], dtype=torch.bool, device=device)
    info = {
        "scan_frame_new": True,
        "depth": depth,
        "depth_frame_new": True,
        "depth_mask_patch": torch.ones(alg.depth_num_envs, 25, dtype=torch.bool, device=device),
        "depth_is_fullmask": torch.zeros(alg.depth_num_envs, dtype=torch.bool, device=device),
    }
    before = alg.actor_critic.actor.scan_encoder[0].weight.clone()
    for _ in range(alg.storage.num_transitions_per_env):
        alg.act(obs, critic_obs, info)
        alg.process_env_step(rewards, dones, {})
    alg.compute_returns(critic_obs)
    alg.update()
    after = alg.actor_critic.actor.scan_encoder[0].weight
    assert (after - before).abs().max().item() > 0.0
    stats = alg.scan_encoder_grad_stats()
    assert stats["grad_norm"] > 0.0
    assert stats["scan_encoder_train_sample_ratio"] > 0.15


if __name__ == "__main__":
    test_parkour_cts_two_way_one_update()
    test_parkour_cts_trust_mha_one_update()
    test_teacher_scan_latent_hold()
    test_teacher_scan_latent_hold_ppo_updates_encoder_on_new_frame()
    test_teacher_scan_latent_hold_ppo_skips_encoder_on_hold_frame()
    test_sts_early_phase_all_student_envs_use_teacher_path()
    test_sts_post_ramp_student_path_active()
    test_sts_early_phase_scan_encoder_gets_grad()
