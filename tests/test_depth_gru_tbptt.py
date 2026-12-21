"""Smoke test depth GRU sequence TBPTT without Isaac Gym."""

import torch

from rsl_rl.modules.depth_backbone import (
    DepthOnlyFCBackbone58x87,
    RecurrentDepthBackbone,
    RecurrentDepthBackboneTrustMHA,
)


def test_recurrent_depth_backbone_sequence_tbptt():
    device = "cpu"
    torch.manual_seed(0)
    n_prop, scan_dim = 57, 32
    t_steps, batch_size = 4, 3
    obs_dim = n_prop * 10

    class _Cfg:
        class env:
            n_proprio = n_prop

    base = DepthOnlyFCBackbone58x87(n_prop, scan_dim, 512, in_channels=1).to(device)
    depth_encoder = RecurrentDepthBackbone(base, _Cfg, proprio_hist_len=5).to(device)

    depth_seq = torch.randn(t_steps, batch_size, 55, 85, device=device)
    obs_seq = torch.randn(t_steps, batch_size, obs_dim, device=device)
    reset_masks = torch.zeros(t_steps, batch_size, dtype=torch.bool, device=device)
    reset_masks[2, 1] = True

    pred, hidden = depth_encoder(
        depth_seq,
        obs_seq,
        masks=reset_masks,
        return_hidden=True,
    )
    assert pred.shape == (t_steps, batch_size, scan_dim)
    assert hidden.shape == (1, batch_size, 64)

    target = torch.randn_like(pred)
    loss = (pred - target).pow(2).mean()
    loss.backward()
    assert depth_encoder.rnn.weight_hh_l0.grad is not None
    assert depth_encoder.rnn.weight_hh_l0.grad.abs().sum().item() > 0


def test_recurrent_depth_backbone_trust_mha_batched_forward():
    device = "cpu"
    torch.manual_seed(3)
    n_prop, scan_dim = 57, 32
    t_steps, batch_size = 4, 3
    obs_dim = n_prop * 10
    num_patches = 25

    class _Cfg:
        class env:
            n_proprio = n_prop

    depth_encoder = RecurrentDepthBackboneTrustMHA(
        _Cfg(),
        proprio_hist_len=5,
        num_patches=num_patches,
        patch_grid=(5, 5),
    ).to(device)

    depth_seq = torch.randn(t_steps, batch_size, 55, 85, device=device)
    obs_seq = torch.randn(t_steps, batch_size, obs_dim, device=device)
    mask_seq = torch.ones(t_steps, batch_size, num_patches, dtype=torch.bool, device=device)
    fullmask_seq = torch.zeros(t_steps, batch_size, dtype=torch.bool, device=device)
    reset_masks = torch.zeros(t_steps, batch_size, dtype=torch.bool, device=device)
    reset_masks[2, 1] = True

    pred, hidden = depth_encoder(
        depth_seq,
        obs_seq,
        mask_patch=mask_seq,
        is_fullmask=fullmask_seq,
        masks=reset_masks,
        return_hidden=True,
    )
    assert pred.shape == (t_steps, batch_size, scan_dim)
    assert hidden.shape == (1, batch_size, depth_encoder.gru_hidden_dim)

    target = torch.randn_like(pred)
    loss = (pred - target).pow(2).mean()
    loss.backward()
    assert depth_encoder.rnn.weight_hh_l0.grad is not None
    assert depth_encoder.rnn.weight_hh_l0.grad.abs().sum().item() > 0
    assert depth_encoder.patch_encoder.cnn[0].weight.grad is not None


def test_depth_tbptt_env_minibatches():
    from rsl_rl.algorithms.parkour_cts import ParkourCTS
    from rsl_rl.modules import ActorCriticRMA

    device = "cpu"
    n_prop, n_scan, n_priv, n_priv_latent, history_len = 57, 176, 3, 41, 10
    num_obs = n_prop + n_scan + n_priv + n_priv_latent + n_prop * history_len
    num_actions = 16
    actor_critic = ActorCriticRMA(
        n_prop,
        n_scan,
        num_obs,
        n_priv_latent,
        n_priv,
        history_len,
        num_actions,
        scan_encoder_dims=[128, 64, 32],
        actor_hidden_dims=[512, 256, 128],
        priv_encoder_dims=[64, 20],
        activation="elu",
        tanh_encoder_output=False,
    ).to(device)
    estimator = torch.nn.Linear(n_prop, n_priv).to(device)

    class _Cfg:
        class env:
            n_proprio = n_prop

    base = DepthOnlyFCBackbone58x87(n_prop, 32, 512, in_channels=1).to(device)
    depth_encoder = RecurrentDepthBackbone(base, _Cfg, proprio_hist_len=5).to(device)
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
        {"learning_rate": 1e-3, "depth_shape": (85, 55)},
        None,
        12,
        teacher_env_ratio=0.5,
        student_depth_enabled=True,
        device=device,
        depth_tbptt_len=2,
        depth_tbptt_minibatches=3,
        depth_mask_num_patches=25,
        depth_mask_patch_grid=(5, 5),
    )

    for _ in range(4):
        alg._depth_tbptt_encoder_in.append(torch.randn(6, 55, 85, device=device))
        alg._depth_tbptt_obs.append(torch.randn(6, num_obs, device=device))
        alg._depth_tbptt_resets.append(torch.zeros(6, dtype=torch.bool, device=device))

    loss = alg._update_depth_encoder_tbptt()
    assert loss > 0
    assert len(alg._depth_tbptt_encoder_in) == 0


def test_depth_tbptt_trust_mha_queues_frames():
    from rsl_rl.algorithms.parkour_cts import ParkourCTS
    from rsl_rl.modules import ActorCriticRMA

    device = "cpu"
    n_prop, n_scan, n_priv, n_priv_latent, history_len = 57, 176, 3, 41, 10
    num_obs = n_prop + n_scan + n_priv + n_priv_latent + n_prop * history_len
    num_actions = 16
    num_patches = 25
    actor_critic = ActorCriticRMA(
        n_prop,
        n_scan,
        num_obs,
        n_priv_latent,
        n_priv,
        history_len,
        num_actions,
        scan_encoder_dims=[128, 64, 32],
        actor_hidden_dims=[512, 256, 128],
        priv_encoder_dims=[64, 20],
        activation="elu",
        tanh_encoder_output=False,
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
        {"learning_rate": 1e-3, "depth_shape": (85, 55)},
        None,
        12,
        teacher_env_ratio=0.5,
        student_depth_enabled=True,
        device=device,
        depth_tbptt_len=2,
        depth_tbptt_minibatches=3,
        depth_mask_num_patches=num_patches,
        depth_mask_patch_grid=(5, 5),
    )

    for _ in range(4):
        alg._push_depth_tbptt_sample(
            torch.randn(6, 55, 85, device=device),
            torch.randn(6, num_obs, device=device),
            torch.zeros(6, dtype=torch.bool, device=device),
            mask_patch=torch.ones(6, num_patches, dtype=torch.bool, device=device),
            is_fullmask=torch.zeros(6, dtype=torch.bool, device=device),
        )

    loss = alg._update_depth_encoder_tbptt()
    assert loss > 0
    assert len(alg._depth_tbptt_encoder_in) == 0
    assert len(alg._depth_tbptt_mask_patch) == 0


def test_depth_tbptt_multi_epoch():
    from rsl_rl.algorithms.parkour_cts import ParkourCTS
    from rsl_rl.modules import ActorCriticRMA

    device = "cpu"
    n_prop, n_scan, n_priv, n_priv_latent, history_len = 57, 176, 3, 41, 10
    num_obs = n_prop + n_scan + n_priv + n_priv_latent + n_prop * history_len
    num_actions = 16
    actor_critic = ActorCriticRMA(
        n_prop,
        n_scan,
        num_obs,
        n_priv_latent,
        n_priv,
        history_len,
        num_actions,
        scan_encoder_dims=[128, 64, 32],
        actor_hidden_dims=[512, 256, 128],
        priv_encoder_dims=[64, 20],
        activation="elu",
        tanh_encoder_output=False,
    ).to(device)
    estimator = torch.nn.Linear(n_prop, n_priv).to(device)

    class _Cfg:
        class env:
            n_proprio = n_prop

    base = DepthOnlyFCBackbone58x87(n_prop, 32, 512, in_channels=1).to(device)
    depth_encoder = RecurrentDepthBackbone(base, _Cfg, proprio_hist_len=5).to(device)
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
        {"learning_rate": 1e-3, "depth_shape": (85, 55)},
        None,
        12,
        teacher_env_ratio=0.5,
        student_depth_enabled=True,
        device=device,
        depth_tbptt_len=2,
        depth_tbptt_minibatches=3,
        depth_tbptt_epochs=3,
        depth_mask_num_patches=25,
        depth_mask_patch_grid=(5, 5),
    )

    for _ in range(4):
        alg._depth_tbptt_encoder_in.append(torch.randn(6, 55, 85, device=device))
        alg._depth_tbptt_obs.append(torch.randn(6, num_obs, device=device))
        alg._depth_tbptt_resets.append(torch.zeros(6, dtype=torch.bool, device=device))

    before = [p.clone() for p in depth_encoder.parameters()]
    loss = alg._update_depth_encoder_tbptt()
    after = list(depth_encoder.parameters())
    assert loss > 0
    assert len(alg._depth_tbptt_encoder_in) == 0
    assert any(not torch.equal(b, a) for b, a in zip(before, after))


if __name__ == "__main__":
    test_recurrent_depth_backbone_sequence_tbptt()
    test_recurrent_depth_backbone_trust_mha_batched_forward()
    test_depth_tbptt_env_minibatches()
    test_depth_tbptt_trust_mha_queues_frames()
    test_depth_tbptt_multi_epoch()
    print("depth GRU TBPTT smoke ok")
