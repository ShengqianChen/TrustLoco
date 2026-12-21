"""Smoke tests for RecurrentDepthBackboneTrustMHA."""

import torch

from rsl_rl.modules.depth_backbone import RecurrentDepthBackboneTrustMHA


def _make_cfg(n_proprio=57):
    class _Cfg:
        class env:
            pass

    _Cfg.env.n_proprio = n_proprio
    return _Cfg()


def test_trust_mha_single_step_forward():
    device = "cpu"
    torch.manual_seed(0)
    n_prop = 57
    obs_dim = n_prop * 10
    batch = 4
    num_patches = 25

    enc = RecurrentDepthBackboneTrustMHA(
        _make_cfg(n_prop),
        proprio_hist_len=5,
        d_model=8,
        n_heads=2,
        num_patches=num_patches,
        patch_grid=(5, 5),
        proprio_num_tokens=8,
        proprio_hidden_dim=64,
        query_hidden_dim=32,
    ).to(device)

    depth = torch.randn(batch, 55, 85, device=device)
    obs = torch.randn(batch, obs_dim, device=device)
    mask_patch = torch.ones(batch, num_patches, dtype=torch.bool, device=device)
    mask_patch[:, :3] = False
    is_fullmask = torch.zeros(batch, dtype=torch.bool, device=device)

    out = enc(depth, obs, mask_patch=mask_patch, is_fullmask=is_fullmask)
    assert out.shape == (batch, 32)


def test_trust_mha_tbptt_and_grad():
    device = "cpu"
    torch.manual_seed(1)
    n_prop = 57
    obs_dim = n_prop * 10
    t_steps, batch = 4, 3
    num_patches = 25

    enc = RecurrentDepthBackboneTrustMHA(
        _make_cfg(n_prop),
        proprio_hist_len=5,
        num_patches=num_patches,
        patch_grid=(5, 5),
    ).to(device)

    depth_seq = torch.randn(t_steps, batch, 55, 85, device=device)
    obs_seq = torch.randn(t_steps, batch, obs_dim, device=device)
    mask_seq = torch.ones(t_steps, batch, num_patches, dtype=torch.bool, device=device)
    mask_seq[1, :, 0] = False
    fullmask_seq = torch.zeros(t_steps, batch, dtype=torch.bool, device=device)
    reset_masks = torch.zeros(t_steps, batch, dtype=torch.bool, device=device)
    reset_masks[2, 1] = True

    pred, hidden = enc(
        depth_seq,
        obs_seq,
        mask_patch=mask_seq,
        is_fullmask=fullmask_seq,
        masks=reset_masks,
        return_hidden=True,
    )
    assert pred.shape == (t_steps, batch, 32)
    assert hidden.shape == (1, batch, enc.gru_hidden_dim)

    loss = (pred - torch.randn_like(pred)).pow(2).mean()
    loss.backward()
    assert enc.rnn.weight_hh_l0.grad is not None
    assert enc.rnn.weight_hh_l0.grad.abs().sum().item() > 0
    assert enc.patch_encoder.cnn[0].weight.grad is not None


def test_trust_mha_attention_shape_and_fullmask():
    device = "cpu"
    torch.manual_seed(2)
    n_prop = 57
    obs_dim = n_prop * 10
    batch = 2
    num_patches = 25

    enc = RecurrentDepthBackboneTrustMHA(
        _make_cfg(n_prop),
        num_patches=num_patches,
        patch_grid=(5, 5),
    ).to(device)

    depth = torch.randn(batch, 55, 85, device=device)
    obs = torch.randn(batch, obs_dim, device=device)
    mask_patch = torch.zeros(batch, num_patches, dtype=torch.bool, device=device)
    is_fullmask = torch.ones(batch, dtype=torch.bool, device=device)

    out, attn = enc(
        depth,
        obs,
        mask_patch=mask_patch,
        is_fullmask=is_fullmask,
        return_attn=True,
    )
    assert out.shape == (batch, 32)
    assert attn.shape == (batch, num_patches + enc.num_proprio_tokens)
    proprio_mass = attn[:, num_patches:].sum(dim=-1)
    visual_mass = attn[:, :num_patches].sum(dim=-1)
    assert torch.all(proprio_mass > visual_mass)
    assert torch.allclose(attn.sum(dim=-1), torch.ones(batch, device=device), atol=1e-5)


def test_visual_attn_slice_excludes_proprio():
    attn = torch.tensor([[0.1, 0.2, 0.3, 0.4]], dtype=torch.float32)
    visual = attn[0, :3].detach().cpu().numpy()
    torch.testing.assert_close(torch.from_numpy(visual), torch.tensor([0.1, 0.2, 0.3]))


if __name__ == "__main__":
    test_trust_mha_single_step_forward()
    test_trust_mha_tbptt_and_grad()
    test_trust_mha_attention_shape_and_fullmask()
    print("trust query fusion smoke ok")
