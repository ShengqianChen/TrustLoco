import torch

from rsl_rl.modules.depth_autoencoder import DepthAutoEncoder


def test_depth_ae_forward_backward():
    model = DepthAutoEncoder(image_shape=(55, 85), latent_dim=32)
    depth_stack = torch.randn(4, 1, 55, 85)

    recon = model(depth_stack)
    assert recon.shape == depth_stack.shape

    loss = (recon - depth_stack).pow(2).mean()
    assert torch.isfinite(loss)

    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None for g in grads)
    assert all(torch.isfinite(g).all() for g in grads)


def test_depth_ae_minibatch_matches_full_batch_grad():
    torch.manual_seed(0)
    model_full = DepthAutoEncoder(image_shape=(55, 85), latent_dim=32)
    model_mb = DepthAutoEncoder(image_shape=(55, 85), latent_dim=32)
    model_mb.load_state_dict(model_full.state_dict())

    depth_stack = torch.randn(16, 1, 55, 85)
    mb = 4
    batch_size = depth_stack.shape[0]

    model_full.zero_grad()
    recon_full = model_full(depth_stack)
    loss_full = (recon_full - depth_stack).pow(2).mean()
    loss_full.backward()
    grads_full = [p.grad.clone() for p in model_full.parameters() if p.requires_grad]

    model_mb.zero_grad()
    total_loss = 0.0
    for start in range(0, batch_size, mb):
        end = min(start + mb, batch_size)
        chunk = depth_stack[start:end]
        recon = model_mb(chunk)
        chunk_loss = (recon - chunk).pow(2).mean()
        weight = (end - start) / batch_size
        (weight * chunk_loss).backward()
        total_loss += chunk_loss.item() * weight

    grads_mb = [p.grad for p in model_mb.parameters() if p.requires_grad]
    assert abs(total_loss - loss_full.item()) < 1e-5
    for g_full, g_mb in zip(grads_full, grads_mb):
        assert torch.allclose(g_full, g_mb, rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    test_depth_ae_forward_backward()
    test_depth_ae_minibatch_matches_full_batch_grad()
    print("depth AE smoke test passed")
