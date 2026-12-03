"""Tiled rasterization parity, backward and actual CUDA scale checks."""
import numpy as np
import pytest
import torch
from segment_gaussian.model import GaussianCloud
from segment_gaussian.reference_renderer import render_cloud_torch
from segment_gaussian.tiled_renderer import render_cloud_tiled


def scene(device='cpu'):
    rng = np.random.default_rng(17)
    xyz = rng.uniform([-.6, -.4, 2.0], [.6, .4, 4.0], (24, 3)).astype(np.float32)
    xyz[-1, 2] = -2
    xyz[-2, 0] = 15
    model = GaussianCloud(xyz, rng.uniform(.1, .9, xyz.shape).astype(np.float32), device=device).double()
    with torch.no_grad():
        model.log_scales.copy_(torch.tensor(rng.uniform(-3.0, -1.5, (24, 3)), device=device))
        model.quats.copy_(torch.tensor(rng.normal(size=(24, 4)), device=device))
        model.opacity_logits.fill_(.8)
    T = torch.eye(4, device=device, dtype=torch.float64)
    T[0, 3] = .08
    K = torch.tensor([[55, 0, 31.5], [0, 53, 23.5], [0, 0, 1]], device=device, dtype=torch.float64)
    return model, T, K


def evaluate(renderer, model, T, K, width, height):
    model.zero_grad(set_to_none=True)
    background = model.means.new_tensor([.1, .2, .3], requires_grad=True)
    rgb, alpha, info = renderer(model, T, K, width, height, background)
    ramp = torch.linspace(.1, 1.0, width*height, device=rgb.device, dtype=rgb.dtype).reshape(height, width, 1)
    (rgb.mul(ramp).sum()+.3*alpha.square().sum()).backward()
    return (rgb.detach(), alpha.detach(), [p.grad.clone() for p in model.parameters()],
            info['means2d'].grad.clone(), background.grad.clone())


@pytest.mark.parametrize('width,height', [(65, 49), (23, 19)])
def test_tiled_matches_dense_images_all_parameter_gradients_and_screen_gradients(width, height):
    model, T, K = scene()
    dense = evaluate(render_cloud_torch, model, T, K, width, height)
    tiled = evaluate(render_cloud_tiled, model, T, K, width, height)
    for left, right in zip(dense[:2], tiled[:2]):
        torch.testing.assert_close(left, right, atol=2e-11, rtol=2e-10)
    for left, right in zip(dense[2], tiled[2]):
        torch.testing.assert_close(left, right, atol=2e-8, rtol=2e-9)
    torch.testing.assert_close(dense[3], tiled[3], atol=2e-8, rtol=2e-9)
    torch.testing.assert_close(dense[4], tiled[4], atol=2e-8, rtol=2e-9)


def test_empty_tiles_and_behind_camera_are_background_with_zero_model_gradients():
    model, T, K = scene()
    with torch.no_grad():
        model.means[:, 2] = -2
    rgb, alpha, gradients, projected, bg = evaluate(render_cloud_tiled, model, T, K, 65, 49)
    assert not alpha.any()
    torch.testing.assert_close(rgb, rgb.new_tensor([.1, .2, .3]).expand_as(rgb))
    assert all(not value.any() for value in gradients)
    assert not projected.any()
    assert (bg > 0).all()


def test_recomputed_position_gradient_matches_finite_difference():
    model, T, K = scene()
    def loss():
        rgb, alpha, _ = render_cloud_tiled(model, T, K, 65, 49)
        return rgb[20:35, 15:40].sum()+.2*alpha[20:35, 15:40].square().sum()
    loss().backward()
    actual = model.means.grad[3, 0].item()
    epsilon = 1e-6
    with torch.no_grad():
        old = model.means[3, 0].item()
        model.means[3, 0] = old+epsilon
        high = loss().item()
        model.means[3, 0] = old-epsilon
        low = loss().item()
        model.means[3, 0] = old
    assert actual == pytest.approx((high-low)/(2*epsilon), abs=1e-6, rel=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_4096_gaussians_actual_cuda_backward_uses_bounded_memory():
    rng = np.random.default_rng(32)
    xyz = rng.uniform([-.8, -.5, 2], [.8, .5, 4], (4096, 3)).astype(np.float32)
    model = GaussianCloud(xyz, rng.uniform(.1, .9, xyz.shape).astype(np.float32), device='cuda')
    T = torch.eye(4, device='cuda')
    K = torch.tensor([[120, 0, 80], [0, 120, 60], [0, 0, 1]], device='cuda', dtype=torch.float32)
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    rgb, alpha, info = render_cloud_tiled(model, T, K, 160, 120)
    (rgb.square().mean()+alpha.mean()).backward()
    torch.cuda.synchronize()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.means.grad.abs().sum() > 0
    assert info['means2d'].grad.abs().sum() > 0
    assert torch.cuda.max_memory_allocated()-base < 1024**3
