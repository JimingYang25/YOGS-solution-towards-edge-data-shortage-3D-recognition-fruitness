"""A thin gsplat adapter; model/optimizer code does not depend on gsplat internals."""
from __future__ import annotations

import importlib.metadata

import numpy as np
import torch

from .model import GaussianCloud


def require_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA PyTorch is unavailable. Install the cu128 build and run doctor first.")


def render_cloud(model, world_to_camera, K, width, height, background=None):
    from gsplat.rendering import rasterization

    if model.means.device.type != "cuda":
        raise RuntimeError("The production renderer requires CUDA; CPU unit tests use a test renderer")
    if background is None:
        background = model.means.new_zeros(3)
    rgb, alpha, info = rasterization(
        means=model.means, quats=model.quats,
        scales=model.log_scales.exp(), opacities=model.opacity_logits.sigmoid(),
        colors=model.color_logits.sigmoid(), sh_degree=None,
        viewmats=world_to_camera[None], Ks=K[None],
        width=width, height=height, packed=False, backgrounds=background[None],
        near_plane=0.01, far_plane=1000.0, render_mode="RGB")
    if torch.is_grad_enabled() and info["means2d"].requires_grad:
        info["means2d"].retain_grad()
    return rgb[0], alpha[0], info


def get_renderer(name="gsplat"):
    """Select an explicit backend; never silently fall back after CUDA failures."""
    if name == "gsplat":
        return render_cloud
    if name == "torch_reference":
        from .reference_renderer import render_cloud_torch
        return render_cloud_torch
    if name == "torch_tiled":
        from .tiled_renderer import render_cloud_tiled
        return render_cloud_tiled
    raise ValueError(f"Unknown renderer: {name}")


def cuda_smoke_test():
    """Import success is insufficient: this forces CUDA compilation and backward."""
    require_cuda()
    version = importlib.metadata.version("gsplat")
    if version != "1.5.3":
        raise RuntimeError(f"Expected gsplat==1.5.3, found {version}")
    print(f"PyTorch {torch.__version__}; CUDA build {torch.version.cuda}; gsplat {version}")
    print(f"GPU: {torch.cuda.get_device_name(0)}; capability: {torch.cuda.get_device_capability(0)}")
    cloud = GaussianCloud(np.array([[-0.1, 0, 3], [0.1, 0, 3]], np.float32),
                          np.array([[0.8, 0.2, 0.1], [0.1, 0.4, 0.8]], np.float32))
    K = torch.tensor([[80., 0, 32], [0, 80, 32], [0, 0, 1]], device="cuda")
    rgb, alpha, _ = render_cloud(cloud, torch.eye(4, device="cuda"), K, 64, 64)
    (rgb.mean() + alpha.mean()).backward()
    torch.cuda.synchronize()
    if not alpha.max() > 0:
        raise RuntimeError("CUDA renderer returned no visible splats")
    for name, parameter in cloud.named_parameters():
        if parameter.grad is None or not torch.isfinite(parameter.grad).all():
            raise RuntimeError(f"Invalid CUDA gradient: {name}")
    if cloud.means.grad.abs().sum() == 0:
        raise RuntimeError("CUDA renderer returned zero position gradients")
    print("PASS: CUDA rasterization forward and backward. Ready for a small training trial.")
