"""Small reference 3D Gaussian rasterizer in PyTorch; slower than gsplat.

Projects anisotropic 3D covariance with the pinhole Jacobian, adds the 0.3px^2
screen filter, and composites depth-sorted Gaussian opacity front to back.
Uses corner-coordinate intrinsics: pixel centers are (column+.5, row+.5).
It is an experimental renderer, not a replacement for gsplat's tiled kernels.
"""
from __future__ import annotations
import torch
from .model import quaternion_matrix

_GRID = {}


def render_cloud_torch(model, world_to_camera, K, width, height, background=None):
    if len(model) > 512:
        raise ValueError('Reference renderer is bounded to 512 Gaussians; use a tiled renderer for larger runs')
    R, t = world_to_camera[:3, :3], world_to_camera[:3, 3]
    camera = model.means @ R.T + t
    z = camera[:, 2].clamp_min(.01)
    projected = torch.stack((K[0, 0] * camera[:, 0] / z + K[0, 2],
                             K[1, 1] * camera[:, 1] / z + K[1, 2]), dim=-1)[None]
    if projected.requires_grad:
        projected.retain_grad()
    zero = torch.zeros_like(z)
    J = torch.stack((K[0, 0] / z, zero, -K[0, 0] * camera[:, 0] / z.square(),
                     zero, K[1, 1] / z, -K[1, 1] * camera[:, 1] / z.square()), dim=-1).reshape(-1, 2, 3)
    rotation = quaternion_matrix(model.quats)
    covariance = (rotation * model.log_scales.exp().square()[:, None, :]) @ rotation.transpose(-1, -2)
    camera_covariance = R[None] @ covariance @ R.T[None]
    screen = J @ camera_covariance @ J.transpose(-1, -2)
    screen = screen + torch.eye(2, device=z.device, dtype=z.dtype)[None] * .3
    a, b, c = screen[:, 0, 0], screen[:, 0, 1], screen[:, 1, 1]
    determinant = (a * c - b.square()).clamp_min(1e-12)
    inverse = torch.stack((c / determinant, -b / determinant, a / determinant), dim=-1)
    order = torch.argsort(camera[:, 2])
    conic, mean = inverse[order], projected[0][order]
    valid = (camera[:, 2] > .01) & (camera[:, 2] < 1000)
    opacity = (model.opacity_logits.sigmoid() * valid)[order]
    colors = model.color_logits.sigmoid()[order]
    if background is None:
        background = model.means.new_zeros(3)
    key = (width, height, str(z.device), z.dtype)
    if key not in _GRID:
        yy, xx = torch.meshgrid(torch.arange(height, device=z.device, dtype=z.dtype) + .5,
                                torch.arange(width, device=z.device, dtype=z.dtype) + .5, indexing='ij')
        _GRID[key] = (xx.flatten(), yy.flatten())
    xx, yy = _GRID[key]
    images, alphas = [], []
    chunk = min(65536, max(1024, 8_000_000 // len(model)))
    for begin in range(0, width * height, chunk):
        dx = xx[None, begin:begin+chunk] - mean[:, 0, None]
        dy = yy[None, begin:begin+chunk] - mean[:, 1, None]
        power = -.5 * (conic[:, 0, None] * dx.square() + 2 * conic[:, 1, None] * dx * dy + conic[:, 2, None] * dy.square())
        alpha = (opacity[:, None] * power.clamp_max(0).exp()).clamp_max(.99)
        alpha = torch.where(alpha >= 1 / 255, alpha, 0)
        transmission = torch.cat((torch.ones_like(alpha[:1]), (1 - alpha[:-1]).cumprod(dim=0)), dim=0)
        weights = transmission * alpha
        accumulated = weights.sum(dim=0).clamp(0, 1)
        images.append(weights.T @ colors + (1 - accumulated[:, None]) * background)
        alphas.append(accumulated)
    image = torch.cat(images).reshape(height, width, 3)
    alpha = torch.cat(alphas).reshape(height, width, 1)
    return image, alpha, {'means2d': projected}


render_cloud_torch.max_gaussians = 512
