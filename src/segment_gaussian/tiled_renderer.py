"""Bounded-memory, spatially tiled Gaussian rendering with existing PyTorch ops.

Tile membership is conservative for the renderer's 1/255 alpha cutoff. Backward
recomputes one bounded batch at a time rather than retaining every tile graph.
This trades compute for memory; no compiled extension or approximate top-k is used.
Only first-order differentiation is supported.
"""
from __future__ import annotations

import numpy as np
import torch
from .model import quaternion_matrix

_TILE = 32
_PAIR_BUDGET = 1_048_576


def _project(model, world_to_camera, K):
    R, t = world_to_camera[:3, :3], world_to_camera[:3, 3]
    camera = model.means @ R.T + t
    z = camera[:, 2].clamp_min(.01)
    projected = torch.stack((K[0, 0]*camera[:, 0]/z + K[0, 2],
                             K[1, 1]*camera[:, 1]/z + K[1, 2]), dim=-1)[None]
    if projected.requires_grad:
        projected.retain_grad()
    zero = torch.zeros_like(z)
    J = torch.stack((K[0, 0]/z, zero, -K[0, 0]*camera[:, 0]/z.square(),
                     zero, K[1, 1]/z, -K[1, 1]*camera[:, 1]/z.square()), dim=-1).reshape(-1, 2, 3)
    rotation = quaternion_matrix(model.quats)
    covariance = (rotation*model.log_scales.exp().square()[:, None, :]) @ rotation.transpose(-1, -2)
    screen = J @ (R[None] @ covariance @ R.T[None]) @ J.transpose(-1, -2)
    screen = screen + torch.eye(2, device=z.device, dtype=z.dtype)[None]*.3
    a, b, c = screen[:, 0, 0], screen[:, 0, 1], screen[:, 1, 1]
    determinant = (a*c-b.square()).clamp_min(1e-12)
    inverse = torch.stack((c/determinant, -b/determinant, a/determinant), dim=-1)
    order = torch.argsort(camera[:, 2])
    valid = (camera[:, 2] > .01) & (camera[:, 2] < 1000)
    opacity = (model.opacity_logits.sigmoid()*valid)[order]
    return (projected, projected[0][order], inverse[order], opacity,
            model.color_logits.sigmoid()[order], screen[order])


def _plan(mean, screen, opacity, width, height):
    # q <= 2*log(255*opacity) bounds every nonzero alpha. Covariance diagonal
    # gives the exact axis-aligned extent of that ellipse; add one pixel for
    # numerical conservatism. Membership is discrete, as in tiled rasterizers.
    with torch.no_grad():
        radius = (2*(opacity*255).clamp_min(1).log()[:, None]*
                  screen.diagonal(dim1=-2, dim2=-1)).clamp_min(0).sqrt()+1
        bounds = torch.cat((mean-radius, mean+radius), dim=1).cpu().numpy()
        enabled = (opacity >= 1/255).cpu().numpy()
    buckets = {}
    for top in range(0, height, _TILE):
        for left in range(0, width, _TILE):
            active = np.flatnonzero(enabled & (bounds[:, 0] <= left+_TILE) &
                (bounds[:, 2] >= left) & (bounds[:, 1] <= top+_TILE) & (bounds[:, 3] >= top))
            # The projected arrays are already depth-sorted; preserve that order.
            count = max(1, 1 << (max(1, len(active))-1).bit_length())
            buckets.setdefault(count, []).append((top, left, active))
    device = mean.device
    yy, xx = np.mgrid[:_TILE, :_TILE]
    plans = []
    for count, tiles in sorted(buckets.items()):
        batch_size = max(1, min(32, _PAIR_BUDGET//(count*_TILE*_TILE)))
        for start in range(0, len(tiles), batch_size):
            batch = tiles[start:start+batch_size]
            indices = np.zeros((len(batch), count), dtype=np.int64)
            present = np.zeros_like(indices, dtype=bool)
            pixels, valid_pixels = [], []
            for row, (top, left, active) in enumerate(batch):
                indices[row, :len(active)] = active
                present[row, :len(active)] = True
                px, py = xx+left, yy+top
                valid_pixels.append(((px < width) & (py < height)).ravel())
                pixels.append((py*width+px).ravel())
            plans.append(tuple(torch.as_tensor(array, device=device) for array in
                (indices, present, np.stack(pixels), np.stack(valid_pixels))))
    return plans


def _batch(mean, conic, opacity, colors, background, plan, width):
    ids, present, pixels, valid_pixels = plan
    centers, precision = mean[ids], conic[ids]
    xx = (pixels % width).to(mean.dtype)+.5
    yy = (pixels // width).to(mean.dtype)+.5
    dx, dy = xx[:, None]-centers[:, :, 0, None], yy[:, None]-centers[:, :, 1, None]
    power = -.5*(precision[:, :, 0, None]*dx.square() +
                  2*precision[:, :, 1, None]*dx*dy + precision[:, :, 2, None]*dy.square())
    alpha = (opacity[ids, None]*present[:, :, None]*power.clamp_max(0).exp()).clamp_max(.99)
    alpha = torch.where(alpha >= 1/255, alpha, 0)
    transmission = torch.cat((torch.ones_like(alpha[:, :1]),
                               (1-alpha[:, :-1]).cumprod(dim=1)), dim=1)
    weights = transmission*alpha
    accumulated = weights.sum(dim=1).clamp(0, 1)
    rgb = weights.transpose(1, 2) @ colors[ids] + (1-accumulated[:, :, None])*background
    return torch.cat((rgb, accumulated[:, :, None]), dim=-1)


class _RecomputeTiles(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mean, conic, opacity, colors, background, plans, width, height):
        ctx.save_for_backward(mean, conic, opacity, colors, background)
        ctx.plans, ctx.width = plans, width
        output = mean.new_empty((width*height, 4))
        for plan in plans:
            values = _batch(mean, conic, opacity, colors, background, plan, width)
            pixels, valid = plan[2:]
            output[pixels[valid]] = values[valid]
        return output.reshape(height, width, 4)

    @staticmethod
    def backward(ctx, gradient):
        inputs = tuple(value.detach().requires_grad_(True) for value in ctx.saved_tensors)
        totals = [torch.zeros_like(value) for value in inputs]
        gradient = gradient.reshape(-1, 4)
        with torch.enable_grad():
            for plan in ctx.plans:
                values = _batch(*inputs, plan, ctx.width)
                pixels, valid = plan[2:]
                selected = values[valid]
                grads = torch.autograd.grad(selected, inputs, gradient[pixels[valid]],
                                             create_graph=False)
                for total, value in zip(totals, grads):
                    total.add_(value)
        return (*totals, None, None, None)


def render_cloud_tiled(model, world_to_camera, K, width, height, background=None):
    """Render using bounded tile batches, retaining original-order screen gradients."""
    if len(model) > render_cloud_tiled.max_gaussians:
        raise ValueError('Tiled renderer supports at most 16384 Gaussians')
    projected, mean, conic, opacity, colors, screen = _project(model, world_to_camera, K)
    if background is None:
        background = model.means.new_zeros(3)
    plans = _plan(mean, screen, opacity, width, height)
    result = _RecomputeTiles.apply(mean, conic, opacity, colors, background, plans, width, height)
    return result[..., :3], result[..., 3:], {'means2d': projected}


render_cloud_tiled.max_gaussians = 16384
