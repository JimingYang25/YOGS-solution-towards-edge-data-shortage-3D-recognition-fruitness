"""Object-only RGB supervision plus known-background opacity suppression."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def masked_dssim(rgb, target, foreground):
    """Mean (1 - SSIM) / 2 over fully reliable 11x11 Gaussian windows."""
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or target.shape != rgb.shape:
        raise ValueError("Expected matching HxWx3 RGB tensors")
    if (not rgb.is_floating_point() or target.dtype != rgb.dtype
            or target.device != rgb.device or foreground.shape != rgb.shape[:2]
            or foreground.dtype != torch.bool or foreground.device != rgb.device):
        raise ValueError("RGB and foreground dtype, shape or device mismatch")
    reliable = rgb[foreground]
    if not torch.isfinite(reliable).all() or not torch.isfinite(target[foreground]).all():
        raise ValueError("Reliable foreground RGB must be finite")
    zero = reliable.sum() * 0
    if min(rgb.shape[:2]) < 11:
        return zero
    mask = foreground[None, None]
    counts = F.conv2d(mask.to(rgb.dtype), rgb.new_ones((1, 1, 11, 11)))
    eligible = counts == 121
    if not eligible.any():
        return zero

    # Mask before moments so unknown values cannot contaminate a valid window.
    x = torch.where(mask, rgb.permute(2, 0, 1)[None], 0)
    y = torch.where(mask, target.permute(2, 0, 1)[None], 0)
    coordinates = torch.arange(11, dtype=rgb.dtype, device=rgb.device) - 5
    gaussian = torch.exp(-coordinates.square() / (2 * 1.5 ** 2))
    gaussian = gaussian / gaussian.sum()
    kernel = (gaussian[:, None] * gaussian[None, :])[None, None]
    values = torch.cat((x, y, x.square(), y.square(), x * y), dim=1)
    moments = F.conv2d(values, kernel.repeat(15, 1, 1, 1), groups=15)
    mean_x, mean_y, second_x, second_y, cross = moments.chunk(5, dim=1)
    variance_x = (second_x - mean_x.square()).clamp_min(0)
    variance_y = (second_y - mean_y.square()).clamp_min(0)
    covariance = cross - mean_x * mean_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim = ((2 * mean_x * mean_y + c1) * (2 * covariance + c2)
            / ((mean_x.square() + mean_y.square() + c1)
               * (variance_x + variance_y + c2)))
    dssim = (1 - ssim) / 2
    return dssim[eligible.expand_as(dssim)].mean()


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    expanded = mask.to(values.dtype)
    while expanded.ndim < values.ndim:
        expanded = expanded.unsqueeze(-1)
    expanded = expanded.expand_as(values)
    # Empty sets produce a differentiable zero, not NaN.
    return (values * expanded).sum() / expanded.sum().clamp_min(1)


def object_loss(rgb, alpha, target, foreground, background,
                background_weight=0.1, foreground_alpha_weight=0.0, dssim_weight=0.0):
    """No supervision outside the reliable label sets.

    Default foreground alpha weight is ZERO: a transparent bottle is not known
    opaque. Set a positive value only for an object that can be assumed opaque.
    This simple renderer does not physically model refraction or transmission.
    """
    if not 0 <= dssim_weight <= 1:
        raise ValueError("dssim_weight must be finite and between 0 and 1")
    photometric = masked_mean((rgb - target).abs(), foreground)
    structural = masked_dssim(rgb, target, foreground) if dssim_weight else rgb.new_zeros(())
    rgb_loss = ((1 - dssim_weight) * photometric + dssim_weight * structural
                if dssim_weight else photometric)
    exterior_alpha = masked_mean(alpha, background)
    interior_alpha = masked_mean((1 - alpha).abs(), foreground)
    loss = rgb_loss + background_weight * exterior_alpha + foreground_alpha_weight * interior_alpha
    return loss, {"rgb_l1": photometric, "rgb_dssim": structural, "background_alpha": exterior_alpha,
                  "foreground_alpha_error": interior_alpha}
