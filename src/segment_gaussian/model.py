"""Gaussian parameters, explicit Adam groups, and a small readable split/prune rule."""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn


PARAMETERS = ("means", "log_scales", "quats", "opacity_logits", "color_logits")


def logit(values):
    return torch.logit(values.clamp(1e-5, 1 - 1e-5))


def quaternion_matrix(q):
    """Normalized wxyz -> 3x3 rotation, one matrix per Gaussian."""
    w, x, y, z = nn.functional.normalize(q, dim=-1).unbind(-1)
    return torch.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), dim=-1).reshape(-1, 3, 3)


class GaussianCloud(nn.Module):
    def __init__(self, xyz: np.ndarray, rgb: np.ndarray, device="cuda"):
        super().__init__()
        if len(xyz) < 2 or xyz.shape != rgb.shape or xyz.shape[1] != 3:
            raise ValueError("At least two XYZ/RGB seed pairs are required")
        if not np.isfinite(xyz).all() or not np.isfinite(rgb).all():
            raise ValueError("Seeds contain nonfinite values")
        distances, _ = cKDTree(xyz).query(xyz, k=2)
        scales = np.clip(distances[:, 1] * 0.7, 0.002, 0.05)
        self.means = nn.Parameter(torch.as_tensor(xyz, dtype=torch.float32, device=device).clone())
        self.log_scales = nn.Parameter(torch.tensor(np.log(scales), dtype=torch.float32,
                                                     device=device)[:, None].repeat(1, 3))
        quats = torch.zeros((len(xyz), 4), device=device)
        quats[:, 0] = 1
        self.quats = nn.Parameter(quats)
        self.opacity_logits = nn.Parameter(torch.full((len(xyz),), math.log(0.1 / 0.9), device=device))
        self.color_logits = nn.Parameter(logit(torch.as_tensor(rgb, dtype=torch.float32, device=device)))

    def __len__(self):
        return self.means.shape[0]

    def optimizer(self, rates):
        return torch.optim.Adam([{"params": [getattr(self, name)], "lr": rates[name], "name": name}
                                 for name in PARAMETERS], eps=1e-15)

    @torch.no_grad()
    def constrain(self):
        self.log_scales.clamp_(math.log(1e-4), math.log(1.0))
        self.opacity_logits.clamp_(-12, 12)
        self.color_logits.clamp_(-12, 12)
        norms = self.quats.norm(dim=-1)
        self.quats[norms < 1e-8] = self.quats.new_tensor([1, 0, 0, 0])
        self.quats.copy_(nn.functional.normalize(self.quats, dim=-1))

    @torch.no_grad()
    def refine(self, optimizer, scores, threshold, max_gaussians, max_splits=256,
               min_opacity=0.01, min_survivors=32):
        """Prune obvious failures; split high-screen-gradient Gaussians.

        This is a deliberately simple engineering baseline, not gsplat's full
        adaptive strategy. Unchanged rows retain Adam moments; new children do not.
        """
        opacity = self.opacity_logits.sigmoid()
        max_scale = self.log_scales.exp().amax(dim=1)
        geometric_valid = ((max_scale <= 0.5) & (self.means.norm(dim=1) < 4))
        for name in PARAMETERS:
            values = getattr(self, name).reshape(len(self), -1)
            geometric_valid &= torch.isfinite(values).all(dim=1)
        valid_indices = torch.where(geometric_valid)[0]
        if len(valid_indices) < 2:
            raise RuntimeError("Fewer than two geometrically valid Gaussians remain; mapping has diverged")
        keep = geometric_valid & (opacity >= min_opacity)
        minimum = min(min_survivors, len(valid_indices))
        if keep.sum() < minimum:
            # Never resurrect invalid geometry just to meet the survivor count.
            restore = valid_indices[opacity[valid_indices].topk(minimum).indices]
            keep[restore] = True
        survivors = torch.where(keep)[0]
        candidates = torch.where(keep & (scores > threshold) & (max_scale > 0.002))[0]
        # Splitting replaces one parent by two children, adding one net Gaussian.
        count = min(len(candidates), max_splits, max(0, max_gaussians - len(survivors)))
        split = candidates[scores[candidates].topk(count).indices] if count else candidates[:0]
        keep[split] = False
        unchanged = torch.where(keep)[0]
        source = torch.cat((unchanged, split, split))
        tensors = {name: getattr(self, name).detach()[source].clone() for name in PARAMETERS}
        if count:
            scale = self.log_scales[split].exp()
            axis = scale.argmax(dim=1)
            rotations = quaternion_matrix(self.quats[split])
            direction = rotations[torch.arange(count, device=axis.device), :, axis]
            offset = direction * scale.max(dim=1).values[:, None] * 0.5
            start = len(unchanged)
            tensors["means"][start:start+count] -= offset
            tensors["means"][start+count:] += offset
            tensors["log_scales"][start:] -= math.log(1.6)
            child_alpha = 1 - torch.sqrt(1 - opacity[split])
            tensors["opacity_logits"][start:] = logit(child_alpha).repeat(2)
        for group in optimizer.param_groups:
            name = group["name"]
            previous = getattr(self, name)
            replacement = nn.Parameter(tensors[name])
            state = optimizer.state.pop(previous, {})
            for key, value in list(state.items()):
                if isinstance(value, torch.Tensor) and value.shape == previous.shape:
                    updated = value[source].clone()
                    updated[len(unchanged):] = 0
                    state[key] = updated
            setattr(self, name, replacement)
            group["params"] = [replacement]
            if state:
                optimizer.state[replacement] = state
        return {"split_parents": count, "pruned": int(len(scores) - len(survivors)),
                "gaussians": len(self)}

    def save(self, path, metadata):
        torch.save({"model_state": {k: v.detach().cpu() for k, v in self.state_dict().items()},
                    "metadata": metadata}, path)

    @classmethod
    def load(cls, path, device="cuda"):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        state = checkpoint["model_state"]
        model = cls(state["means"].numpy(), state["color_logits"].sigmoid().numpy(), device)
        model.load_state_dict({k: v.to(device) for k, v in state.items()})
        return model, checkpoint["metadata"]
