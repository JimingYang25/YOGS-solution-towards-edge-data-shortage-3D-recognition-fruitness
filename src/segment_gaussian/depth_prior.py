"""Validated optional aligned-depth supervision for the isolated surfel trainer."""
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .io import read_json, sha256


def load_depth_priors(directory, scene_path, views, device):
    directory = Path(directory).resolve()
    report_path = directory / 'report.json'; report = read_json(report_path)
    if report['scene_sha256'] != sha256(scene_path) or report.get('reserved_images_inferred') is not False:
        raise ValueError('Depth prior must be bound to this training scene only')
    expected = {v['name'] for v in views}
    if len(report['rows']) != len(expected) or {r['name'] for r in report['rows']} != expected:
        raise ValueError('Depth prior view set does not match training views')
    records = {r['name']: r for r in report['rows']}
    priors = {}; hashes = {str(report_path): sha256(report_path)}
    for view in views:
        path = directory / (Path(view['name']).stem + '.npz')
        hashes[str(path)] = sha256(path)
        with np.load(path, allow_pickle=False) as data:
            depth, confidence = data['depth'], data['confidence']
        shape = (view['height'], view['width'])
        if depth.shape != shape or confidence.shape != shape or not np.isfinite(depth).all() or not np.isfinite(confidence).all():
            raise ValueError('Invalid prior shape or nonfinite values')
        foreground = view['foreground'].cpu().numpy()
        if ((confidence < 0) | (confidence > 1)).any() or (confidence[~foreground] != 0).any() or ((depth <= 0) & (confidence > 0)).any():
            raise ValueError('Invalid confidence/depth or supervision outside foreground')
        if not records[view['name']]['accepted'] and confidence.any():
            raise ValueError('Rejected depth map has nonzero confidence')
        priors[view['name']] = tuple(torch.tensor(a, device=device) for a in (depth, confidence))
    if not any(bool((weight > 0).any()) for _, weight in priors.values()):
        raise ValueError('No accepted depth supervision')
    return priors, hashes


def soft_depth_loss(depth, alpha, prior, confidence, foreground):
    """Smooth L1 in relative camera Z; confidence and opacity gate are fixed."""
    valid = foreground & (confidence > 0) & (alpha[..., 0].detach() > .1)
    predicted = depth[..., 0][valid]
    if not valid.any():
        return predicted.sum() * 0
    relative = (predicted - prior[valid]) / prior[valid]
    error = F.smooth_l1_loss(relative, torch.zeros_like(relative), beta=.05, reduction='none')
    weights = confidence[valid]
    return (error * weights).sum() / weights.sum().clamp_min(1)
