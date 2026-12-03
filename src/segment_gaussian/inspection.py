"""Inspect actual Gaussian renders; training-view metrics are not held-out tests."""
from __future__ import annotations
import argparse
from itertools import combinations
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp
import torch
from .io import local_path, read_json, sha256, write_image, write_json
from .model import GaussianCloud
from .renderer import get_renderer
from .training import load_training_views


def color_image(rgb):
    return cv2.cvtColor((rgb.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


def title(image, text):
    image = image.copy()
    cv2.rectangle(image, (0, 0), (image.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(image, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, .46, (255, 255, 255), 1)
    return image


@torch.no_grad()
def inspect_scene(scene_path, checkpoint_path, output_path, interpolation_frames=16, renderer='torch_reference'):
    from types import SimpleNamespace
    if interpolation_frames < 2:
        raise ValueError('interpolation_frames must be at least2')
    args = SimpleNamespace(scene=Path(scene_path), checkpoint=Path(checkpoint_path), output=Path(output_path))
    render_cloud = get_renderer(renderer)
    scene_path, checkpoint = args.scene.resolve(), args.checkpoint.resolve()
    model, metadata = GaussianCloud.load(checkpoint)
    if metadata['scene_sha256'] != sha256(scene_path):
        raise ValueError('Checkpoint does not match scene')
    for name, values in model.named_parameters():
        if not torch.isfinite(values).all():
            raise ValueError('Nonfinite checkpoint parameters: ' + name)
    scene, views = load_training_views(scene_path, 'cuda')
    with np.load(local_path(scene_path.parent, scene['seeds']), allow_pickle=False) as seeds:
        xyz, colors = seeds['xyz'], seeds['rgb']
        seed_center = xyz.mean(0)
        initial_limit = metadata['config']['initial_max_gaussians']
        if len(xyz) > initial_limit:
            indices = np.random.default_rng(metadata['config']['seed']).choice(len(xyz), initial_limit, replace=False)
            xyz, colors = xyz[indices], colors[indices]
        initial = GaussianCloud(xyz, colors)
    args.output.mkdir(parents=True, exist_ok=False)
    rows, metrics, captured_frames = [], [], []
    for view in views:
        target = view['target'].cuda()
        fg, bg = view['foreground'].cuda(), view['background'].cuda()
        before, _, _ = render_cloud(initial, view['T'], view['intrinsics'], view['width'], view['height'])
        after, alpha, _ = render_cloud(model, view['T'], view['intrinsics'], view['width'], view['height'])
        opacity = alpha.squeeze(-1)
        initial_mse = (before[fg] - target[fg]).square().mean().clamp_min(1e-12)
        final_mse = (after[fg] - target[fg]).square().mean().clamp_min(1e-12)
        metrics.append({'name': view['name'], 'foreground_pixels': int(fg.sum()),
                        'initial_fg_psnr_db': float(-10 * initial_mse.log10()),
                        'final_fg_psnr_db': float(-10 * final_mse.log10()),
                        'initial_fg_l1': float((before[fg] - target[fg]).abs().mean()),
                        'final_fg_l1': float((after[fg] - target[fg]).abs().mean()),
                        'final_fg_alpha_mean': float(opacity[fg].mean()),
                        'final_bg_alpha_mean': float(opacity[bg].mean()) if bg.any() else None,
                        'final_bg_alpha_gt_0_1_fraction': float((opacity[bg] > .1).float().mean()) if bg.any() else None})
        alpha_bgr = cv2.cvtColor((opacity.cpu().numpy().clip(0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        target_bgr = color_image(target * fg[..., None])
        rendered = color_image(after)
        captured_frames.append((view['name'], title(rendered, view['name'] + ' captured TRAINING camera')))
        stem = Path(view['name']).stem
        write_image(args.output / f'{stem}_rgb.png', rendered)
        write_image(args.output / f'{stem}_alpha.png', alpha_bgr)
        rows.append(np.hstack([title(target_bgr, view['name'] + ' reliable FG target'),
                               title(color_image(before), 'Initial sparse seed Gaussians'),
                               title(rendered, 'Trained Gaussians; training view'),
                               title(alpha_bgr, 'Rendered opacity')]))
    write_image(args.output / 'training_comparison_sheet.png', np.vstack(rows))
    for page, offset in enumerate(range(0, len(rows), 4), 1):
        write_image(args.output / f'training_comparison_page_{page:02d}.png', np.vstack(rows[offset:offset+4]))
    captured_frames.sort(key=lambda item: item[0])
    captured_animation = [Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)) for _, image in captured_frames]
    captured_animation[0].save(args.output / 'all_captured_cameras.gif', save_all=True,
        append_images=captured_animation[1:], duration=220, loop=0)
    tiles = [cv2.resize(image, (320,240)) for _,image in captured_frames]
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    write_image(args.output / 'all_rendered_views_sheet.png', np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,len(tiles),4)]))
    # Interpolate actual camera centers and rotations; never linearly interpolate rotation matrices.
    centers = [-np.asarray(v['world_to_camera'])[:3, :3].T @ np.asarray(v['world_to_camera'])[:3, 3] for v in views]
    directions = np.asarray(centers) - seed_center
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    i, j = max(combinations(range(len(views)), 2), key=lambda p: np.arccos(np.clip(directions[p[0]] @ directions[p[1]], -1, 1)))
    start, end = views[i], views[j]
    rotations = Rotation.from_matrix(np.stack([np.asarray(v['world_to_camera'])[:3, :3].T for v in (start, end)]))
    slerp = Slerp([0, 1], rotations)
    animation, poses = [], []
    for step, amount in enumerate(np.linspace(0, 1, interpolation_frames)):
        Rcw = slerp(float(amount)).as_matrix().T
        center = (1 - amount) * centers[i] + amount * centers[j]
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = Rcw, -Rcw @ center
        rgb, _, _ = render_cloud(model, torch.tensor(T, device='cuda', dtype=torch.float32), start['intrinsics'], start['width'], start['height'])
        image = title(color_image(rgb), f'Interpolated camera {step+1}/{interpolation_frames}; no ground truth')
        write_image(args.output / f'interpolated_{step:02d}.png', image)
        animation.append(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)))
        poses.append({'amount': float(amount), 'world_to_camera': T.tolist()})
    animation[0].save(args.output / 'partial_view_interpolation.gif', save_all=True,
                      append_images=animation[1:] + animation[-2:0:-1], duration=120, loop=0)
    write_json(args.output / 'inspection_report.json', {
        'checkpoint': str(checkpoint), 'checkpoint_sha256': sha256(checkpoint), 'scene_sha256': sha256(scene_path),
        'experimental_only': True, 'approved_for_reconstruction': False, 'gaussian_count': len(model),
        'renderer': renderer, 'gsplat_cuda_extension_used': renderer == 'gsplat',
        'training_views_only': True, 'held_out_test': False,
        'metrics': metrics, 'mean_initial_fg_l1': float(np.mean([m['initial_fg_l1'] for m in metrics])),
        'mean_final_fg_l1': float(np.mean([m['final_fg_l1'] for m in metrics])),
        'interpolated_between': [start['name'], end['name']], 'interpolated_poses': poses,
        'limitations': [f'{len(views)} captured training cameras; coverage follows the recorded path', 'No backside or transparent-surface validation',
                        'Interpolation has no ground truth; training metrics do not prove geometric quality',
                        'Calibration provenance belongs to the scene; mask boundaries remain experimental']})
    print('Saved actual Gaussian inspection renders:', args.output, flush=True)
    print('Mean foreground L1:', np.mean([m['initial_fg_l1'] for m in metrics]), '->', np.mean([m['final_fg_l1'] for m in metrics]), flush=True)

    return read_json(args.output / 'inspection_report.json')
