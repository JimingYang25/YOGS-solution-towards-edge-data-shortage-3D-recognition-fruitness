"""The explicit offline optimization loop; one registered image per iteration."""
from __future__ import annotations

import csv
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from .config import TrainConfig
from .export import export_ply
from .io import binary_mask, local_path, new_output, read_image, read_json, sha256, write_image, write_json
from .losses import masked_mean, object_loss
from .model import GaussianCloud
from .renderer import render_cloud, require_cuda


def load_training_views(scene_path: Path, device, *, minimum_views=3):
    scene_path = Path(scene_path).resolve()
    scene = read_json(scene_path)
    manifest_path = (scene_path.parent / scene["prepared_manifest"]).resolve()
    manifest = read_json(manifest_path)
    entries = {f["name"]: f for f in manifest["frames"]}
    views = []
    for camera in scene["cameras"]:
        entry = entries[camera["name"]]
        shape = (camera["height"], camera["width"])
        rgb = read_image(local_path(manifest_path.parent, entry["image"]))
        if rgb.shape[:2] != shape:
            raise ValueError(f"Prepared RGB shape changed: {camera['name']}")
        fg, bg = (binary_mask(local_path(manifest_path.parent, entry[key]), shape)
                  for key in ("foreground", "background"))
        if not fg.any() or (fg & bg).any():
            raise ValueError(f"Invalid foreground/background regions: {camera['name']}")
        views.append({**camera,
                      "target": torch.from_numpy(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB).copy()).float() / 255,
                      "foreground": torch.from_numpy(fg), "background": torch.from_numpy(bg),
                      "T": torch.tensor(camera["world_to_camera"], dtype=torch.float32, device=device),
                      "intrinsics": torch.tensor(camera["K"], dtype=torch.float32, device=device)})
    if minimum_views < 1:
        raise ValueError("minimum_views must be positive")
    if len(views) < minimum_views:
        raise ValueError(
            f"At least {minimum_views} registered cameras are required"
        )
    return scene, views


def view_tensors(view, device):
    return tuple(view[key].to(device) for key in ("target", "foreground", "background"))


@torch.no_grad()
def save_preview(model, view, output, device, renderer=render_cloud):
    rgb, alpha, _ = renderer(model, view["T"], view["intrinsics"], view["width"], view["height"])
    color = (rgb.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    opacity = (alpha.squeeze(-1).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    write_image(output.with_suffix(".png"), cv2.cvtColor(color, cv2.COLOR_RGB2BGR))
    write_image(output.with_name(output.name + "_alpha").with_suffix(".png"), opacity)


@torch.no_grad()
def training_view_metrics(model, views, device, renderer):
    results = []
    for view in views:
        rgb, _, _ = renderer(model, view["T"], view["intrinsics"], view["width"], view["height"])
        target, foreground, _ = view_tensors(view, device)
        mse = masked_mean((rgb - target).square(), foreground).clamp_min(1e-12)
        results.append({"name": view["name"],
                        "object_psnr_db": float(-10 * torch.log10(mse)),
                        "object_l1": float(masked_mean((rgb - target).abs(), foreground))})
    return {"protocol": "TRAINING views only; not held-out evaluation. Poses and seeds use all views.",
            "views": results,
            "mean_object_psnr_db": float(np.mean([r["object_psnr_db"] for r in results]))}


def train(scene_path: Path, output: Path, config: TrainConfig, device="cuda", renderer=render_cloud):
    """Renderer injection makes the loop testable without pretending CPU = CUDA."""
    if getattr(renderer, "max_gaussians", None) is not None and config.max_gaussians > renderer.max_gaussians:
        raise ValueError(f"Selected renderer supports at most {renderer.max_gaussians} Gaussians")
    config.validate()
    if device == "cuda":
        require_cuda()
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(config.seed)
    seed_rng = np.random.default_rng(config.seed)
    camera_rng = np.random.default_rng(np.random.SeedSequence([config.seed, 1]))
    scene_path = Path(scene_path).resolve()
    scene, views = load_training_views(scene_path, device)
    training_counts = {view["name"]: 0 for view in views}
    if len(training_counts) != len(views):
        raise ValueError("Training camera names must be unique")
    with np.load(local_path(scene_path.parent, scene["seeds"]), allow_pickle=False) as seeds:
        xyz, rgb = seeds["xyz"], seeds["rgb"]
    if len(xyz) > config.initial_max_gaussians:
        indices = seed_rng.choice(len(xyz), config.initial_max_gaussians, replace=False)
        xyz, rgb = xyz[indices], rgb[indices]
    model = GaussianCloud(xyz, rgb, device=device)
    optimizer = model.optimizer(config.learning_rates)
    output = new_output(output)
    write_json(output / "config.json", config.to_dict())
    write_json(output / "normalization.json", scene["normalization"])
    metadata = {"schema_version": 1, "scene_sha256": sha256(scene_path),
                "scene": os.path.relpath(scene_path, output).replace(os.sep, "/"),
                "config": config.to_dict(), "normalization": scene["normalization"]}
    metadata["renderer"] = f"{renderer.__module__}.{renderer.__name__}"
    metadata["sampling"] = {
        "protocol": "independent_seed_and_camera_rng_v1",
        "seed_selection_entropy": config.seed,
        "camera_order_entropy": [config.seed, 1],
        "numpy_version": np.__version__,
    }
    metadata["objective"] = {
        "rgb_l1_weight": 1 - config.dssim_weight, "dssim_weight": config.dssim_weight,
        "dssim_definition": "(1 - SSIM) / 2; RGB range [0, 1]",
        "dssim_window": "11x11 Gaussian sigma=1.5; entirely reliable foreground; no padding",
        "background_alpha_weight": config.background_alpha_weight,
        "foreground_alpha_weight": config.foreground_alpha_weight,
        "scale_regularization": config.scale_regularization,
        "losses_sha256": sha256(Path(__file__).with_name("losses.py")),
    }
    score_sum = torch.zeros(len(model), device=device)
    score_count = torch.zeros_like(score_sum)
    started = time.perf_counter()
    order = []
    fields = ["iteration", "view", "loss", "rgb_l1", "rgb_dssim", "background_alpha", "gaussians", "elapsed_s"]
    with (output / "training.csv").open("w", newline="", encoding="utf-8") as stream:
        log = csv.DictWriter(stream, fieldnames=fields)
        log.writeheader()
        for step in range(1, config.iterations + 1):
            if not order:
                order = camera_rng.permutation(len(views)).tolist()
            view = views[order.pop()]
            training_counts[view["name"]] += 1
            target, foreground, background = view_tensors(view, device)
            optimizer.zero_grad(set_to_none=True)
            rendered, alpha, info = renderer(model, view["T"], view["intrinsics"],
                                               view["width"], view["height"])
            loss, parts = object_loss(rendered, alpha, target, foreground, background,
                                      config.background_alpha_weight, config.foreground_alpha_weight,
                                      dssim_weight=config.dssim_weight)
            loss = loss + config.scale_regularization * model.log_scales.exp().mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss at iteration {step}; inspect the previous checkpoint")
            loss.backward()
            for name, parameter in model.named_parameters():
                if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                    raise RuntimeError(f"Nonfinite gradient in {name} at iteration {step}")
            projected = info["means2d"]
            if projected.grad is not None:
                # gsplat gives pixel-coordinate gradients; normalize by image size.
                gradient = projected.grad[0].detach() * projected.new_tensor(
                    [view["width"] / 2, view["height"] / 2])
                magnitude = gradient.norm(dim=-1)
                score_sum += magnitude
                score_count += magnitude > 0
            optimizer.step()
            model.constrain()
            if config.refine_start <= step <= config.refine_stop and step % config.refine_every == 0:
                scores = score_sum / score_count.clamp_min(1)
                stats = model.refine(optimizer, scores, config.gradient_threshold,
                                      config.max_gaussians, config.max_splits_per_refinement)
                print(f"Refine {step}: {stats}", flush=True)
                score_sum = torch.zeros(len(model), device=device)
                score_count = torch.zeros_like(score_sum)
            if step == 1 or step % config.log_every == 0 or step == config.iterations:
                if device == "cuda":
                    torch.cuda.synchronize()
                row = {"iteration": step, "view": view["name"], "loss": float(loss.detach()),
                       "rgb_l1": float(parts["rgb_l1"].detach()),
                       "rgb_dssim": float(parts["rgb_dssim"].detach()),
                       "background_alpha": float(parts["background_alpha"].detach()),
                       "gaussians": len(model), "elapsed_s": time.perf_counter() - started}
                log.writerow(row)
                stream.flush()
                print(f"{step}/{config.iterations} | loss {row['loss']:.5f} | {len(model)} Gaussians", flush=True)
            if step % config.save_every == 0:
                model.save(output / f"step_{step:06d}.pt", {**metadata, "iteration": step})
                save_preview(model, views[0], output / f"preview_{step:06d}", device, renderer)
    model.save(output / "final.pt", {**metadata, "iteration": config.iterations})
    export_ply(model, output / "object.ply")
    save_preview(model, views[0], output / "preview_final", device, renderer)
    write_json(output / "training_view_metrics.json", training_view_metrics(model, views, device, renderer))
    report = {"iterations": config.iterations, "final_gaussians": len(model),
              "elapsed_seconds": time.perf_counter() - started,
              "peak_allocated_gpu_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
              "device": str(device), "torch": torch.__version__,
              "renderer": f"{renderer.__module__}.{renderer.__name__}",
              "color_model": "degree-zero/view-independent RGB; no transmission or refraction model",
              "poses_optimized_during_training": False, "online_slam": False,
              "sampling": metadata["sampling"], "objective": metadata["objective"]}
    report.update({"training_view_count": len(training_counts), "training_steps_per_view": training_counts,
                   "experimental_only": scene.get("experimental_only", True),
                   "approved_for_reconstruction": scene.get("approved_for_reconstruction", False),
                   "segmentation_backend": scene.get("segmentation_backend")})
    write_json(output / "run_report.json", report)
    print(f"Saved Gaussian model: {output / 'object.ply'}")
    return report


def render_saved(checkpoint: Path, scene_path: Path, output: Path, camera_index=0, pose: Path | None = None,
                 renderer=render_cloud):
    require_cuda()
    model, metadata = GaussianCloud.load(checkpoint)
    if metadata["scene_sha256"] != sha256(scene_path):
        raise ValueError("Checkpoint and scene.json do not match")
    _, views = load_training_views(scene_path, "cuda")
    view = views[camera_index].copy()
    if pose:
        T = np.asarray(read_json(pose)["world_to_camera"], dtype=np.float32)
        if T.shape != (4, 4) or not np.isfinite(T).all() or not np.allclose(T[3], [0, 0, 0, 1]):
            raise ValueError("Novel pose must be a finite 4x4 world_to_camera in normalized scene coordinates")
        view["T"] = torch.tensor(T, device="cuda")
    output = new_output(output)
    save_preview(model, view, output / "render", "cuda", renderer)
    print(f"Saved RGB and alpha: {output}")
