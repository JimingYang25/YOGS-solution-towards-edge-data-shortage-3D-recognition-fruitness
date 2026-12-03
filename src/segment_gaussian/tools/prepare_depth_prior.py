"""Training-only relative inverse-depth alignment and diagnostics; no mask admission."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from ..io import local_path, new_output, read_image, read_json, sha256, write_image, write_json


def fit_inverse_depth(relative, camera_z):
    """Robust positive affine fit: 1 / camera_z = a * relative + b."""
    x, z = np.asarray(relative, np.float64), np.asarray(camera_z, np.float64)
    if x.ndim != 1 or x.shape != z.shape or len(x) < 8 or not np.isfinite(x).all() or not np.isfinite(z).all() or (z <= 0).any():
        raise ValueError("At least eight finite positive depth samples are required")
    spread = np.ptp(x)
    if spread <= 1e-8:
        raise ValueError("Relative prediction is constant")
    # Normalize x for stable least squares; random pairs are deterministic.
    center, scale = np.median(x), spread
    u, y = (x - center) / scale, 1 / z
    rng = np.random.default_rng(42)
    pairs = rng.integers(len(x), size=(1024, 2))
    best = None
    threshold = .03 * np.median(y)
    for i, j in pairs:
        if abs(u[j] - u[i]) < .05:
            continue
        a = (y[j] - y[i]) / (u[j] - u[i]); b = y[i] - a * u[i]
        if a <= 0:
            continue
        residual = np.abs(a * u + b - y)
        good = residual <= threshold
        score = (int(good.sum()), -float(np.median(residual)))
        if best is None or score > best[0]:
            best = score, good
    if best is None or best[1].sum() < 8:
        raise ValueError("No positive affine alignment with eight inliers")
    good = best[1]
    for _ in range(3):
        a, b = np.linalg.lstsq(np.column_stack((u[good], np.ones(good.sum()))), y[good], rcond=None)[0]
        next_good = np.abs(a * u + b - y) <= threshold
        if next_good.sum() < 8:
            break
        good = next_good
    if a <= 0 or not np.isfinite([a, b]).all():
        raise ValueError("Alignment has nonpositive slope")
    return float(a / scale), float(b - a * center / scale), good


def alignment_metrics(relative, z):
    a, b, inliers = fit_inverse_depth(relative, z)
    pred = a * relative + b
    error = np.abs(1 / np.maximum(pred, 1e-8) - z) / z
    cv = np.full(len(z), np.inf)
    for fold in range(5):
        held = np.arange(len(z)) % 5 == fold
        try:
            ca, cb, _ = fit_inverse_depth(relative[~held], z[~held])
            inv = ca * relative[held] + cb
            cv[held] = np.where(inv > 0, np.abs(1 / np.maximum(inv, 1e-8) - z[held]) / z[held], np.inf)
        except ValueError:
            pass
    correlation = float(spearmanr(relative, 1 / z).statistic)
    cv_median, cv_p90 = float(np.median(cv)), float(np.percentile(cv, 90))
    accepted = (len(z) >= 12 and inliers.mean() >= .6 and np.isfinite(correlation)
                and correlation >= .4 and cv_median <= .1 and cv_p90 <= .2)
    return a, b, {"accepted": bool(accepted), "samples": len(z), "inlier_fraction": float(inliers.mean()),
                  "inverse_depth_spearman": correlation if np.isfinite(correlation) else None,
                  "fit_relative_z_median": float(np.median(error)),
                  "cv_relative_z_median": cv_median if np.isfinite(cv_median) else None,
                  "cv_relative_z_p90": cv_p90 if np.isfinite(cv_p90) else None,
                  "camera_z_p05_p95": np.percentile(z, [5, 95]).tolist()}


def prepare(scene_path, sparse_path, source, weights, output):
    import torch
    import pycolmap
    sys.path.insert(0, str(Path(source).resolve()))
    from depth_anything_v2.dpt import DepthAnythingV2
    from ..training import load_training_views

    scene_path = Path(scene_path).resolve(); scene, views = load_training_views(scene_path, "cpu")
    output = new_output(Path(output))
    manifest_path = (scene_path.parent / scene["prepared_manifest"]).resolve()
    manifest = read_json(manifest_path); entries = {f["name"]: f for f in manifest["frames"]}
    seeds_path = scene_path.parent / scene["seeds"]
    seeds = np.load(seeds_path)["xyz"]
    center = np.array(scene["normalization"]["center_in_colmap_world"])
    scale = scene["normalization"]["scale_in_colmap_world"]
    model3d = pycolmap.Reconstruction(str(sparse_path))
    points = list(model3d.points3D.values()); xyz = np.array([p.xyz for p in points])
    distances, matches = cKDTree(xyz).query(seeds * scale + center)
    if distances.max() > 1e-5:
        raise ValueError("Seeds do not match the supplied sparse model")
    # PyCOLMAP Point3D has no id on some releases; map ids in the same iteration order.
    point_ids = list(model3d.points3D.keys())
    selected_ids = {point_ids[i] for i in matches}
    estimator = DepthAnythingV2(encoder="vits", features=64, out_channels=[48, 96, 192, 384])
    estimator.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    estimator = estimator.cuda().eval()
    rows, panels = [], []
    files = [scene_path, seeds_path, manifest_path, Path(weights), Path(source) / "source_provenance.json", Path(__file__)]
    image_by_name = {im.name: im for im in model3d.images.values()}
    for view in views:
        entry = entries[view["name"]]; rgb_path = local_path(manifest_path.parent, entry["image"])
        rgb = read_image(rgb_path); foreground = view["foreground"].numpy()
        files.extend(local_path(manifest_path.parent, entry[key]) for key in ("image", "foreground", "background", "mask", "valid"))
        with torch.no_grad():
            relative = estimator.infer_image(rgb)
            flipped = estimator.infer_image(np.ascontiguousarray(rgb[:, ::-1]))[:, ::-1].copy()
        if not np.isfinite(relative).all() or not np.isfinite(flipped).all():
            raise ValueError("Estimator produced nonfinite depth")
        uv, depths = [], []
        T = np.array(view["world_to_camera"])
        for obs in image_by_name[view["name"]].points2D:
            if not obs.has_point3D() or obs.point3D_id not in selected_ids:
                continue
            point = model3d.points3D[obs.point3D_id]
            p = (np.asarray(point.xyz) - center) / scale
            camera = T[:3, :3] @ p + T[:3, 3]
            x, y = np.floor(obs.xy).astype(int)
            if 0 <= x < rgb.shape[1] and 0 <= y < rgb.shape[0] and foreground[y, x] and camera[2] > 0 and point.error <= 3:
                uv.append((x, y)); depths.append(camera[2])
        uv = np.array(uv, dtype=int).reshape(-1, 2); z = np.array(depths)
        record = {"name": view["name"], "accepted": False, "samples": len(z)}
        aligned = np.zeros(relative.shape, np.float32); confidence = aligned.copy()
        try:
            a, b, stats = alignment_metrics(relative[uv[:, 1], uv[:, 0]], z)
            record.update(stats); record.update(a=a, b=b)
            inverse = a * relative + b
            aligned = np.where(inverse > 1e-8, 1 / np.maximum(inverse, 1e-8), 0).astype(np.float32)
            # Align flip prediction independently to the same TRAIN samples; discrepancy is a heuristic, not calibrated uncertainty.
            fa, fb, _ = fit_inverse_depth(flipped[uv[:, 1], uv[:, 0]], z)
            flip_inverse = fa * flipped + fb
            disagreement = np.abs(inverse - flip_inverse) / np.maximum(np.abs(inverse), 1e-6)
            seed_pixels = np.ones(relative.shape, np.uint8); seed_pixels[uv[:, 1], uv[:, 0]] = 0
            distance = cv2.distanceTransform(seed_pixels, cv2.DIST_L2, 5)
            glare = rgb.max(2) >= 242
            confidence = (foreground * np.exp(-.5 * (distance / 24) ** 2)
                          * np.exp(-.5 * (disagreement / .05) ** 2) * np.where(glare, .25, 1.)).astype(np.float32)
            confidence[(distance > 48) | (inverse <= 1e-8)] = 0
            if not record["accepted"]:
                confidence[:] = 0
            record["weighted_pixels"] = int((confidence > .1).sum())
            record["flip_inverse_disagreement_median_fg"] = float(np.median(disagreement[foreground]))
        except ValueError as exc:
            record["rejection"] = str(exc)
        np.savez_compressed(output / (Path(view["name"]).stem + ".npz"), relative=relative, flipped=flipped,
                            depth=aligned, confidence=confidence, uv=uv, sparse_z=z)
        lo, hi = np.percentile(relative[foreground], [2, 98]); normalized = np.clip((relative - lo) / max(hi - lo, 1e-8), 0, 1)
        color = cv2.applyColorMap((255 * normalized).astype(np.uint8), cv2.COLORMAP_TURBO)
        color[~foreground] = color[~foreground] // 4
        for x, y in uv:
            cv2.circle(color, (int(x), int(y)), 2, (255, 255, 255), -1)
        conf = cv2.applyColorMap((confidence * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
        panel = np.hstack((rgb, color, conf))
        cv2.rectangle(panel, (0, 0), (panel.shape[1], 28), (0, 0, 0), -1)
        cv2.putText(panel, f"{view['name']} RGB | relative inverse depth + TRAIN tracks | confidence; admitted={record['accepted']}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
        write_image(output / view["name"], panel); panels.append(cv2.resize(panel, (960, 240)))
        rows.append(record); print(record, flush=True)
    write_image(output / "training_depth_diagnostics.png", np.vstack(panels))
    report = {"protocol": "training_only_relative_inverse_depth_v1", "scene": str(scene_path), "scene_sha256": sha256(scene_path),
              "weights_sha256": sha256(weights), "rows": rows, "accepted_views": sum(r["accepted"] for r in rows),
              "reserved_images_inferred": False, "metric_depth": False,
              "gates": {"minimum_samples": 12, "minimum_inlier_fraction": .6, "minimum_spearman": .4, "cv_median_relative_z_max": .1, "cv_p90_relative_z_max": .2},
              "limits": "Experimental gates; sparse-point CV is within training views; all-RGB SfM geometry. Flip/glare/distance weights are heuristics, not physical uncertainty.",
              "input_sha256": {str(p): sha256(p) for p in files}}
    write_json(output / "report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "sparse", "source", "weights", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.scene, args.sparse, args.source, args.weights, args.output)


if __name__ == "__main__":
    main()
