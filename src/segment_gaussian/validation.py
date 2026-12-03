"""Dataset-independent checks of seed projections, supervision, camera use and PLY export."""
from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
import torch

from .io import binary_mask, local_path, new_output, read_image, read_json, sha256, write_image, write_json


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inspect_seed_projections(scene_path, output):
    scene_path = Path(scene_path).resolve()
    scene = read_json(scene_path)
    manifest_path = (scene_path.parent / scene["prepared_manifest"]).resolve()
    manifest = read_json(manifest_path)
    entries = {frame["name"]: frame for frame in manifest["frames"]}
    with np.load(local_path(scene_path.parent, scene["seeds"]), allow_pickle=False) as seeds:
        xyz = seeds["xyz"].copy()
    output = new_output(output)
    tiles, metrics = [], []
    for camera in scene["cameras"]:
        T, K = np.asarray(camera["world_to_camera"]), np.asarray(camera["K"])
        points = xyz @ T[:3, :3].T + T[:3, 3]
        valid = points[:, 2] > 0
        projected = points @ K.T
        xy = np.floor(projected[:, :2] / np.maximum(projected[:, 2:3], 1e-12)).astype(int)
        width, height = camera["width"], camera["height"]
        valid &= (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height)
        entry = entries[camera["name"]]
        fg, bg = (binary_mask(local_path(manifest_path.parent, entry[k]), (height, width)) for k in ("foreground", "background"))
        uv = xy[valid]
        positive, negative = fg[uv[:, 1], uv[:, 0]], bg[uv[:, 1], uv[:, 0]]
        image = read_image(local_path(manifest_path.parent, entry["image"]))
        for (x, y), is_fg, is_bg in zip(uv, positive, negative):
            cv2.circle(image, (int(x), int(y)), 2, (0, 255, 0) if is_fg else ((0, 0, 255) if is_bg else (0, 220, 255)), -1)
        cv2.putText(image, camera["name"] + " sparse seeds", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
        write_image(output / camera["name"], image)
        tiles.append(cv2.resize(image, (320, 240)))
        metrics.append({"name": camera["name"], "foreground": int(positive.sum()), "background": int(negative.sum()),
                        "unknown": int((~positive & ~negative).sum()), "not_visible": int((~valid).sum())})
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    write_image(output / "seed_projection_sheet.png", np.vstack([np.hstack(tiles[i:i+4]) for i in range(0, len(tiles), 4)]))
    write_json(output / "seed_projection_report.json", {"seed_count": len(xyz), "views": metrics,
               "note": "Sparse points for geometric diagnostics, not trained Gaussians"})
    bad = [row["name"] for row in metrics if row["foreground"] < 2]
    require(not bad, f"Registered cameras lack target-seed support: {bad}; inspect seed_projection_sheet.png before training")


def check_supervision(fg, bg, valid=None, full_scene=False):
    require(fg.any() and not (fg & bg).any(), "Invalid supervision")
    if full_scene:
        require(valid is not None and np.array_equal(fg, valid) and not bg.any(),
                "Full-scene supervision must cover every valid pixel with no object background")
    else:
        require(bg.any(), "Object supervision requires known background")


def validate_reconstruction(scene_path, training_directory, inspection_directory,
                            source_directory=None, mask_directory=None, validity_directory=None):
    """Validate arbitrary frame/iteration counts; no jar filenames or trial layout assumptions."""
    scene_path, training, inspection_dir = map(lambda p: Path(p).resolve(),
                                              (scene_path, training_directory, inspection_directory))
    scene, run = read_json(scene_path), read_json(training / "run_report.json")
    manifest_path = (scene_path.parent / scene["prepared_manifest"]).resolve()
    manifest = read_json(manifest_path)
    expected = {camera["name"] for camera in scene["cameras"]}
    require(len(expected) == len(scene["cameras"]), "Duplicate camera names")
    inputs = {frame["name"] for frame in manifest["frames"]}
    require(expected <= inputs, "Unknown training camera")
    require(set(scene["unregistered_images"]) == inputs - expected, "Unregistered images not accounted for")
    counts = run["training_steps_per_view"]
    require(set(counts) == expected and min(counts.values()) > 0, "Every registered camera must actually train")
    require(sum(counts.values()) == run["iterations"], "Training step sum mismatch")
    require(max(counts.values()) - min(counts.values()) <= 1, "Training permutation coverage mismatch")
    checkpoint_path = training / "final.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state, metadata = checkpoint["model_state"], checkpoint["metadata"]
    require(metadata["scene_sha256"] == sha256(scene_path), "Checkpoint/scene hash mismatch")
    require(metadata["iteration"] == run["iterations"], "Checkpoint iteration mismatch")
    require(all(torch.isfinite(value).all().item() for value in state.values()), "Nonfinite checkpoint")
    require(len(state["means"]) == run["final_gaussians"] <= metadata["config"]["max_gaussians"], "Gaussian count mismatch")
    inspection = read_json(inspection_dir / "inspection_report.json")
    require(inspection["scene_sha256"] == sha256(scene_path) and inspection["checkpoint_sha256"] == sha256(checkpoint_path), "Inspection hash mismatch")
    require({row["name"] for row in inspection["metrics"]} == expected and len(inspection["metrics"]) == len(expected), "Inspection does not cover all training cameras")
    require(sha256(Path(manifest["source_calibration"])) == manifest["source_calibration_sha256"], "Calibration changed")
    per_frame = []
    for frame in manifest["frames"]:
        name = frame["name"]
        for directory, filename, key in ((source_directory, frame["source_name"], "source_rgb_sha256"),
                                          (mask_directory, name, "source_mask_sha256"),
                                          (validity_directory, name, "source_validity_sha256")):
            if directory is not None:
                require(sha256(Path(directory) / filename) == frame[key], f"Provenance changed: {name}/{key}")
        shape = (manifest["height"], manifest["width"])
        fg, bg = (binary_mask(local_path(manifest_path.parent, frame[k]), shape) for k in ("foreground", "background"))
        full_scene = manifest.get("reconstruction_mode", "object") == "full_scene"
        valid = binary_mask(local_path(manifest_path.parent, frame["valid"]), shape) if full_scene else None
        check_supervision(fg, bg, valid, full_scene)
        per_frame.append({"name": name, "foreground_pixels": int(fg.sum()), "background_pixels": int(bg.sum()),
                          "training_steps": counts.get(name, 0), "registered": name in expected})
    ply_path = training / "object.ply"
    with ply_path.open("rb") as stream:
        header = []
        while True:
            raw = stream.readline()
            require(bool(raw), "Truncated PLY header")
            line = raw.decode("ascii").strip()
            header.append(line)
            if line == "end_header":
                break
        require("format binary_little_endian 1.0" in header, "Unsupported PLY format")
        fields = [line.split()[-1] for line in header if line.startswith("property float ")]
        count = int(next(line for line in header if line.startswith("element vertex ")).split()[-1])
        ply = np.frombuffer(stream.read(), dtype=[(field, "<f4") for field in fields])
    require(len(ply) == count == len(state["means"]), "PLY vertex count mismatch")
    require(all(np.isfinite(ply[field]).all() for field in fields), "Nonfinite PLY")
    stack = lambda prefix, n: np.stack([ply[f"{prefix}{i}"] for i in range(n)], axis=-1)
    np.testing.assert_array_equal(np.stack([ply[k] for k in ("x", "y", "z")], axis=-1), state["means"].numpy())
    np.testing.assert_array_equal(stack("scale_", 3), state["log_scales"].numpy())
    np.testing.assert_array_equal(ply["opacity"], state["opacity_logits"].numpy())
    np.testing.assert_allclose(stack("rot_", 4), torch.nn.functional.normalize(state["quats"], dim=-1).numpy(), atol=2e-7, rtol=1e-6)
    np.testing.assert_allclose(stack("f_dc_", 3)*.28209479177387814+.5, state["color_logits"].sigmoid().numpy(), atol=1e-7)
    return {"completed": True, "source_frames": len(inputs), "registered_frames": len(expected),
            "trained_frames": len(counts), "inspected_frames": len(inspection["metrics"]),
            "unregistered_frames": sorted(inputs-expected), "gaussians": count,
            "ply_matches_checkpoint": True, "all_parameters_finite": True, "per_frame": per_frame,
            "calibration_sha256": manifest["source_calibration_sha256"],
            "experimental_only": scene.get("experimental_only", True),
            "approved_for_reconstruction": scene.get("approved_for_reconstruction", False)}
