"""Offline full-image SfM. Background helps localization but is not an object map."""
from __future__ import annotations

import os
from contextlib import closing
from pathlib import Path

import numpy as np

from .geometry import normalize_scene, sample_labels, silhouette_consistent
from .io import binary_mask, local_path, new_output, read_json, write_json


def export_scene(reconstruction, manifest_path: Path, output: Path, min_seeds=32,
                 max_reprojection_error=3.0, min_mask_agreement=0.9):
    """Select tracked object points, normalize a shared frame, export plain arrays."""
    manifest_path = Path(manifest_path).resolve()
    data_root = manifest_path.parent
    manifest = read_json(manifest_path)
    entries = {frame["name"]: frame for frame in manifest["frames"]}
    shape = (manifest["height"], manifest["width"])
    regions, cameras = {}, []
    for image_id in sorted(reconstruction.reg_image_ids()):
        image = reconstruction.images[image_id]
        if image.name not in entries:
            raise ValueError(f"Registered image is not in the prepared manifest: {image.name}")
        entry = entries[image.name]
        regions[image.name] = tuple(binary_mask(local_path(data_root, entry[key]), shape)
                                    for key in ("foreground", "background"))
        T = np.eye(4)
        T[:3] = image.cam_from_world().matrix()
        cameras.append({"name": image.name, "image_id": int(image_id),
                        "world_to_camera": T.tolist(),
                        "K": reconstruction.cameras[image.camera_id].calibration_matrix().tolist(),
                        "width": manifest["width"], "height": manifest["height"]})

    positions, colors = [], []
    for point in reconstruction.points3D.values():
        if not np.isfinite(point.xyz).all() or point.error > max_reprojection_error:
            continue
        positive = negative = 0
        for observation in point.track.elements:
            image = reconstruction.images[observation.image_id]
            if image.name not in regions:
                continue
            xy = image.point2D(observation.point2D_idx).xy
            label = sample_labels(np.asarray(xy)[None], *regions[image.name])[0]
            positive += int(label == 1)
            negative += int(label == -1)
        # Unknown pixels do not become negative votes.
        if positive >= 2 and positive / max(positive + negative, 1) >= min_mask_agreement:
            positions.append(point.xyz)
            colors.append(point.color)
    xyz = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    rgb = np.asarray(colors, dtype=np.float32).reshape(-1, 3) / 255.0
    if len(xyz):
        keep = silhouette_consistent(xyz, cameras, regions)
        xyz, rgb = xyz[keep], rgb[keep]
    if len(xyz) < min_seeds:
        raise RuntimeError(
            f"Only {len(xyz)} consistent object seeds; need {min_seeds}. "
            "Full-image camera tracking may still work, but object initialization did not. "
            "Inspect masks, texture, parallax and focus; no random geometry fallback is used.")
    xyz, cameras, normalization = normalize_scene(xyz, cameras)
    np.savez_compressed(output / "seeds.npz", xyz=xyz, rgb=rgb)
    scene = {"schema_version": 1,
             "prepared_manifest": os.path.relpath(manifest_path, output).replace(os.sep, "/"),
             "seeds": "seeds.npz", "normalization": normalization,
             "camera_convention": "world_to_camera; x right, y down, z forward",
             "registered_count": len(cameras), "input_count": len(entries),
             "seed_count": len(xyz), "cameras": cameras,
             "unregistered_images": sorted(set(entries) - {c["name"] for c in cameras})}
    write_json(output / "scene.json", scene)
    print(f"Exported {len(cameras)} cameras and {len(xyz)} object seeds: {output / 'scene.json'}")
    return output / "scene.json"


def run_sfm(prepared: Path, output: Path, min_registered_fraction=0.7, min_seeds=32,
            threads=8, settings=None, registration_retry=None):
    """Pinned to pycolmap 3.12.6; CPU wheels work independently of CUDA training."""
    import pycolmap

    if pycolmap.__version__ != "3.12.6":
        raise RuntimeError("Use pycolmap==3.12.6 for this explicit API implementation")
    if not 0 < min_registered_fraction <= 1 or threads < 1 or min_seeds < 2:
        raise ValueError("Invalid SfM limits")
    retry = dict(registration_retry or {})
    retry_keys = {"min_num_inliers", "min_inlier_ratio", "max_error"}
    if registration_retry is not None and (set(retry) != retry_keys or
            not isinstance(retry["min_num_inliers"], int) or retry["min_num_inliers"] < 6 or
            not 0 < retry["min_inlier_ratio"] <= 1 or
            not np.isfinite(retry["max_error"]) or retry["max_error"] <= 0):
        raise ValueError("registration_retry requires min_num_inliers>=6, min_inlier_ratio in (0,1], and positive max_error")
    prepared = Path(prepared).resolve()
    manifest_path = prepared / "manifest.json"
    manifest = read_json(manifest_path)
    K = np.asarray(manifest["K"])
    output = new_output(output)
    database = output / "database.db"
    reader = pycolmap.ImageReaderOptions()
    reader.camera_params = ",".join(str(x) for x in (K[0, 0], K[1, 1], K[0, 2], K[1, 2]))
    settings = dict(settings or {})
    allowed = {"peak_threshold", "max_num_features", "domain_size_pooling", "guided_matching",
               "init_min_num_inliers", "init_min_tri_angle", "abs_pose_min_num_inliers",
               "abs_pose_min_inlier_ratio", "abs_pose_max_error", "max_reg_trials",
               "local_ba_min_tri_angle", "ignore_two_view_tracks", "max_transitivity",
               "complete_max_transitivity", "re_max_trials", "multiple_models"}
    if set(settings) - allowed:
        raise ValueError(f"Unknown SfM settings: {sorted(set(settings) - allowed)}")
    extraction = pycolmap.SiftExtractionOptions()
    extraction.num_threads = threads
    for key in ("peak_threshold", "max_num_features", "domain_size_pooling"):
        if key in settings:
            setattr(extraction, key, settings[key])
    matching = pycolmap.SiftMatchingOptions()
    matching.num_threads = threads
    if "guided_matching" in settings:
        matching.guided_matching = settings["guided_matching"]
    print("Extracting full-image features (no object mask passed to SfM).")
    pycolmap.extract_features(database_path=str(database), image_path=str(prepared / "images"),
                              camera_mode=pycolmap.CameraMode.SINGLE, camera_model="PINHOLE",
                              reader_options=reader, sift_options=extraction, device=pycolmap.Device.cpu)
    # COLMAP 3.12's CPU matcher aborts natively when all feature counts are zero.
    # Reject unusable input explicitly before entering that native code.
    import sqlite3
    with closing(sqlite3.connect(database)) as connection:
        usable = connection.execute("SELECT COUNT(*) FROM keypoints WHERE rows >= 4").fetchone()[0]
    if usable < 2:
        raise RuntimeError("Fewer than two images contain usable full-image features; SfM cannot initialize")
    pycolmap.match_exhaustive(database_path=str(database), sift_options=matching,
                              device=pycolmap.Device.cpu)
    options = pycolmap.IncrementalPipelineOptions()
    options.num_threads = threads
    options.ba_refine_focal_length = False
    options.ba_refine_principal_point = False
    options.ba_refine_extra_params = False
    options.mapper.abs_pose_refine_focal_length = False
    options.mapper.abs_pose_refine_extra_params = False
    options.extract_colors = True
    for key in ("init_min_num_inliers", "init_min_tri_angle", "abs_pose_min_num_inliers",
                "abs_pose_min_inlier_ratio", "abs_pose_max_error", "max_reg_trials", "local_ba_min_tri_angle"):
        if key in settings:
            setattr(options.mapper, key, settings[key])
    for key in ("ignore_two_view_tracks", "max_transitivity", "complete_max_transitivity", "re_max_trials"):
        if key in settings:
            setattr(options.triangulation, key, settings[key])
    if "multiple_models" in settings:
        options.multiple_models = settings["multiple_models"]
    write_json(output / "effective_options.json", {"extraction": extraction.summary(),
               "matching": matching.summary(), "mapping": options.summary(),
               "calibration_sha256": manifest["source_calibration_sha256"]})
    sparse = output / "sparse"
    sparse.mkdir()
    maps = pycolmap.incremental_mapping(database_path=str(database),
                                        image_path=str(prepared / "images"),
                                        output_path=str(sparse), options=options)
    if not maps:
        raise RuntimeError("SfM could not initialize. Check overlap, parallax and image sharpness.")
    selected_id, reconstruction = max(maps.items(), key=lambda pair: pair[1].num_reg_images())
    retry_report = None
    if retry and reconstruction.num_reg_images() < len(manifest["frames"]):
        initial_path = output / "initial_model"
        initial_path.mkdir()
        reconstruction.write(str(initial_path))
        before_names = {reconstruction.images[i].name for i in reconstruction.reg_image_ids()}
        before_poses = {reconstruction.images[i].name: reconstruction.images[i].cam_from_world().matrix().copy()
                        for i in reconstruction.reg_image_ids()}
        options.multiple_models = False
        options.fix_existing_frames = True
        for key, value in retry.items():
            setattr(options.mapper, "abs_pose_" + key, value)
        write_json(output / "registration_retry_options.json", {"options": options.summary(),
                   "fixed_existing_cameras": sorted(before_names), "settings": retry})
        recovered = pycolmap.incremental_mapping(database_path=str(database),
                    image_path=str(prepared / "images"), output_path=str(output / "registration_retry"),
                    options=options, input_path=str(initial_path))
        if recovered:
            candidate = max(recovered.values(), key=lambda model: model.num_reg_images())
            after_names = {candidate.images[i].name for i in candidate.reg_image_ids()}
            if before_names <= after_names and len(after_names) > len(before_names):
                # Incremental mapping normalizes the entire world frame even when
                # existing cameras are fixed. Undo only that shared similarity.
                alignment = pycolmap.align_reconstructions_via_proj_centers(candidate, reconstruction, 1e-5)
                if alignment is None:
                    raise RuntimeError("Registration retry cannot align its fixed-camera coordinate frame")
                candidate.transform(alignment)
                for i in candidate.reg_image_ids():
                    image = candidate.images[i]
                    if image.name in before_poses and not np.allclose(
                            image.cam_from_world().matrix(), before_poses[image.name], atol=1e-10, rtol=0):
                        raise RuntimeError("Registration retry changed an existing fixed camera")
                reconstruction = candidate
        after_names = {reconstruction.images[i].name for i in reconstruction.reg_image_ids()}
        retry_report = {"registered_before": len(before_names), "registered_after": len(after_names),
                        "recovered_images": sorted(after_names-before_names), "existing_cameras_fixed": True}
    fraction = reconstruction.num_reg_images() / len(manifest["frames"])
    selected_path = output / "selected_model"
    selected_path.mkdir()
    reconstruction.write(str(selected_path))
    errors = [float(point.error) for point in reconstruction.points3D.values() if np.isfinite(point.error)]
    geometry = []
    for image_id in reconstruction.reg_image_ids():
        image = reconstruction.images[image_id]
        if not np.allclose(reconstruction.cameras[image.camera_id].calibration_matrix(), K, atol=1e-10, rtol=0):
            raise RuntimeError("SfM changed the fixed calibrated intrinsics")
        T = image.cam_from_world().matrix()
        residuals, negative_depth = [], 0
        for point in image.points2D:
            if not point.has_point3D():
                continue
            camera_point = T[:, :3] @ reconstruction.points3D[point.point3D_id].xyz + T[:, 3]
            if camera_point[2] <= 0:
                negative_depth += 1
                continue
            uvw = K @ camera_point
            residuals.append(float(np.linalg.norm(uvw[:2]/uvw[2] - point.xy)))
        geometry.append({"name": image.name, "observations": len(residuals), "negative_depth": negative_depth,
                         "median_reprojection_px": float(np.median(residuals)) if residuals else None,
                         "p95_reprojection_px": float(np.percentile(residuals, 95)) if residuals else None})
    write_json(output / "sfm_report.json", {"pycolmap": pycolmap.__version__,
                  "registration_retry": retry_report, "per_image_geometry": geometry,
                 "saved_model": "selected_model", "sparse_points": reconstruction.num_points3D(),
                 "median_point_reprojection_error_px": float(np.median(errors)) if errors else None,
                "selected_model": str(selected_id), "registered_fraction": fraction,
                "registered_images": reconstruction.num_reg_images(),
                "input_images": len(manifest["frames"]),
                "fixed_intrinsics": True, "tracking_uses_object_masks": False})
    if fraction < min_registered_fraction:
        raise RuntimeError(f"Largest SfM model registers only {fraction:.0%} of views. "
                           "Inspect sparse/ and sfm_report.json; do not train silently on a small fragment.")
    return export_scene(reconstruction, manifest_path, output, min_seeds=min_seeds)
