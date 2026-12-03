"""Localize reserved images against an immutable training-only SfM map."""
from __future__ import annotations
from contextlib import closing
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import shutil
import sqlite3

import cv2
import numpy as np

from .geometry import project
from .io import local_path, new_output, read_json, sha256, write_json
from .pipeline import artifact_snapshot, load_pipeline_config
from .pipeline_data import prepare_dataset
from .validation import inspect_seed_projections


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_pairs(votes):
    """Discard ambiguous query features and duplicate assignments to one 3D point."""
    candidates = defaultdict(set)
    for query_index, point_id in votes:
        candidates[int(query_index)].add(int(point_id))
    pairs = [
        (query_index, next(iter(points)))
        for query_index, points in sorted(candidates.items())
        if len(points) == 1
    ]
    counts = Counter(point_id for _, point_id in pairs)
    return [(query_index, point_id) for query_index, point_id in pairs
            if counts[point_id] == 1]


def track_map_points(previous, current, uv, point_ids):
    """Track fixed map-point IDs using forward/backward-checked optical flow."""
    require(
        previous.ndim == current.ndim == 2
        and previous.shape == current.shape
        and previous.dtype == current.dtype == np.uint8,
        "Optical flow requires equally sized uint8 grayscale images",
    )
    uv = np.asarray(uv, dtype=np.float32).reshape(-1, 2)
    point_ids = np.asarray(point_ids, dtype=np.int64).reshape(-1)
    require(len(uv) == len(point_ids), "Point coordinates and IDs differ")
    require(np.isfinite(uv).all(), "Nonfinite tracking coordinates")
    require(len(np.unique(point_ids)) == len(point_ids),
            "Tracking requires unique map-point IDs")
    if not len(uv):
        return uv.copy(), point_ids.copy()

    # COLMAP uses corner-based coordinates; OpenCV flow uses integer pixel centers.
    start = np.ascontiguousarray(uv - 0.5).reshape(-1, 1, 2)
    options = {
        "winSize": (31, 31),
        "maxLevel": 3,
        "criteria": (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01
        ),
    }
    forward, forward_status, _ = cv2.calcOpticalFlowPyrLK(
        previous, current, start, None, **options
    )
    if forward is None or forward_status is None:
        return uv[:0].copy(), point_ids[:0].copy()

    height, width = current.shape
    next_uv = forward.reshape(-1, 2)
    keep = (
        forward_status.ravel().astype(bool)
        & np.isfinite(next_uv).all(axis=1)
        & (next_uv[:, 0] >= 0)
        & (next_uv[:, 0] <= width - 1)
        & (next_uv[:, 1] >= 0)
        & (next_uv[:, 1] <= height - 1)
    )
    indices = np.flatnonzero(keep)
    if not len(indices):
        return uv[:0].copy(), point_ids[:0].copy()

    endpoints = np.ascontiguousarray(forward[indices])
    backward, backward_status, _ = cv2.calcOpticalFlowPyrLK(
        current, previous, endpoints, None, **options
    )
    if backward is None or backward_status is None:
        return uv[:0].copy(), point_ids[:0].copy()

    backward = backward.reshape(-1, 2)
    error = np.linalg.norm(backward - start[indices, 0], axis=1)
    consistent = (
        backward_status.ravel().astype(bool)
        & np.isfinite(backward).all(axis=1)
        & (error <= 1.0)
    )
    indices = indices[consistent]
    return next_uv[indices] + 0.5, point_ids[indices]


def estimate_pose(xyz, uv, K, normalization):
    """Fixed-point PnP; return a camera in the training scene's normalized frame."""
    xyz = np.ascontiguousarray(xyz, dtype=np.float64).reshape(-1, 3)
    uv = np.ascontiguousarray(uv, dtype=np.float64).reshape(-1, 2)
    K = np.asarray(K, dtype=np.float64)
    failure = {"status": "failed", "correspondences": len(xyz)}
    if len(xyz) != len(uv) or len(xyz) < 30:
        return None, {**failure, "reason": "Fewer than 30 unique correspondences"}
    if not (np.isfinite(xyz).all() and np.isfinite(uv).all()):
        return None, {**failure, "reason": "Nonfinite correspondences"}

    cv2.setRNGSeed(42)
    try:
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            xyz, uv, K, None,
            iterationsCount=10000,
            reprojectionError=3.0,
            confidence=0.999,
            flags=cv2.SOLVEPNP_EPNP,
        )
        if not ok or inliers is None:
            return None, {**failure, "reason": "PnP RANSAC failed"}
        indices = inliers.ravel()
        ratio = len(indices) / len(xyz)
        if len(indices) < 30 or ratio < 0.3:
            return None, {
                **failure, "reason": "Insufficient PnP consensus",
                "inliers": len(indices), "inlier_ratio": ratio,
            }
        # Refine this camera only; all 3D points and intrinsics remain fixed.
        rvec, tvec = cv2.solvePnPRefineLM(
            xyz[indices], uv[indices], K, None, rvec, tvec
        )
    except cv2.error as error:
        return None, {**failure, "reason": str(error)}

    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(rvec)[0]
    T[:3, 3] = tvec.ravel()
    if not np.isfinite(T).all():
        return None, {**failure, "reason": "Nonfinite camera pose"}
    projected, depth = project(xyz[indices], T, K)
    errors = np.linalg.norm(projected - uv[indices], axis=1)
    metrics = {
        "correspondences": len(xyz),
        "inliers": len(indices),
        "inlier_ratio": ratio,
        "median_reprojection_px": float(np.median(errors)),
        "p95_reprojection_px": float(np.percentile(errors, 95)),
    }
    if (depth <= 0).any() or metrics["p95_reprojection_px"] > 3.0:
        return None, {
            **metrics, "status": "failed",
            "reason": "Refined pose failed depth or reprojection checks",
        }

    center = np.asarray(normalization["center_in_colmap_world"])
    scale = float(normalization["scale_in_colmap_world"])
    require(np.isfinite(scale) and scale > 0, "Invalid training normalization")
    T[:3, 3] = (T[:3, :3] @ center + T[:3, 3]) / scale
    return T, {**metrics, "status": "localized"}


def database_array(connection, table, image_id, dtype):
    row = connection.execute(
        f"SELECT rows, cols, data FROM {table} WHERE image_id=?",
        (int(image_id),),
    ).fetchone()
    require(row is not None, f"Missing {table} for image {image_id}")
    return np.frombuffer(row[2], dtype=dtype).reshape(row[0], row[1]).copy()


def anchor_tracks(image, points3D, K, T, normalization):
    """Choose one geometrically consistent observation per frozen map point."""
    center = np.asarray(
        normalization["center_in_colmap_world"], dtype=np.float64
    )
    scale = float(normalization["scale_in_colmap_world"])
    K = np.asarray(K, dtype=np.float64)
    T = np.asarray(T, dtype=np.float64)
    best = {}

    for observation in image.points2D:
        if not observation.has_point3D():
            continue

        point_id = int(observation.point3D_id)
        point = points3D[point_id]
        xyz = np.asarray(point.xyz, dtype=np.float64)
        uv = np.asarray(observation.xy, dtype=np.float64).copy()
        if (
            not np.isfinite(xyz).all()
            or not np.isfinite(uv).all()
            or not (point.error <= 3.0)
        ):
            continue

        predicted, depth = project(((xyz - center) / scale)[None], T, K)
        error = float(np.linalg.norm(predicted[0] - uv))
        if depth[0] <= 0 or not np.isfinite(error) or error > 3.0:
            continue

        if point_id not in best or error < best[point_id][0]:
            best[point_id] = (error, uv)

    point_ids = np.asarray(sorted(best), dtype=np.int64)
    uv = np.asarray(
        [best[int(point_id)][1] for point_id in point_ids],
        dtype=np.float32,
    ).reshape(-1, 2)
    return uv, point_ids


def track_pose(previous, current, uv, point_ids, points3D, K, normalization):
    """Track existing map observations and estimate this camera only."""
    uv, point_ids = track_map_points(previous, current, uv, point_ids)
    xyz = np.asarray(
        [points3D[int(point_id)].xyz for point_id in point_ids],
        dtype=np.float64,
    ).reshape(-1, 3)

    T, metrics = estimate_pose(xyz, uv, K, normalization)
    if T is not None:
        center = np.asarray(normalization["center_in_colmap_world"])
        scale = float(normalization["scale_in_colmap_world"])
        projected, depth = project((xyz - center) / scale, T, K)
        consistent = (
            (depth > 0)
            & (np.linalg.norm(projected - uv, axis=1) <= 3.0)
        )
        # Prevent rejected tracks from accumulating across accepted cameras.
        uv, point_ids = uv[consistent], point_ids[consistent]

    return uv, point_ids, T, {
        **metrics,
        "retained_tracks": len(point_ids),
    }


def correspondence_votes(query, training_features):
    """Mutual, ratio-tested COLMAP descriptor matches to existing map observations."""
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    votes = []
    if len(query) < 2:
        return votes
    for descriptors, point_ids in training_features:
        if len(descriptors) < 2:
            continue
        forward = matcher.knnMatch(query, descriptors, k=2)
        reverse = {
            match.queryIdx: match.trainIdx
            for match in matcher.match(descriptors, query)
        }
        for pair in forward:
            if len(pair) != 2:
                continue
            best, second = pair
            if (best.distance < 0.75 * second.distance
                    and best.trainIdx in point_ids
                    and reverse.get(best.trainIdx) == best.queryIdx):
                votes.append((best.queryIdx, point_ids[best.trainIdx]))
    return votes


def localize(split_path, train_run, output, tracking_anchor=None):
    import pycolmap

    require(pycolmap.__version__ == "3.12.6", "Use pycolmap==3.12.6")
    split_path, train_run, output = (
        Path(path).resolve() for path in (split_path, train_run, output)
    )
    require(
        not output.is_relative_to(train_run)
        and not train_run.is_relative_to(output)
        and not output.is_relative_to(split_path.parent),
        "Localization output must be separate from the training run and split",
    )
    split = read_json(split_path)
    state = read_json(train_run / "pipeline_state.json")
    train_names = set(split["partitions"]["train"]["names"])
    evaluation_names = set(split["partitions"]["evaluation"]["names"])
    require(train_names and evaluation_names and not train_names & evaluation_names,
            "Invalid partition")
    reverse_tracking = False
    if tracking_anchor is not None:
        require(tracking_anchor in train_names,
                "Tracking anchor must belong to the training partition")
        forward_tracking = tracking_anchor < min(evaluation_names)
        reverse_tracking = tracking_anchor > max(evaluation_names)
        require(
            forward_tracking or reverse_tracking,
            "Tracking anchor must be before or after the evaluation block",
        )

    # Verify provenance before using inputs; retain hashes to recheck after localization.
    frozen = {}
    for catalog in (
        split["source_inputs_sha256"],
        state["inputs"],
        {str(split_path): sha256(split_path)},
        {str(split_path.parent / name): digest
         for name, digest in split["generated_sha256"].items()},
    ):
        for name, expected in catalog.items():
            require(sha256(Path(name)) == expected, f"Input changed: {name}")
            frozen[str(Path(name).resolve())] = expected
    for stage_name in ("prepare", "sfm"):
        stage = state["stages"][stage_name]
        stage_root = Path(stage["output"])
        require(artifact_snapshot(stage_root) == stage["sha256"],
                f"Stage artifacts changed: {stage_name}")
        for name, digest in stage["sha256"].items():
            frozen[str((stage_root / name).resolve())] = digest

    scene_path = train_run / "sfm" / "scene.json"
    scene = read_json(scene_path)
    require({camera["name"] for camera in scene["cameras"]} == train_names,
            "Training scene differs from the declared partition")
    model = pycolmap.Reconstruction(str(train_run / "sfm" / "selected_model"))
    require({image.name for image in model.images.values()} == train_names,
            "Binary map contains unexpected images")
    registered = set(model.reg_image_ids())
    require({model.images[i].name for i in registered} == train_names,
            "Training map has unregistered inputs")
    for point in model.points3D.values():
        require(all(item.image_id in registered for item in point.track.elements),
                "A training point references an image outside the frozen map")

    training_features = []
    database = train_run / "sfm" / "database.db"
    with closing(sqlite3.connect(
        database.as_uri() + "?mode=ro&immutable=1", uri=True
    )) as connection:
        names = {row[0] for row in connection.execute("SELECT name FROM images")}
        require(names == train_names, "Training feature database has unexpected images")
        for image_id in sorted(registered):
            image = model.images[image_id]
            descriptors = database_array(connection, "descriptors", image_id, np.uint8)
            require(len(descriptors) == len(image.points2D),
                    f"Feature/map index mismatch: {image.name}")
            point_ids = {}
            for index, observation in enumerate(image.points2D):
                if observation.has_point3D():
                    point = model.points3D[observation.point3D_id]
                    if np.isfinite(point.xyz).all() and point.error <= 3.0:
                        point_ids[index] = int(observation.point3D_id)
            training_features.append((descriptors, point_ids))

    output = new_output(output)
    write_json(output / "frozen_inputs.json", frozen)
    config = load_pipeline_config(split["source_config"])
    preparation = dict(config.get("preparation", {}))
    preparation["policy_overrides"] = {
        name: policy
        for name, policy in preparation.get("policy_overrides", {}).items()
        if name in evaluation_names
    }
    evaluation = split["partitions"]["evaluation"]
    manifest_path = prepare_dataset(
        evaluation["images"], evaluation["mask_manifest"], config["calibration"],
        output / "dataset", **preparation,
    )
    manifest = read_json(manifest_path)
    training_manifest = read_json(
        train_run / "dataset" / "prepared" / "manifest.json"
    )
    K = np.asarray(manifest["K"], dtype=np.float64)
    require(np.array_equal(K, np.asarray(training_manifest["K"])),
            "Evaluation and training intrinsics differ")
    require(
        manifest["source_calibration_sha256"]
        == training_manifest["source_calibration_sha256"],
        "Evaluation and training calibration hashes differ",
    )
    require({frame["name"] for frame in manifest["frames"]} == evaluation_names,
            "Prepared evaluation images differ from the partition")

    # This database contains evaluation features only. No mapping is invoked.
    query_database = output / "features.db"
    reader = pycolmap.ImageReaderOptions()
    reader.camera_params = ",".join(
        str(value) for value in (K[0, 0], K[1, 1], K[0, 2], K[1, 2])
    )
    extraction = pycolmap.SiftExtractionOptions()
    extraction.num_threads = config.get("sfm", {}).get("threads", 8)
    settings = config.get("sfm", {}).get("settings", {})
    for name in ("peak_threshold", "max_num_features", "domain_size_pooling"):
        if name in settings:
            setattr(extraction, name, settings[name])
    pycolmap.extract_features(
        database_path=str(query_database),
        image_path=str(manifest_path.parent / "images"),
        camera_mode=pycolmap.CameraMode.SINGLE,
        camera_model="PINHOLE",
        reader_options=reader,
        sift_options=extraction,
        device=pycolmap.Device.cpu,
    )

    results, cameras = [], []

    if tracking_anchor is not None:
        anchor = next(
            image for image in model.images.values()
            if image.name == tracking_anchor
        )
        anchor_camera = next(
            camera for camera in scene["cameras"]
            if camera["name"] == tracking_anchor
        )
        tracked_uv, tracked_ids = anchor_tracks(
            anchor, model.points3D, K,
            anchor_camera["world_to_camera"], scene["normalization"],
        )
        require(len(tracked_ids) >= 30,
                "Tracking anchor has fewer than 30 usable map observations")

        previous_gray = cv2.imread(
            str(train_run / "dataset/prepared/images" / tracking_anchor),
            cv2.IMREAD_GRAYSCALE,
        )
        require(previous_gray is not None, "Cannot read tracking anchor")

    with sqlite3.connect(query_database.as_uri() + "?mode=ro", uri=True) as connection:
        queries = connection.execute(
            "SELECT image_id, name FROM images ORDER BY name"
        ).fetchall()
        require({name for _, name in queries} == evaluation_names,
                "Evaluation feature database has unexpected images")
        if reverse_tracking:
            queries.reverse()
    
        for image_id, name in queries:
            if tracking_anchor is None:
                query = database_array(
                    connection, "descriptors", image_id, np.uint8
                )
                keypoints = database_array(
                    connection, "keypoints", image_id, np.float32
                )
                pairs = unique_pairs(
                    correspondence_votes(query, training_features)
                )
                xyz = np.asarray(
                    [model.points3D[point_id].xyz for _, point_id in pairs]
                ).reshape(-1, 3)
                uv = np.asarray(
                    [keypoints[index, :2] for index, _ in pairs]
                ).reshape(-1, 2)
                T, metrics = estimate_pose(
                    xyz, uv, K, scene["normalization"]
                )
            else:
                current_gray = cv2.imread(
                    str(manifest_path.parent / "images" / name),
                    cv2.IMREAD_GRAYSCALE,
                )
                require(current_gray is not None,
                        f"Cannot read evaluation image: {name}")
                tracked_uv, tracked_ids, T, metrics = track_pose(
                    previous_gray, current_gray,
                    tracked_uv, tracked_ids,
                    model.points3D, K, scene["normalization"],
                )
                previous_gray = current_gray

            results.append({"name": name, **metrics})
            print(f"  {metrics}", flush=True)
            if T is not None:
                cameras.append({
                    "name": name, "world_to_camera": T.tolist(), "K": K.tolist(),
                    "width": manifest["width"], "height": manifest["height"],
                })

    for name, expected in frozen.items():
        require(sha256(Path(name)) == expected, f"Frozen input changed: {name}")

    report = {
        "schema_version": 1,
        "protocol": (
            "Sequential optical flow of frozen training-map points; fixed-map PnP"
            if tracking_anchor is not None
            else "Independent descriptor matching; fixed-map PnP"
        ),
        "evaluation_dependency": (
            "ordered_query_sequence"
            if tracking_anchor is not None else "independent_query"
        ),
        "tracking_anchor": tracking_anchor,
        "tracking_direction": (
            ("backward" if reverse_tracking else "forward")
            if tracking_anchor is not None else None
        ),
        "tracking_forward_backward_px": (
            1.0 if tracking_anchor is not None else None
        ),
        "localization_code_sha256": sha256(Path(__file__)),
        "development_evaluation_only": True,
        "training_scene_sha256": sha256(scene_path),
        "training_map_unchanged": True,
        "descriptor_ratio": 0.75 if tracking_anchor is None else None,
        "minimum_inliers": 30,
        "minimum_inlier_ratio": 0.3,
        "maximum_p95_reprojection_px": 3.0,
        "results": results,
        "localized_count": len(cameras),
        "evaluation_count": len(evaluation_names),
    }
    if cameras:
        shutil.copyfile(
            local_path(scene_path.parent, scene["seeds"]), output / "seeds.npz"
        )
        evaluation_scene = {
            **scene,
            "prepared_manifest": "dataset/prepared/manifest.json",
            "seeds": "seeds.npz",
            "cameras": cameras,
            "registered_count": len(cameras),
            "input_count": len(evaluation_names),
            "unregistered_images": sorted(
                evaluation_names - {camera["name"] for camera in cameras}
            ),
            "evaluation_only": True,
            "training_scene_sha256": report["training_scene_sha256"],
        }
        write_json(output / "scene.json", evaluation_scene)

    write_json(output / "localization_report.json", report)
    print(f"Localized: {len(cameras)}/{len(evaluation_names)}")
    print("Frozen training inputs and map: unchanged")
    if cameras:
        inspect_seed_projections(output / "scene.json", output / "seed_diagnostics")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracking-anchor", type=str)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--train-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    
    localize(
        args.split, args.train_run, args.output,
        tracking_anchor=args.tracking_anchor,
    )


if __name__ == "__main__":
    main()