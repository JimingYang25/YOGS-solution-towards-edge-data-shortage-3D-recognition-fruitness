"""YOLO-only target association experiment; outputs are never approved training masks.

cache: one YOLO pass, masked backbone descriptors + ORB evidence per candidate.
associate: choose a reference once; rank candidates with no class restriction.
No extra learned model, automatic memory updates, or fabricated missing masks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

LAYERS = (4, 6, 8)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_image(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return image


def save_png(path, image):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"Cannot encode {path}")
    encoded.tofile(path)


def unit(vector):
    vector = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(vector).all() or norm < 1e-8:
        raise ValueError("Invalid/empty appearance descriptor")
    return vector / norm


def letterbox_mask(mask, input_hw):
    """Mirror centered Ultralytics LetterBox, using observed inference tensor H,W.

    Project a mask, not RGB: nearest-neighbor resizing and zero padding are required.
    Both rect=True and square inference are supported; no square-grid assumption.
    """
    height, width = mask.shape
    target_h, target_w = input_hw
    scale = min(target_h / height, target_w / width)
    new_w, new_h = max(1, round(width * scale)), max(1, round(height * scale))
    left = round((target_w - new_w) / 2 - 0.1)
    top = round((target_h - new_h) / 2 - 0.1)
    if min(left, top) < 0:
        raise ValueError("Invalid observed preprocessing geometry")
    canvas = np.zeros((target_h, target_w), dtype=np.float32)
    canvas[top:top + new_h, left:left + new_w] = cv2.resize(
        mask.astype(np.float32), (new_w, new_h), interpolation=cv2.INTER_NEAREST
    )
    return canvas


def interior(mask):
    eroded = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    return eroded if eroded.sum() >= 16 else mask


def appearance(mask, maps, input_hw):
    projected = letterbox_mask(interior(mask), input_hw)
    vectors = []
    for feature in maps:
        weights = cv2.resize(projected, (feature.shape[2], feature.shape[1]), interpolation=cv2.INTER_AREA)
        if weights.sum() < 1e-6:
            raise ValueError("Mask vanished at feature-map resolution")
        pooled = (feature * weights[None]).sum(axis=(1, 2)) / weights.sum()
        vectors.append(unit(pooled))
    return unit(np.concatenate(vectors))


def local_features(image, mask, orb):
    keypoints, descriptors = orb.detectAndCompute(
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), interior(mask).astype(np.uint8) * 255
    )
    if descriptors is None:
        return np.empty((0, 2), np.float32), np.empty((0, 32), np.uint8)
    # ORB's mask restricts centers only. Keep the entire rotated descriptor
    # patch inside the mask, including scale-dependent octave support.
    padded = np.pad(mask.astype(np.uint8), 1)
    distances = cv2.distanceTransform(padded, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    keep = []
    for index, point in enumerate(keypoints):
        x, y = round(point.pt[0]), round(point.pt[1])
        radius = point.size * np.sqrt(2) / 2 + 2
        if 0 <= x < mask.shape[1] and 0 <= y < mask.shape[0] and distances[y, x] > radius:
            keep.append(index)
    return (np.array([keypoints[i].pt for i in keep], np.float32).reshape(-1, 2),
            descriptors[keep])


def select_reference_evidence(evidence, min_similarity, min_inliers, min_fraction):
    supported = [row for row in evidence if row["similarity"] >= min_similarity
                 and row["inliers"] >= min_inliers and row["inlier_fraction"] >= min_fraction]
    return max(supported or evidence, key=lambda row: row["similarity"])


def geometry(a_xy, a_desc, b_xy, b_desc):
    """Mutual ratio-tested ORB correspondences with a robust homography check.

    A homography accommodates perspective on textured label patches. This is
    supporting 2D evidence, NOT calibrated multiview or rigid-3D proof. Curved
    surfaces and strong viewpoint changes can remain unresolved. Require at
    least eight mutual matches before fitting to avoid a four-point free pass.
    """
    if min(len(a_desc), len(b_desc)) < 8:
        return {"matches": 0, "inliers": 0, "inlier_fraction": 0.0}
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    def good_pairs(first, second):
        return {(pair[0].queryIdx, pair[0].trainIdx)
                for pair in matcher.knnMatch(first, second, k=2)
                if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance}

    forward = good_pairs(a_desc, b_desc)
    reverse = good_pairs(b_desc, a_desc)
    pairs = sorted((i, j) for i, j in forward if (j, i) in reverse)
    inliers = 0
    if len(pairs) >= 8:
        src = np.array([a_xy[i] for i, _ in pairs], np.float32)
        dst = np.array([b_xy[j] for _, j in pairs], np.float32)
        cv2.setRNGSeed(0)
        transform, flags = cv2.findHomography(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=2000, confidence=0.99
        )
        if transform is not None and flags is not None and np.isfinite(transform).all():
            inliers = int(flags.sum())
    return {"matches": len(pairs), "inliers": inliers,
            "inlier_fraction": inliers / max(len(pairs), 1)}


def mask_iou(a, b):
    return float(np.logical_and(a, b).sum() / max(np.logical_or(a, b).sum(), 1))


def choose(ranked, masks, min_similarity, min_margin, min_inliers, min_fraction):
    """Abstain unless the best appearance match also has independent local evidence.

    High-IoU duplicates do not count as different identities for the margin. Their
    boundaries remain unresolved and flagged; one original mask is retained, never unioned.
    """
    if not ranked:
        return None, "no_candidates", None, False
    best = ranked[0]
    rivals = [row for row in ranked[1:] if mask_iou(masks[best["index"]], masks[row["index"]]) < 0.65]
    duplicate = len(rivals) != len(ranked) - 1
    margin = best["similarity"] - rivals[0]["similarity"] if rivals else None
    if best["similarity"] < min_similarity:
        return None, "low_appearance_similarity", margin, duplicate
    if margin is not None and margin < min_margin:
        return None, "ambiguous_identity", margin, duplicate
    if best["inliers"] < min_inliers or best["inlier_fraction"] < min_fraction:
        return None, "insufficient_local_evidence", margin, duplicate
    return best["index"], "proposal_needs_review", margin, duplicate


def overlay(image, mask, text):
    preview = image.copy()
    if mask is not None:
        preview[mask] = (0.65 * preview[mask] + 0.35 * np.array([0, 200, 255])).astype(np.uint8)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(preview, contours, -1, (0, 255, 255), 1)
    cv2.rectangle(preview, (0, 0), (preview.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(preview, text, (5, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (255, 255, 255), 1)
    return preview


def cache(args):
    import torch
    import ultralytics
    from ultralytics import YOLO

    paths = sorted(path for path in args.images.resolve().iterdir()
                   if path.suffix.lower() in {".png", ".jpg", ".jpeg"} and path.is_file())
    if not paths or len({p.stem.casefold() for p in paths}) != len(paths):
        raise ValueError("Require source images with unique filename stems")
    if not args.model.is_file():
        raise FileNotFoundError(f"Existing checkpoint required: {args.model}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; use the existing slam_gau environment")
    model = YOLO(str(args.model.resolve()))
    if model.task != "segment":
        raise ValueError("Require a YOLO segmentation checkpoint")
    parameter_count = sum(p.numel() for p in model.model.parameters())
    blocks = model.model.model
    if [type(blocks[i]).__name__ for i in LAYERS] != ["C3k2"] * 3:
        raise ValueError("Feature taps are verified only for the current YOLO11 architecture")
    # Fuse before attaching hooks; fusion can replace modules used in inference.
    model.fuse(verbose=False)
    captured = {}

    def capture_shape(module, inputs):
        captured["input_hw"] = tuple(inputs[0].shape[-2:])

    def capture_map(index):
        def hook(module, inputs, result):
            if result.ndim != 4 or result.shape[0] != 1:
                raise ValueError("Feature extraction requires batch size one")
            captured[index] = result[0].detach().float().cpu().numpy().copy()
        return hook

    handles = [blocks[0].register_forward_pre_hook(capture_shape)]
    handles.extend(blocks[i].register_forward_hook(capture_map(i)) for i in LAYERS)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for folder in ("features", "candidate_masks", "candidate_overlays", "sheets"):
        (output / folder).mkdir()
    manifest = {
        "schema": 1, "completed": False, "approved_for_reconstruction": False,
        "images": str(args.images.resolve()), "model": str(args.model.resolve()),
        "model_sha256": sha256(args.model), "parameters_before_fusion": parameter_count,
        "torch": torch.__version__, "ultralytics": ultralytics.__version__,
        "descriptor": "eroded-mask weighted mean; per-layer L2; concat L2",
        "settings": {"orb_patch_support": "full_rotated_patch_v1", "layers": list(LAYERS), "confidence": 0.10, "imgsz": 640,
                     "rect": True, "retina_masks": True, "max_det": 50,
                     "classes": "all", "device": "0", "half": False},
        "frames": [],
    }
    orb = cv2.ORB_create(nfeatures=800)
    current = None
    try:
        for path in paths:
            current = path.name
            image = read_image(path)
            height, width = image.shape[:2]
            captured.clear()
            result = model.predict(image, conf=0.10, imgsz=640, rect=True, retina_masks=True,
                                   max_det=50, device="0", half=False, verbose=False, save=False,
                                   classes=None, augment=False)[0]
            if any(i not in captured for i in (*LAYERS, "input_hw")):
                raise RuntimeError("Feature hooks did not capture the actual prediction")
            maps = [captured[i] for i in LAYERS]
            frame = {"source": path.name, "source_sha256": sha256(path), "size_wh": [width, height],
                     "input_hw": list(captured["input_hw"]),
                     "feature_shapes_chw": [list(f.shape) for f in maps], "candidates": []}
            arrays = {}
            tiles = []
            count = 0 if result.boxes is None else len(result.boxes)
            if count and (result.masks is None or tuple(result.masks.data.shape) != (count, height, width)):
                raise ValueError(f"Masks are not on the original RGB grid: {path.name}")
            masks = result.masks.data.cpu().numpy() if count else []
            for index in range(count):
                if not np.isfinite(masks[index]).all():
                    raise ValueError("Nonfinite mask")
                mask = masks[index] > 0.5
                if mask.sum() < 64:
                    continue
                arrays[f"appearance_{index}"] = appearance(mask, maps, captured["input_hw"])
                xy, desc = local_features(image, mask, orb)
                arrays[f"xy_{index}"], arrays[f"orb_{index}"] = xy, desc
                class_id = int(result.boxes.cls[index].item())
                confidence = float(result.boxes.conf[index].item())
                filename = f"{path.stem}_candidate_{index:02d}.png"
                flags = ["identity_and_boundary_unreviewed"]
                if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
                    flags.append("partial_visibility_border")
                if mask.mean() > 0.8:
                    flags.append("covers_most_of_image")
                frame["candidates"].append({"index": index, "class": result.names[class_id],
                    "class_id": class_id, "confidence": confidence, "pixels": int(mask.sum()),
                    "orb_keypoints": len(xy), "flags": flags,
                    "mask": f"candidate_masks/{filename}"})
                save_png(output / "candidate_masks" / filename, mask.astype(np.uint8) * 255)
                frame["candidates"][-1]["mask_sha256"] = sha256(output / "candidate_masks" / filename)
                preview = overlay(image, mask, f"{path.stem} ID {index}: {result.names[class_id]} {confidence:.3f}")
                save_png(output / "candidate_overlays" / filename, preview)
                tiles.append(cv2.resize(preview, (320, 240)))
            frame["features"] = f"features/{path.stem}.npz"
            np.savez_compressed(output / frame["features"], **arrays)
            frame["features_sha256"] = sha256(output / frame["features"])
            # Contact sheets are output artifacts, not replacements for boundary inspection.
            if tiles:
                while len(tiles) % 3:
                    tiles.append(np.zeros((240, 320, 3), np.uint8))
                sheet = np.vstack([np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)])
                save_png(output / "sheets" / f"{path.stem}.png", sheet)
            manifest["frames"].append(frame)
            print(f"{path.name}: cached {len(frame['candidates'])} candidates", flush=True)
        manifest["completed"] = True
    except (Exception, KeyboardInterrupt) as error:
        manifest["failed_source"] = current
        manifest["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        for handle in handles:
            handle.remove()
        write_json(output / "cache_report.json", manifest)
    print(f"Cache: {output}")
    print("Inspect a candidate overlay; associate --anchor frame_0003.png:INDEX")


def load_candidate_mask(cache_dir, candidate, size_wh):
    path = cache_dir / candidate["mask"]
    if candidate.get("mask_sha256") and sha256(path) != candidate["mask_sha256"]:
        raise ValueError(f"Cached mask changed: {path}")
    mask = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.shape != (size_wh[1], size_wh[0]) or not np.isin(mask, (0, 255)).all():
        raise ValueError(f"Invalid original-grid binary mask: {path}")
    return mask > 0


def refresh_local(args):
    """Rebuild ORB evidence from cached masks; preserve YOLO appearances exactly."""
    import shutil

    source = args.cache.resolve()
    manifest = json.loads((source / "cache_report.json").read_text(encoding="utf-8"))
    if not manifest.get("completed") or manifest.get("schema") != 1:
        raise ValueError("Require a completed version-1 cache")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest["completed"] = False
    manifest["parent_cache"] = str(source)
    manifest["parent_report_sha256"] = sha256(source / "cache_report.json")
    manifest["settings"]["orb_patch_support"] = "full_rotated_patch_v1"
    orb = cv2.ORB_create(nfeatures=800)
    (output / "features").mkdir()
    (output / "candidate_masks").mkdir()
    try:
        for frame in manifest["frames"]:
            image_path = Path(manifest["images"]) / frame["source"]
            if sha256(image_path) != frame["source_sha256"]:
                raise ValueError(f"Changed source: {image_path}")
            image = read_image(image_path)
            feature_path = source / frame["features"]
            if frame.get("features_sha256") and sha256(feature_path) != frame["features_sha256"]:
                raise ValueError(f"Changed features: {feature_path}")
            with np.load(feature_path, allow_pickle=False) as data:
                arrays = {key: data[key].copy() for key in data.files}
            for row in frame["candidates"]:
                mask = load_candidate_mask(source, row, frame["size_wh"])
                xy, descriptors = local_features(image, mask, orb)
                index = row["index"]
                arrays[f"xy_{index}"], arrays[f"orb_{index}"] = xy, descriptors
                row["orb_keypoints"] = len(xy)
                shutil.copyfile(source / row["mask"], output / row["mask"])
                row["mask_sha256"] = sha256(output / row["mask"])
            np.savez_compressed(output / frame["features"], **arrays)
            frame["features_sha256"] = sha256(output / frame["features"])
        # Preserve existing candidate previews for one-time anchor selection.
        for folder in ("candidate_overlays", "sheets"):
            if (source / folder).is_dir():
                shutil.copytree(source / folder, output / folder)
        manifest["completed"] = True
    except (Exception, KeyboardInterrupt) as error:
        manifest["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        write_json(output / "cache_report.json", manifest)
    print(f"Refreshed target-local ORB cache: {output}; no YOLO inference")


def associate(args):
    cache_dir = args.cache.resolve()
    report_path = cache_dir / "cache_report.json"
    manifest = json.loads(report_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != 1 or not manifest.get("completed"):
        raise ValueError("Require a completed version-1 cache")
    if manifest["settings"].get("orb_patch_support") != "full_rotated_patch_v1":
        raise ValueError("Old local features: run refresh-local into a new cache first")
    frame_map = {frame["source"]: frame for frame in manifest["frames"]}
    images = Path(manifest["images"])
    input_hashes = {}
    for frame in manifest["frames"]:
        if sha256(images / frame["source"]) != frame["source_sha256"]:
            raise ValueError(f"Source image changed: {frame['source']}")
        feature_hash = sha256(cache_dir / frame["features"])
        if frame.get("features_sha256") and feature_hash != frame["features_sha256"]:
            raise ValueError(f"Cached features changed: {frame['features']}")
        input_hashes[frame["features"]] = feature_hash
        for row in frame["candidates"]:
            mask_hash = sha256(cache_dir / row["mask"])
            if row.get("mask_sha256") and mask_hash != row["mask_sha256"]:
                raise ValueError(f"Cached mask changed: {row['mask']}")
            input_hashes[row["mask"]] = mask_hash
    unknown_exclusions = set(args.exclude) - set(frame_map)
    if unknown_exclusions:
        raise ValueError(f"Unknown exclusions: {sorted(unknown_exclusions)}")
    references = []
    for specification in [args.anchor, *args.reference]:
        name, index_text = specification.rsplit(":", 1)
        index = int(index_text)
        if name in args.exclude:
            raise ValueError("Reference frame cannot also be excluded")
        frame = frame_map[name]
        candidate = next((row for row in frame["candidates"] if row["index"] == index), None)
        if candidate is None:
            raise ValueError(f"No candidate {specification}; inspect the cache sheet")
        with np.load(cache_dir / frame["features"], allow_pickle=False) as data:
            references.append({"specification": specification,
                "appearance": unit(data[f"appearance_{index}"]),
                "xy": data[f"xy_{index}"].copy(), "orb": data[f"orb_{index}"].copy()})
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for folder in ("proposed_masks", "review_overlays", "best_candidate_overlays"):
        (output / folder).mkdir()
    result_report = {"completed": False, "approved_for_reconstruction": False,
        "input_hashes": input_hashes, "script_sha256": sha256(Path(__file__)),
        "local_evidence": "mutual ORB ratio 0.75; homography RANSAC 3px; at least 8 matches",
        "purpose": "Experimental identity proposals; inspect every identity and boundary",
        "cache": str(cache_dir), "cache_report_sha256": sha256(report_path),
        "references": [ref["specification"] for ref in references], "automatic_memory_update": False,
        "thresholds_uncalibrated": True, "settings": vars(args).copy(), "frames": []}
    result_report["settings"] = {key: str(value) if isinstance(value, Path) else value
                                 for key, value in result_report["settings"].items() if key != "func"}
    best_tiles = []
    try:
        for frame in manifest["frames"]:
            name = frame["source"]
            masks = {row["index"]: load_candidate_mask(cache_dir, row, frame["size_wh"])
                     for row in frame["candidates"]}
            ranked = []
            with np.load(cache_dir / frame["features"], allow_pickle=False) as data:
                for row in frame["candidates"]:
                    index = row["index"]
                    descriptor = unit(data[f"appearance_{index}"])
                    evidence = []
                    for ref in references:
                        evidence.append({"similarity": float(np.clip(descriptor @ ref["appearance"], -1, 1)),
                            "reference": ref["specification"],
                            **geometry(ref["xy"], ref["orb"], data[f"xy_{index}"], data[f"orb_{index}"])})
                    # Keep appearance and geometry from the SAME reference.
                    best = select_reference_evidence(
                        evidence, args.min_similarity, args.min_inliers, args.min_inlier_fraction)
                    ranked.append({**row, **best, "reference_evidence": evidence})
            ranked.sort(key=lambda row: (-row["similarity"], row["index"]))
            selected, status, margin, duplicate = choose(
                ranked, masks, args.min_similarity, args.min_margin, args.min_inliers, args.min_inlier_fraction)
            if name in args.exclude:
                selected, status = None, "explicitly_excluded"
            reference_ids = [int(ref["specification"].rsplit(":", 1)[1]) for ref in references
                             if ref["specification"].rsplit(":", 1)[0] == name]
            if reference_ids:
                if len(set(reference_ids)) != 1:
                    raise ValueError("Only one reference candidate per frame is allowed")
                selected, status = reference_ids[0], "explicit_reference_needs_boundary_review"
            record = {"source": name, "source_sha256": frame["source_sha256"], "status": status,
                "selected_index": selected, "appearance_margin_to_distinct_mask": margin,
                "overlapping_alternatives_need_boundary_review": duplicate, "ranked": ranked}
            preview_mask = masks[selected] if selected is not None else None
            if selected is not None:
                filename = Path(name).stem + ".png"
                save_png(output / "proposed_masks" / filename, preview_mask.astype(np.uint8) * 255)
                record["proposed_mask"] = f"proposed_masks/{filename}"
            image = read_image(images / name)
            best_index = ranked[0]["index"] if ranked else None
            best_text = (f"{Path(name).stem} UNVERIFIED ID {best_index} s={ranked[0]['similarity']:.3f}"
                         if ranked else f"{Path(name).stem}: no candidate")
            best_preview = overlay(image, masks[best_index] if best_index is not None else None, best_text)
            save_png(output / "best_candidate_overlays" / (Path(name).stem + ".png"), best_preview)
            best_tiles.append(cv2.resize(best_preview, (320, 240)))
            text = f"{Path(name).stem}: {status}"
            save_png(output / "review_overlays" / (Path(name).stem + ".png"),
                     overlay(image, preview_mask, text))
            result_report["frames"].append(record)
            print(f"{name}: {status}" + (f" ID {selected}" if selected is not None else ""), flush=True)
        if best_tiles:
            while len(best_tiles) % 4:
                best_tiles.append(np.zeros((240, 320, 3), np.uint8))
            save_png(output / "best_candidates_sheet.png", np.vstack(
                [np.hstack(best_tiles[i:i + 4]) for i in range(0, len(best_tiles), 4)]))
        result_report["completed"] = True
    except (Exception, KeyboardInterrupt) as error:
        result_report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        result_report["proposed_count"] = sum(row["selected_index"] is not None for row in result_report["frames"])
        write_json(output / "association_report.json", result_report)
    print(f"Trial: {output}; no masks approved for reconstruction")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    caching = commands.add_parser("cache", help="Run existing YOLO and cache all-class candidates/features")
    caching.add_argument("--images", type=Path, required=True)
    caching.add_argument("--model", type=Path, default=Path("models/yolo11n-seg.pt"))
    caching.add_argument("--output", type=Path, required=True)
    caching.set_defaults(func=cache)
    refresh = commands.add_parser("refresh-local", help="Rebuild target-only ORB evidence without YOLO inference")
    refresh.add_argument("--cache", type=Path, required=True)
    refresh.add_argument("--output", type=Path, required=True)
    refresh.set_defaults(func=refresh_local)
    matching = commands.add_parser("associate", help="Match cached candidates to one selected target")
    matching.add_argument("--cache", type=Path, required=True)
    matching.add_argument("--anchor", required=True, help="SOURCE_FILENAME:ID from the inspected candidate overlay")
    matching.add_argument("--reference", action="append", default=[], help="Additional manually reviewed reference; same syntax")
    matching.add_argument("--exclude", action="append", default=[], help="Source filename known to have no usable candidate")
    matching.add_argument("--output", type=Path, required=True)
    matching.add_argument("--min-similarity", type=float, default=0.85)
    matching.add_argument("--min-margin", type=float, default=0.03)
    matching.add_argument("--min-inliers", type=int, default=6)
    matching.add_argument("--min-inlier-fraction", type=float, default=0.5)
    matching.set_defaults(func=associate)
    args = parser.parse_args()
    if args.command == "associate":
        if not (0 <= args.min_similarity <= 1 and 0 <= args.min_margin <= 2
                and args.min_inliers >= 6 and 0 <= args.min_inlier_fraction <= 1):
            parser.error("Invalid association thresholds; min-inliers must be at least six")
    args.func(args)


if __name__ == "__main__":
    main()
