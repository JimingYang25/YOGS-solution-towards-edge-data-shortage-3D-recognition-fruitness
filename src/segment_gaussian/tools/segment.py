"""Automatic YOLO instance masks. No per-frame prompts; raw RGB stays unchanged."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


def as_numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_class_id(names, class_name):
    items = names.items() if isinstance(names, dict) else enumerate(names)
    matches = [int(key) for key, value in items if value.casefold() == class_name.casefold()]
    if len(matches) != 1:
        raise ValueError(f"Model does not contain the class {class_name!r}. Available names: {names}")
    return matches[0]


def choose_mask(result, class_id, shape, confidence=0.25, selection="single", min_pixels=64):
    """Select one instance, never merge different bottles or resize a bad mask grid."""
    if result.boxes is None or result.masks is None:
        return None, {"status": "missing", "candidates": 0}
    classes = as_numpy(result.boxes.cls).astype(int)
    scores = as_numpy(result.boxes.conf)
    candidates = np.flatnonzero((classes == class_id) & (scores >= confidence))
    if not len(candidates):
        return None, {"status": "missing", "candidates": 0}
    if len(candidates) > 1 and selection == "single":
        return None, {"status": "ambiguous", "candidates": len(candidates),
                      "reason": "Multiple target instances; no automatic identity assumption was made"}
    masks = as_numpy(result.masks.data)
    if masks.ndim != 3 or masks.shape[0] != len(classes) or masks.shape[1:] != shape:
        raise ValueError(f"YOLO mask grid {masks.shape} does not match source {shape}; retina_masks=True is required")
    if not np.isfinite(masks).all() or not np.isfinite(scores).all():
        raise ValueError("YOLO returned nonfinite masks or confidence values")
    if selection == "largest":
        areas = (masks[candidates] > 0.5).sum(axis=(1, 2))
        index = int(candidates[np.argmax(areas)])
    else:
        index = int(candidates[np.argmax(scores[candidates])])
    mask = masks[index] > 0.5
    info = {"status": "saved", "confidence": float(scores[index]),
            "candidates": len(candidates), "mask_pixels": int(mask.sum())}
    if mask.sum() < min_pixels:
        return None, {**info, "status": "too_small", "reason": f"Mask contains fewer than {min_pixels} pixels"}
    return mask, info


def read_bgr(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode RGB image: {path}")
    return image


def save_png(path, image):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"Cannot encode image: {path}")
    encoded.tofile(path)


def overlay(image, mask):
    preview = image.copy()
    preview[mask] = (0.55 * image[mask] + 0.45 * np.array([80, 210, 80])).astype(np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(preview, contours, -1, (0, 255, 0), 1)
    return preview


def generate_masks(model, images, output, class_name="bottle", device="0", confidence=0.25,
                   review_confidence=0.5, image_size=640, selection="single", min_pixels=64,
                   overwrite=False):
    """Process one image at a time. Model injection allows tests without weights/GPU.

    Detection confidence is NOT mask accuracy. Every overlay still needs review.
    Missing/ambiguous frames produce no fabricated mask and a nonzero CLI exit.
    """
    images, output = Path(images).resolve(), Path(output).resolve()
    paths = sorted(p for p in images.iterdir()
                   if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if not paths:
        raise ValueError(f"No PNG/JPEG images in {images}")
    if len({p.stem.casefold() for p in paths}) != len(paths):
        raise ValueError("Source image stems must be unique, including case")
    mask_dir, overlay_dir = output / "masks", output / "overlays"
    if images == output or images.is_relative_to(mask_dir) or images.is_relative_to(overlay_dir):
        raise ValueError("Choose an output folder separate from the RGB input and generated-mask folders")
    class_id = find_class_id(model.names, class_name)
    mask_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)
    archive = output / "previous" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    report_path = output / "segmentation_report.json"
    checkpoint = Path(str(getattr(model, "ckpt_path", "injected_model")))
    settings = {"model": str(checkpoint), "model_sha256": file_sha256(checkpoint) if checkpoint.is_file() else None,
                "class_id": class_id, "confidence": confidence, "image_size": image_size,
                "review_confidence": review_confidence, "selection": selection,
                "min_pixels": min_pixels, "device": str(device)}
    previous_report = {}
    if report_path.exists():
        if overwrite:
            archive.mkdir(parents=True, exist_ok=True)
            (archive / report_path.name).write_bytes(report_path.read_bytes())
        else:
            previous_report = json.loads(report_path.read_text(encoding="utf-8"))
    previous_entries = {e["source_name"]: e for e in previous_report.get("images", [])}
    compatible_settings = previous_report.get("settings") == settings
    report = {"model": str(checkpoint), "settings": settings,
              "class_name": class_name, "class_id": class_id, "device": str(device),
              "confidence": confidence, "review_confidence": review_confidence,
              "selection": selection, "image_size": image_size,
              "total_images": len(paths), "completed": False,
              "note": "Automatic predictions, not validated annotations. Review all overlays.",
              "images": []}
    current_source = None
    try:
        for number, path in enumerate(paths, 1):
            current_source = path.name
            name = path.stem + ".png"
            mask_path, preview_path = mask_dir / name, overlay_dir / name
            image = read_bgr(path)
            entry = {"source_name": path.name, "mask_name": name,
                     "source_sha256": file_sha256(path)}
            if not overwrite and (mask_path.exists() or preview_path.exists()):
                if mask_path.exists() and preview_path.exists():
                    previous = cv2.imdecode(np.fromfile(mask_path, np.uint8), cv2.IMREAD_GRAYSCALE)
                    if (previous is not None and previous.shape == image.shape[:2]
                            and np.isin(previous, [0, 255]).all() and (previous == 255).any()):
                        saved = previous_entries.get(path.name, {})
                        provenance_matches = (compatible_settings
                            and saved.get("source_sha256") == entry["source_sha256"]
                            and saved.get("status") in ("saved", "existing"))
                        if not provenance_matches:
                            report["images"].append({**entry, "status": "stale_existing",
                                "reason": "RGB/model/settings provenance changed or is unknown. Use --overwrite."})
                            continue
                        report["images"].append({**saved, **entry, "status": "existing"})
                        print(f"[{number}/{len(paths)}] Kept verified existing mask: {name}")
                        continue
                report["images"].append({**entry, "status": "invalid_existing",
                    "reason": "Incomplete or invalid previous output. Use --overwrite or a new output folder."})
                continue
            if overwrite:
                # Preserve previous masks, but do not leave stale masks masquerading
                # as fresh successful outputs if the new detector fails.
                for old in (mask_path, preview_path):
                    if old.exists():
                        destination = archive / old.parent.name / old.name
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        old.rename(destination)
            result = model.predict(source=image, classes=[class_id], conf=confidence,
                                   imgsz=image_size, device=device, retina_masks=True,
                                   max_det=10, verbose=False, save=False)[0]
            mask, details = choose_mask(result, class_id, image.shape[:2], confidence,
                                         selection, min_pixels)
            entry.update(details)
            if mask is None:
                report["images"].append(entry)
                print(f"[{number}/{len(paths)}] {path.name}: {entry['status']} (no mask saved)")
                continue
            review = []
            if entry["confidence"] < review_confidence:
                review.append("low_detection_confidence")
            if entry["candidates"] > 1:
                review.append(f"multiple_instances_selected_by_{selection}")
            if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
                review.append("object_touches_image_border")
            if mask.mean() > 0.8:
                review.append("mask_covers_most_of_image")
            entry["review_reasons"] = review
            save_png(mask_path, mask.astype(np.uint8) * 255)
            save_png(preview_path, overlay(image, mask))
            report["images"].append(entry)
            print(f"[{number}/{len(paths)}] Saved {name}; confidence {entry['confidence']:.3f}"
                  + (f"; REVIEW: {', '.join(review)}" if review else ""))
        report["completed"] = True
    except (Exception, KeyboardInterrupt) as error:
        report["failed_source"] = current_source
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        report["unprocessed"] = len(paths) - len(report["images"])
        report["saved"] = sum(e["status"] == "saved" for e in report["images"])
        report["existing"] = sum(e["status"] == "existing" for e in report["images"])
        report["unresolved"] = report["unprocessed"] + sum(
            e["status"] not in ("saved", "existing") for e in report["images"])
        report["flagged_for_review"] = sum(bool(e.get("review_reasons")) for e in report["images"])
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Automatically generate full-resolution YOLO object masks.")
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("models/yolo11n-seg.pt"))
    parser.add_argument("--class-name", default="bottle")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--review-conf", type=float, default=0.5)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--min-pixels", type=int, default=64)
    parser.add_argument("--select", choices=("single", "largest", "highest-confidence"), default="single")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if not 0 < args.conf <= args.review_conf <= 1 or min(args.imgsz, args.min_pixels) <= 0:
        parser.error("Require 0 < conf <= review-conf <= 1, positive imgsz and min-pixels")
    if not args.images.is_dir():
        parser.error(f"RGB input folder does not exist: {args.images}")
    try:
        import torch
        from ultralytics import YOLO

        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Check PyTorch or explicitly use --device cpu")
        args.model.parent.mkdir(parents=True, exist_ok=True)
        print(f"Loading {args.model}; first use may download the pretrained weights.")
        model = YOLO(str(args.model))
        if model.task != "segment":
            raise ValueError("Use segmentation weights such as yolo11n-seg.pt, not detection-only weights")
        report = generate_masks(model, args.images, args.output, args.class_name,
                                "0" if args.device == "cuda" else "cpu", args.conf,
                                args.review_conf, args.imgsz, args.select, args.min_pixels, args.overwrite)
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        parser.exit(2, f"ERROR: {error}\n")
    print(f"Saved: {report['saved']}; existing: {report['existing']}; unresolved: {report['unresolved']}")
    print(f"Review overlays and {args.output / 'segmentation_report.json'} before reconstruction.")
    if report["unresolved"]:
        parser.exit(2, "Some frames lack usable masks. Resolve these before running prepare.\n")
    return 0


if __name__ == "__main__":
    main()
