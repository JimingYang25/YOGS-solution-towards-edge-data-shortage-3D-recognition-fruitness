"""Audit existing Ultralytics polygon labels without inference or mask approval.

Run with the slam_gau Python. Labels must use save_txt=True, save_conf=True.
Polygon bounds are derived from contours, not the detector's original boxes.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

COCO_NAMES = {39: "bottle", 41: "cup", 64: "mouse", 75: "vase"}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_label(line, path, line_number, width, height):
    values = np.asarray([float(token) for token in line.split()], dtype=np.float64)
    if len(values) < 8 or len(values) % 2 != 0 or not np.isfinite(values).all():
        raise ValueError(f"{path}:{line_number}: expected class, >=3 xy pairs, confidence")
    class_id, confidence = int(values[0]), float(values[-1])
    if values[0] != class_id or class_id < 0 or not 0 <= confidence <= 1:
        raise ValueError(f"{path}:{line_number}: invalid class or confidence")
    xy = values[1:-1].reshape(-1, 2)
    if ((xy < 0) | (xy > 1)).any():
        raise ValueError(f"{path}:{line_number}: polygon coordinates outside [0,1]")
    pixels = xy * [width, height]
    return {
        "label_line": line_number,
        "class_id": class_id,
        "class_name": COCO_NAMES.get(class_id),
        "confidence": confidence,
        "vertices": len(xy),
        "polygon_bounds_xyxy": [*pixels.min(axis=0).tolist(), *pixels.max(axis=0).tolist()],
        "polygon_area_pixels": float(cv2.contourArea(pixels.astype(np.float32))),
        "polygon_near_border": bool(((pixels < [2, 2]) | (pixels >= [width - 2, height - 2])).any()),
    }


def audit(labels, images, reference_report):
    labels, images = Path(labels).resolve(), Path(images).resolve()
    reference = json.loads(Path(reference_report).read_text(encoding="utf-8"))
    reference_entries = {item["source_name"]: item for item in reference["images"]}
    sources = sorted(p for p in images.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if not sources or len({p.stem.casefold() for p in sources}) != len(sources):
        raise ValueError("Require nonempty images with unique stems")
    known_stems = {p.stem for p in sources}
    extra_labels = sorted(p.name for p in labels.glob("*.txt") if p.stem not in known_stems)
    if extra_labels:
        raise ValueError(f"Labels without corresponding images: {extra_labels}")
    entries = []
    for source in sources:
        source_hash = sha256(source)
        prior = reference_entries.get(source.name, {})
        if prior.get("source_sha256") != source_hash:
            raise ValueError(f"Source does not match reference report: {source}")
        image = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot decode {source}")
        height, width = image.shape[:2]
        label = labels / (source.stem + ".txt")
        predictions = []
        if label.exists():
            for number, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
                if line.strip():
                    predictions.append(parse_label(line, label, number, width, height))
        entries.append({
            "source_name": source.name, "source_sha256": source_hash,
            "source_matches_reference": True, "image_size_wh": [width, height],
            "label_path": str(label), "label_present": label.exists(),
            "label_sha256": sha256(label) if label.exists() else None,
            "predictions": predictions,
        })
    counts = Counter(p["class_id"] for e in entries for p in e["predictions"])
    return {
        "note": "Diagnostic polygons only. No target association or masks approved. COCO names shown only for bottle/cup/mouse/vase. Source hashes match the reference; original diagnostic inference provenance cannot be proven from labels alone.",
        "labels": str(labels), "images": str(images),
        "reference_report": str(Path(reference_report).resolve()),
        "reference_report_sha256": sha256(Path(reference_report)),
        "total_images": len(entries), "label_files": sum(e["label_present"] for e in entries),
        "total_predictions": sum(counts.values()),
        "class_instance_counts": dict(sorted(counts.items())), "frames": entries,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--reference-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.labels, args.images, args.reference_report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation preserves earlier diagnostic outputs.
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Audited {report['total_images']} sources, {report['label_files']} label files, {report['total_predictions']} polygons")
    for entry in report["frames"]:
        candidates = [f"line {p['label_line']} {p['class_name']} {p['confidence']:.3f} bounds={','.join(f'{v:.0f}' for v in p['polygon_bounds_xyxy'])}" for p in entry["predictions"] if p["class_name"]]
        print(f"{entry['source_name']}: {'; '.join(candidates) or 'no bottle/cup/mouse/vase'}")
    print(f"Wrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
