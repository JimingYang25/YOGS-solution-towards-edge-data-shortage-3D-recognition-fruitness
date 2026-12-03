"""Replay calibrated video into diagnostic candidate poses; never approve a map."""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from ..frontend import PoseFrontend, center
from ..io import new_output, read_json, sha256, write_image, write_json
from .review_video import read_timestamps


def calibration_maps(path):
    config = read_json(path)
    model = str(config.get("model", "")).lower()
    if "fisheye" in model or not ("pinhole" in model or model == "opencv"):
        raise ValueError("Explicit OpenCV pinhole calibration required")
    dimensions = np.asarray(config["image_size_px"], dtype=float)
    if (dimensions.shape != (2,) or not np.isfinite(dimensions).all()
            or (dimensions < 32).any() or (dimensions != dimensions.astype(int)).any()):
        raise ValueError("Invalid calibrated native dimensions")
    size = tuple(int(x) for x in dimensions)
    K = np.asarray(config["camera_matrix"], dtype=float)
    D = np.asarray(config["distortion_coefficients"], dtype=float).reshape(-1)
    if (K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0
            or not np.allclose(K[2], [0, 0, 1]) or not np.allclose([K[0, 1], K[1, 0]], 0)
            or D.size not in (4, 5, 8, 12, 14) or not np.isfinite(D).all()):
        raise ValueError("Invalid OpenCV pinhole intrinsics or distortion")
    mx, my = cv2.initUndistortRectifyMap(K, D, None, K, size, cv2.CV_32FC1)
    support = cv2.remap(np.ones((size[1], size[0]), np.float32), mx, my,
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) >= 1 - 1e-6
    geometric = K.copy()
    geometric[:2, 2] += .5
    return size, geometric, mx, my, support


class YoloPersonExclusion:
    """Frozen existing YOLO model; uncertain person surroundings are excluded."""
    def __init__(self, model_path):
        if not Path(model_path).is_file():
            raise FileNotFoundError(model_path)
        from ultralytics import YOLO
        self.model = YOLO(str(model_path))
        if self.model.names.get(0) != "person":
            raise ValueError("Expected the existing COCO YOLO model with person class 0")

    def __call__(self, raw_bgr):
        result = self.model.predict(raw_bgr, classes=[0], conf=.15, imgsz=640,
                                    device="cpu", retina_masks=True, verbose=False)[0]
        mask = np.zeros(raw_bgr.shape[:2], np.uint8)
        if len(result.boxes):
            if result.masks is None:
                raise ValueError("Person detections missing YOLO segmentation masks")
            for person in result.masks.data.cpu().numpy():
                person = cv2.resize(person, (mask.shape[1], mask.shape[0]),
                                    interpolation=cv2.INTER_NEAREST)
                mask |= (person > .5).astype(np.uint8)
        return cv2.dilate(mask, np.ones((21, 21), np.uint8)) > 0


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def trajectory_image(rows, keyframes):
    image = np.full((420, 1260, 3), 245, np.uint8)
    candidates = [(r["frame_id"], center(np.asarray(r["world_to_camera"])))
                  for r in rows if r["world_to_camera"] is not None]
    if not candidates:
        cv2.putText(image, "No verified three-view initialization", (25, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 0, 200), 2)
        return image
    coordinates = np.array([p for _, p in candidates] + [center(f.T) for f in keyframes])
    for panel, axes in enumerate(((0, 1), (0, 2), (1, 2))):
        xy = coordinates[:, axes]
        low, high = xy.min(axis=0), xy.max(axis=0)
        scale = 330 / max(float((high-low).max()), 1e-6)
        def pixel(point):
            p = (point[list(axes)] - (high+low)/2) * scale
            return int(panel*420+210+p[0]), int(220-p[1])
        for (i, a), (j, b) in zip(candidates, candidates[1:]):
            if j == i+1:
                cv2.line(image, pixel(a), pixel(b), (150, 150, 150), 1)
        for f in keyframes:
            cv2.circle(image, pixel(center(f.T)), 4, (0, 0, 210), -1)
        cv2.putText(image, f"{'XYZ'[axes[0]]}/{'XYZ'[axes[1]]} arbitrary scale",
                    (panel*420+15, 25), cv2.FONT_HERSHEY_SIMPLEX, .55, (20, 20, 20), 1)
    return image


def replay(video, timestamps, calibration, model, output, *, exclude_people=None,
           refine_second_anchor=False, allow_low_baseline_keyframes=False):
    """Production path always runs YOLO person exclusion; injection is for tests."""
    video, timestamps, calibration, model = [Path(p).resolve()
                                             for p in (video, timestamps, calibration, model)]
    paths = {"video": video, "timestamps": timestamps, "calibration": calibration, "model": model}
    before = {name: sha256(path) for name, path in paths.items()}
    times = read_timestamps(timestamps)
    size, K, mx, my, support = calibration_maps(calibration)
    exclude_people = YoloPersonExclusion(model) if exclude_people is None else exclude_people
    frontend = PoseFrontend(K, size, before["model"], refine_second_anchor=refine_second_anchor,
                            allow_low_baseline_keyframes=allow_low_baseline_keyframes)
    output = new_output(output)
    capture = cv2.VideoCapture(str(video))
    rows, samples = [], []
    sample_ids = set(np.argmin(np.abs(times-target)) for target in np.linspace(times[0], times[-1], 16))
    count = 0
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {video}")
        with (output / "frames.jsonl").open("w", encoding="utf-8") as stream:
            while True:
                ok, raw = capture.read()
                if not ok:
                    break
                if count >= len(times) or raw.shape != (size[1], size[0], 3):
                    raise ValueError("Decoded count or dimensions disagree with timestamp/calibration inputs")
                started = perf_counter()
                excluded = exclude_people(raw)
                if excluded.dtype != bool or excluded.shape != raw.shape[:2]:
                    raise ValueError("Person exclusion must return a native boolean mask")
                frame = cv2.remap(raw, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                # Conservative bilinear support avoids tracking across a person boundary.
                allowed = support & (cv2.remap((~excluded).astype(np.float32), mx, my,
                                             cv2.INTER_LINEAR) >= 1-1e-6)
                row = frontend.process(count, float(times[count]), frame, allowed)
                row.update(person_excluded_pixels=int(excluded.sum()),
                           processing_ms=1000*(perf_counter()-started))
                row = json_safe(row)
                stream.write(json.dumps(row, allow_nan=False)+"\n")
                stream.flush()
                rows.append(row)
                if count in sample_ids:
                    overlay = frame.copy()
                    overlay[~allowed] = (overlay[~allowed]*.4 + np.array([0, 0, 150])*.6).astype(np.uint8)
                    for uv in frontend.track_uv:
                        cv2.circle(overlay, tuple(np.round(uv-.5).astype(int)), 2, (0, 220, 0), -1)
                    label = f"{count:04d} {times[count]:.2f}s {row['status']} / {row['pose'].get('inliers', 0)} inliers"
                    cv2.rectangle(overlay, (0, 0), (size[0], 28), (0, 0, 0), -1)
                    cv2.putText(overlay, label, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 255, 255), 1)
                    name = f"pose_{count:06d}.png"
                    write_image(output / name, overlay)
                    samples.append((name, cv2.resize(overlay, (320, 240))))
                count += 1
                if count % 50 == 0:
                    print(f"{count}/{len(times)} frames; {row['status']}; {len(frontend.points)} landmarks", flush=True)
        if count != len(times):
            raise ValueError(f"Decoded {count} frames but timestamps contain {len(times)}")
        if before != {name: sha256(path) for name, path in paths.items()}:
            raise RuntimeError("Source inputs changed during replay")
        keyframes = [{"frame_id": f.frame_id, "timestamp_s": f.time, "world_to_camera": f.T.tolist(),
                      "feature_uv": f.uv.tolist(), "landmark_ids": f.ids.tolist()} for f in frontend.keyframes]
        write_json(output / "keyframes.json", {"keyframes": keyframes, "candidate_only": True})
        np.savez_compressed(output / "landmarks.npz", xyz=frontend.points if keyframes else np.empty((0, 3)))
        write_image(output / "trajectory.png", trajectory_image(rows, frontend.keyframes))
        sheet = np.zeros((((len(samples)+3)//4)*240, 1280, 3), np.uint8)
        for i, (_, image) in enumerate(samples):
            sheet[(i//4)*240:(i//4+1)*240, (i%4)*320:(i%4+1)*320] = image
        write_image(output / "contact_sheet.png", sheet)
        fields = ["frame_id", "timestamp_s", "status", "inliers", "correspondences", "p95_reprojection_px",
                  "geometric_keyframe", "gate_tracking", "gate_reason", "relocalized", "processing_ms"]
        with (output / "tracking.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for r in rows:
                writer.writerow({**{k: r[k] for k in ("frame_id", "timestamp_s", "status", "geometric_keyframe",
                                                       "relocalized", "processing_ms")},
                                 **{k: r["pose"].get(k) for k in fields[3:6]},
                                 "gate_tracking": r["gate"]["tracking_keyframe"],
                                 "gate_reason": r["gate"]["tracking_reason"]})
        report = {"protocol": "calibrated_orb_lk_pnp_candidate_v1", "decoded_frames": count,
                  "host_span_s": float(times[-1]-times[0]), "input_sha256": before, "inputs_unchanged": True,
                  "K_geometric": K.tolist(), "status_counts": dict(Counter(r["status"] for r in rows)),
                  "candidate_pose_frames": sum(r["world_to_camera"] is not None for r in rows),
                  "relocalized_frames": [r["frame_id"] for r in rows if r["relocalized"]],
                  "initialized": bool(keyframes), "geometric_keyframes": len(keyframes),
                  "landmarks": len(frontend.points) if keyframes else 0,
                  "pending_two_view_landmarks": len(frontend.points) if not keyframes else 0,
                  "versions": {"numpy": np.__version__, "opencv": cv2.__version__},
                  "bundle_adjustment": json_safe(frontend.ba_events),
                  "sources": {name: str(p) for name, p in paths.items()},
                  "code_sha256": {name: sha256(Path(__file__).parents[1] / name) for name in
                                   ("frontend.py", "frontend_geometry.py", "keyframes.py", "localization.py")},
                  "replay_code_sha256": sha256(Path(__file__)),
                  "person_exclusion": "YOLO COCO person masks conf .15, 10px dilation; CPU per frame"
                                      if isinstance(exclude_people, YoloPersonExclusion) else "Injected test exclusion",
                  "samples": [name for name, _ in samples], "mapping_approved": False,
                  "refine_second_anchor": refine_second_anchor,
                   "allow_low_baseline_keyframes": allow_low_baseline_keyframes,
                   "spatial_support_policy": {"minimum_axis_span_fraction": .35,
                                              "minimum_convex_hull_area_fraction": .10,
                                              "grid_cells_diagnostic_only": True,
                                              "bootstrap_grid_minimum": 6},
                  "limits": ["Candidate geometry requires diagnostic review; no target masks or Gaussians admitted",
                             "Geometric consensus and person exclusion do not prove remaining scene stationarity",
                             "Tracking-time trajectory snapshots differ from later BA-adjusted keyframes",
                             ("Arbitrary monocular scale; first pose fixed and baseline norm preserved during BA"
                               if refine_second_anchor else "Arbitrary monocular scale; first two poses fixed during bounded BA"),
                              "Projection search uses provisional poses only to propose correspondences; full PnP/spatial checks remain required",
                              "Supported observation keyframes can invoke BA without new points or 2deg parallax",
                              "Triangulation independently searches retained references with unchanged per-point gates",
                             "At most 4000 landmarks and24 keyframes; no disconnected map restart or loop closure",
                             "At most8 sharp image references spaced>=0.5s; recovery repeats fixed-map PnP/spatial gates",
                              "Tentative 2D tracks after rejected poses do not publish poses or admit mapping",
                              "Processing timings include CPU YOLO; replay is not a real-time benchmark"]}
        write_json(output / "frontend_report.json", report)
        return report
    except Exception as error:
        write_json(output / "failure.json", {"decoded_frames": count, "error": str(error), "input_sha256": before})
        raise
    finally:
        capture.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "timestamps", "calibration", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--model", type=Path, default=Path("models/yolo11n-seg.pt"))
    parser.add_argument("--refine-second-anchor", action="store_true",
                        help="Experimental BA: fix first pose and preserve baseline norm")
    parser.add_argument("--allow-low-baseline-keyframes", action="store_true",
                        help="Experimental insertion without translation minimum; triangulation unchanged")
    args = parser.parse_args()
    report = replay(args.video, args.timestamps, args.calibration, args.model, args.output,
                    refine_second_anchor=args.refine_second_anchor,
                    allow_low_baseline_keyframes=args.allow_low_baseline_keyframes)
    print(f"Candidate poses: {report['candidate_pose_frames']}/{report['decoded_frames']}; "
          f"landmarks: {report['landmarks']}; keyframes: {report['geometric_keyframes']}")
    print(f"Inspect: {args.output.resolve() / 'frontend_report.json'}")


if __name__ == "__main__":
    main()
