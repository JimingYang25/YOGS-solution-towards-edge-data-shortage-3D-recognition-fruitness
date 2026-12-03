"""Native calibrated inputs and reset-aware measurements for the ORB-SLAM3 baseline."""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from ..io import new_output, read_json, sha256, write_image, write_json
from .review_video import read_timestamps


def settings_text(calibration, times):
    K = np.asarray(calibration["camera_matrix"], dtype=float)
    D = np.asarray(calibration["distortion_coefficients"], dtype=float)
    if calibration["image_size_px"] != [640, 480] or K.shape != (3, 3) or D.shape != (5,) or not np.isfinite(K).all() or not np.isfinite(D).all():
        raise ValueError("Baseline requires native 640x480 pinhole calibration with five distortion coefficients.")
    fps = max(1, round((len(times) - 1) / float(times[-1] - times[0])))
    values = {"Camera1.fx": K[0, 0], "Camera1.fy": K[1, 1], "Camera1.cx": K[0, 2], "Camera1.cy": K[1, 2]}
    values.update(zip(("Camera1.k1", "Camera1.k2", "Camera1.p1", "Camera1.p2", "Camera1.k3"), D))
    values.update({"Camera.width": 640, "Camera.height": 480, "Camera.fps": fps, "Camera.RGB": 0,
                   "ORBextractor.nFeatures": 1000, "ORBextractor.scaleFactor": 1.2, "ORBextractor.nLevels": 8,
                   "ORBextractor.iniThFAST": 20, "ORBextractor.minThFAST": 7,
                   "Viewer.KeyFrameSize": 0.05, "Viewer.KeyFrameLineWidth": 1.0, "Viewer.GraphLineWidth": 0.9,
                   "Viewer.PointSize": 2.0, "Viewer.CameraSize": 0.08, "Viewer.CameraLineWidth": 3.0,
                   "Viewer.ViewpointX": 0.0, "Viewer.ViewpointY": -0.7, "Viewer.ViewpointZ": -1.8, "Viewer.ViewpointF": 500.0})
    return '%YAML:1.0\nFile.version: "1.0"\nCamera.type: "PinHole"\n' + ''.join(f"{key}: {value}\n" for key, value in values.items())


def prepare(video: Path, timestamps: Path, calibration: Path, output: Path):
    inputs = {"video": Path(video).resolve(), "timestamps": Path(timestamps).resolve(), "calibration": Path(calibration).resolve()}
    hashes = {key: sha256(value) for key, value in inputs.items()}
    times = read_timestamps(timestamps)
    text = settings_text(read_json(calibration), times)
    output = new_output(output)
    (output / "frames").mkdir()
    capture = cv2.VideoCapture(str(video))
    image_hashes = {}
    try:
        with (output / "frames.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["frame_index", "timestamp_s", "image"])
            count = 0
            while True:
                ok, image = capture.read()
                if not ok:
                    break
                if image.shape != (480, 640, 3) or image.dtype != np.uint8 or count >= len(times):
                    raise ValueError("Native decode shape or timestamp count mismatch.")
                name = f"frames/frame_{count:06d}.png"
                write_image(output / name, image)
                image_hashes[name] = sha256(output / name)
                writer.writerow([count, format(times[count], ".17g"), name])
                count += 1
            if count != len(times):
                raise ValueError("Decoded frames differ from timestamp count.")
    finally:
        capture.release()
    (output / "camera.yaml").write_text(text, encoding="utf-8")
    if {key: sha256(value) for key, value in inputs.items()} != hashes:
        raise ValueError("Input changed during preparation.")
    report = {"protocol": "orbslam3_native_hosttime_v1", "frames": count, "host_span_s": float(times[-1]),
              "input_paths": {key: str(value) for key, value in inputs.items()}, "input_sha256": hashes,
              "image_sha256": image_hashes, "frames_sha256": sha256(output / "frames.csv"),
              "settings_sha256": sha256(output / "camera.yaml"), "pixels": "raw decoded BGR; lossless PNG; no resize, mask or undistortion",
              "intrinsics": "original OpenCV principal point; no geometric +0.5 offset", "mapping_approved": False}
    write_json(output / "sequence.json", report)
    return report


def tracking_summary(rows):
    """Count only state OK, keeping discontinuities and reset generations separate."""
    segments, durations, states, groups, previous = [], [], Counter(), set(), None
    for index, row in enumerate(rows):
        if int(row["frame_index"]) != index:
            raise ValueError("Tracking rows must be contiguous and complete.")
        stamp = float(row["timestamp_s"])
        if not np.isfinite(stamp) or (previous is not None and stamp <= previous):
            raise ValueError("Tracking time must strictly increase.")
        previous = stamp
        milliseconds = float(row["tracking_ms"])
        if not np.isfinite(milliseconds) or milliseconds < 0:
            raise ValueError("Invalid tracking duration.")
        durations.append(milliseconds)
        state = int(row["tracking_state"])
        states[state] += 1
        if state != 2:
            continue
        if row["map_generation"] == "":
            raise ValueError("Tracked frames require a reset generation.")
        key = (int(row["map_id"]), int(row["map_generation"]))
        T = np.array([float(row[f"Tcw{r}{c}"]) for r in range(4) for c in range(4)]).reshape(4, 4)
        if not np.isfinite(T).all() or not np.allclose(T[3], [0, 0, 0, 1], atol=1e-5) or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-4) or np.linalg.det(T[:3, :3]) < 0:
            raise ValueError("Invalid tracked rigid pose.")
        groups.add(key)
        if segments and segments[-1]["end_frame"] == index - 1 and tuple(segments[-1]["map"]) == key:
            segments[-1].update(end_frame=index, end_s=stamp)
        else:
            segments.append({"start_frame": index, "end_frame": index, "start_s": stamp, "end_s": stamp, "map": list(key)})
    if not rows:
        raise ValueError("Empty tracking output.")
    ms = np.asarray(durations)
    return {"frames": len(rows), "ok_pose_frames": states[2], "ok_fraction": states[2] / len(rows),
            "state_counts": dict(states), "map_generations": len(groups), "segments": segments,
            "longest_contiguous_frames": max((x["end_frame"] - x["start_frame"] + 1 for x in segments), default=0),
            "longest_contiguous_s": max((x["end_s"] - x["start_s"] for x in segments), default=0),
            "tracking_ms_median": float(np.median(ms[1:])), "tracking_ms_p95": float(np.percentile(ms[1:], 95)),
            "tracking_only_fps": float(1000 * len(ms) / ms.sum()), "mapping_approved": False,
            "limitations": ["State OK is native tracking consensus, not ground-truth pose accuracy.",
                            "Online poses within an atlas can change gauge after loop corrections; final per-map exports are separate.",
                            "Different reset generations are never joined.", "Tracking time excludes loading, display and segmentation."]}


def analyze(sequence: Path, run: Path):
    sequence, run = Path(sequence), Path(run)
    manifest = read_json(sequence / "sequence.json")
    if sha256(sequence / "frames.csv") != manifest["frames_sha256"] or sha256(sequence / "camera.yaml") != manifest["settings_sha256"]:
        raise ValueError("Prepared manifest or settings changed.")
    for name, expected in manifest["image_sha256"].items():
        if sha256(sequence / name) != expected:
            raise ValueError(f"Prepared image changed: {name}")
    with (run / "tracking.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    with (sequence / "frames.csv").open(newline="", encoding="utf-8") as stream:
        frames = list(csv.DictReader(stream))
    native = read_json(run / "run.json")
    if not native["completed"] or len(rows) != manifest["frames"] or len(frames) != len(rows) or native["frames"] != len(rows):
        raise ValueError("Incomplete native tracking output.")
    if not all(abs(float(a["timestamp_s"]) - float(b["timestamp_s"])) < 1e-9 for a, b in zip(rows, frames)):
        raise ValueError("Native timestamps do not match input.")
    summary = tracking_summary(rows)
    if native["ok_frames"] != summary["ok_pose_frames"]:
        raise ValueError("Native pose count disagrees with tracking output.")
    summary.update(input_sha256=manifest["input_sha256"], native_run=native,
                   tracking_sha256=sha256(run / "tracking.csv"), settings_sha256=manifest["settings_sha256"])
    write_json(run / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    for key in ("video", "timestamps", "calibration", "output"):
        p.add_argument(f"--{key}", type=Path, required=True)
    p = sub.add_parser("analyze")
    p.add_argument("--sequence", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    args = vars(parser.parse_args())
    command = args.pop("command")
    report = prepare(**args) if command == "prepare" else analyze(**args)
    print({key: value for key, value in report.items() if key not in ("image_sha256", "segments")})


if __name__ == "__main__":
    main()
