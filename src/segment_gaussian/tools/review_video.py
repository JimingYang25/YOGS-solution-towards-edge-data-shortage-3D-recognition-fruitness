"""Review a recorded clip using capture timestamps rather than AVI playback time."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np

from ..io import new_output, read_json, sha256, write_image, write_json


def read_timestamps(path: Path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) < 2:
        raise ValueError("Review requires at least two timestamped frames.")
    try:
        indices = np.array([int(row["video_frame_index"]) for row in rows], dtype=np.int64)
        capture = np.array([int(row["capture_frame_index"]) for row in rows], dtype=np.int64)
        clocks = np.array([int(row["host_monotonic_ns"]) for row in rows], dtype=np.int64)
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError("Invalid capture timestamp CSV.") from error
    if not np.array_equal(indices, np.arange(len(rows))):
        raise ValueError("Video frame indices must be contiguous, starting at zero.")
    if np.any(capture < 0) or np.any(np.diff(capture) <= 0):
        raise ValueError("Capture indices must be nonnegative and strictly increasing.")
    if np.any(clocks < 0) or np.any(np.diff(clocks) <= 0):
        raise ValueError("Host monotonic timestamps must be nonnegative and strictly increasing.")
    return (clocks - clocks[0]).astype(np.float64) / 1e9


class FlowProbe:
    """Raw-image 2D track diagnostics; feature IDs are not 3D landmark IDs."""

    def __init__(self):
        self.previous = None
        self.uv = np.empty((0, 2), dtype=np.float32)
        self.ids = np.empty(0, dtype=np.int64)
        self.next_id = 0
        self.orb = cv2.ORB_create(nfeatures=1500)

    def update(self, frame):
        from ..localization import track_map_points

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        before = len(self.ids)
        has_previous = self.previous is not None
        if has_previous:
            self.uv, self.ids = track_map_points(self.previous, gray, self.uv, self.ids)
        survived = len(self.ids)
        overlay = frame.copy()
        for uv in self.uv[::max(1, survived // 200)]:
            cv2.circle(overlay, tuple(np.rint(uv - 0.5).astype(int)), 2, (0, 255, 0), 1)
        added = 0
        if survived < 300:
            mask = np.full(gray.shape, 255, dtype=np.uint8)
            for uv in self.uv:
                cv2.circle(mask, tuple(np.rint(uv - 0.5).astype(int)), 12, 0, -1)
            keypoints = self.orb.detect(gray, mask)[:1500 - survived]
            if keypoints:
                new_uv = np.array([point.pt for point in keypoints], dtype=np.float32) + 0.5
                added = len(new_uv)
                self.uv = np.concatenate((self.uv, new_uv))
                self.ids = np.concatenate((self.ids, np.arange(self.next_id, self.next_id + added)))
                self.next_id += added
        self.previous = gray
        return {
            "previous_features": before, "surviving_tracks": survived, "added_features": added,
            "survival_fraction": survived / before if before else None,
            "fewer_than_30_surviving_tracks": has_previous and survived < 30,
        }, overlay


def review(video: Path, timestamps: Path, calibration: Path, output: Path, *, flow=False):
    inputs = [path.resolve() for path in (video, timestamps, calibration)]
    before = {str(path): sha256(path) for path in inputs}
    seconds = read_timestamps(timestamps)
    width, height = read_json(calibration)["image_size_px"]
    if min(width, height) <= 0:
        raise ValueError("Calibration dimensions must be positive.")
    selected = sorted({int(np.abs(seconds - target).argmin())
                       for target in np.linspace(0, seconds[-1], min(16, len(seconds)))})
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {video}")
        output = new_output(output)
        nominal_fps = float(capture.get(cv2.CAP_PROP_FPS))
        tiles, samples, flow_rows = [], [], []
        probe = FlowProbe() if flow else None
        decoded = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if decoded >= len(seconds):
                raise ValueError("Video has more decoded frames than timestamp rows.")
            if frame.shape != (height, width, 3):
                raise ValueError(f"Frame {decoded} does not match calibration size {width}x{height}.")
            display = frame
            if probe is not None:
                observation, display = probe.update(frame)
                flow_rows.append({"video_frame_index": decoded,
                                  "elapsed_host_seconds": float(seconds[decoded]), **observation})
            if decoded in selected:
                name = f"frame_{decoded:06d}.png"
                write_image(output / name, frame)
                samples.append({"video_frame_index": decoded,
                                "elapsed_host_seconds": float(seconds[decoded]), "image": name})
                if flow:
                    overlay_name = f"flow_{decoded:06d}.png"
                    write_image(output / overlay_name, display)
                    samples[-1]["flow_overlay"] = overlay_name
                tile = cv2.resize(display, (320, round(height * 320 / width)), interpolation=cv2.INTER_AREA)
                tile = cv2.copyMakeBorder(tile, 48 if flow else 24, 0, 0, 0,
                                          cv2.BORDER_CONSTANT, value=(0, 0, 0))
                cv2.putText(tile, f"frame {decoded} | host +{seconds[decoded]:.2f}s", (5, 17),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                if flow:
                    cv2.putText(tile, f"survived {observation['surviving_tracks']} | added {observation['added_features']}",
                                (5, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
                tiles.append(tile)
            decoded += 1
        if decoded != len(seconds):
            raise ValueError(f"Decoded {decoded} frames, but found {len(seconds)} timestamp rows.")
    finally:
        capture.release()
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.concatenate([np.concatenate(tiles[i:i + 4], axis=1)
                            for i in range(0, len(tiles), 4)], axis=0)
    write_image(output / "contact_sheet.png", sheet)
    gaps_ms = np.diff(seconds) * 1000
    if before != {str(path): sha256(path) for path in inputs}:
        raise ValueError("Recording, timestamps or calibration changed during review.")
    report = {
        "schema_version": 1, "decoded_frames": decoded, "image_size_px": [width, height],
        "host_timestamp_span_seconds": float(seconds[-1]),
        "mean_host_cadence_fps": (decoded - 1) / float(seconds[-1]),
        "frame_interval_ms": {"median": float(np.median(gaps_ms)),
                              "p95": float(np.percentile(gaps_ms, 95)), "max": float(gaps_ms.max())},
        "avi_nominal_fps": nominal_fps if math.isfinite(nominal_fps) and nominal_fps > 0 else None,
        "timestamp_source": "Host receipt after camera.read(), not sensor exposure time",
        "input_sha256": before, "inputs_unchanged": True, "samples": samples,
        "contact_sheet": "contact_sheet.png", "segmentation_performed": False,
        "poses_estimated": False, "suitable_for_reconstruction": "Requires visual and geometric review",
    }
    if flow:
        with (output / "flow.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(flow_rows[0]))
            writer.writeheader()
            writer.writerows(flow_rows)
        transitions = flow_rows[1:]
        report["flow"] = {
            "protocol": "Full raw RGB grayscale; ORB detection; forward/backward LK <=1px",
            "max_features": 1500, "replenish_below": 300,
            "counting": "Surviving tracks counted BEFORE replenishment; first frame excluded from transitions",
            "transitions": len(transitions),
            "transitions_below_30_surviving_tracks": sum(row["fewer_than_30_surviving_tracks"] for row in transitions),
            "minimum_surviving_tracks": min(row["surviving_tracks"] for row in transitions),
            "median_surviving_tracks": float(np.median([row["surviving_tracks"] for row in transitions])),
            "observations": "flow.csv",
            "limitation": "2D consistency only; moving objects can pass; no PnP, static-scene consensus or pose acceptance",
            "review_code_sha256": sha256(Path(__file__)),
            "tracker_code_sha256": sha256(Path(__file__).resolve().parents[1] / "localization.py"),
        }
    write_json(output / "review_report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "timestamps", "calibration", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--flow", action="store_true", help="Measure 2D feature survival, without estimating poses")
    args = parser.parse_args()
    report = review(args.video, args.timestamps, args.calibration, args.output, flow=args.flow)
    print(f"Decoded: {report['decoded_frames']} frames; host span: "
          f"{report['host_timestamp_span_seconds']:.3f}s; "
          f"host cadence: {report['mean_host_cadence_fps']:.3f} FPS")
    if args.flow:
        stats = report["flow"]
        print(f"2D transitions below 30 surviving tracks: "
              f"{stats['transitions_below_30_surviving_tracks']}/{stats['transitions']}; "
              f"minimum {stats['minimum_surviving_tracks']}, median {stats['median_surviving_tracks']:.1f}")
    print(f"Review: {args.output.resolve() / 'contact_sheet.png'}")


if __name__ == "__main__":
    main()
