import csv

import cv2
import numpy as np
import pytest

from segment_gaussian.io import write_json
from segment_gaussian.tools.orbslam3_baseline import prepare, settings_text, tracking_summary


def calibration():
    return {"image_size_px": [640, 480], "camera_matrix": [[364.6, 0, 335.9], [0, 364.8, 211.4], [0, 0, 1]],
            "distortion_coefficients": [0.065, -0.075, 0.0, 0.0, 0.0]}


def row(index, state=2, generation=0):
    result = {"frame_index": str(index), "timestamp_s": str(index * 0.1), "tracking_state": str(state),
              "map_id": "0", "map_generation": str(generation), "tracking_ms": "2.0"}
    result.update({f"Tcw{r}{c}": str(float(r == c)) if state == 2 else "" for r in range(4) for c in range(4)})
    return result


def test_only_ok_poses_and_contiguous_reset_generations_count():
    rows = [row(0, 1), row(1), row(2), row(3, 3), row(4), row(5, generation=5), row(6, generation=5)]
    report = tracking_summary(rows)
    assert report["ok_pose_frames"] == 5
    assert report["map_generations"] == 2
    assert [(x["start_frame"], x["end_frame"], x["map"]) for x in report["segments"]] == [(1, 2, [0, 0]), (4, 4, [0, 0]), (5, 6, [0, 5])]
    assert report["longest_contiguous_frames"] == 2
    assert report["mapping_approved"] is False


@pytest.mark.parametrize("problem", ["missing_frame", "bad_time", "nonfinite_pose", "reflection", "missing_generation"])
def test_invalid_native_measurements_are_rejected(problem):
    rows = [row(0), row(1)]
    if problem == "missing_frame":
        rows[1]["frame_index"] = "2"
    elif problem == "bad_time":
        rows[1]["timestamp_s"] = "0"
    elif problem == "nonfinite_pose":
        rows[1]["Tcw03"] = "nan"
    elif problem == "reflection":
        rows[1]["Tcw00"] = "-1"
    else:
        rows[1]["map_generation"] = ""
    with pytest.raises(ValueError):
        tracking_summary(rows)


def test_raw_export_preserves_pixels_host_times_and_original_intrinsics(tmp_path, monkeypatch):
    from segment_gaussian.tools import orbslam3_baseline as baseline
    rng = np.random.default_rng(42)
    images = [rng.integers(0, 256, (480, 640, 3), dtype=np.uint8) for _ in range(2)]

    class Capture:
        def __init__(self):
            self.index = 0
            self.closed = False

        def read(self):
            if self.index == len(images):
                return False, None
            image = images[self.index]
            self.index += 1
            return True, image.copy()

        def release(self):
            self.closed = True

    capture = Capture()
    monkeypatch.setattr(baseline.cv2, "VideoCapture", lambda _: capture)
    video, stamps, calib = (tmp_path / name for name in ("clip.avi", "timestamps.csv", "calibration.json"))
    video.write_bytes(b"source untouched")
    stamps.write_text("video_frame_index,capture_frame_index,host_monotonic_ns\n0,47,1000000000\n1,50,1234567890\n", encoding="utf-8")
    write_json(calib, calibration())
    output = tmp_path / "sequence"
    report = prepare(video, stamps, calib, output)
    assert report["frames"] == 2 and capture.closed and report["mapping_approved"] is False
    for index, expected in enumerate(images):
        actual = cv2.imread(str(output / "frames" / f"frame_{index:06d}.png"))
        np.testing.assert_array_equal(actual, expected)
    with (output / "frames.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert float(rows[1]["timestamp_s"]) == 0.23456789
    settings = cv2.FileStorage(str(output / "camera.yaml"), cv2.FILE_STORAGE_READ)
    try:
        assert settings.getNode("Camera1.cx").real() == 335.9
        assert settings.getNode("Camera1.cy").real() == 211.4
        assert settings.getNode("Camera1.k1").real() == 0.065
        assert settings.getNode("Camera.RGB").real() == 0
        assert settings.getNode("Camera.fps").real() == 4
    finally:
        settings.release()
    with pytest.raises(FileExistsError):
        prepare(video, stamps, calib, output)
    assert video.read_bytes() == b"source untouched"


def test_settings_reject_resized_calibration():
    data = calibration()
    data["image_size_px"] = [320, 240]
    with pytest.raises(ValueError):
        settings_text(data, [0.0, 1.0])
