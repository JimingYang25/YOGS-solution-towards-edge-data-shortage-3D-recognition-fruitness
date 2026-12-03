import json
from pathlib import Path
from threading import Event

import cv2
import numpy as np
import pytest

from segment_gaussian import capture_guidance as module


def sharp_frame(size=64):
    return np.random.default_rng(3).integers(50, 201, (size, size, 3), dtype=np.uint8)


@pytest.mark.parametrize("row,age,expected", [
    (None, None, "Initializing"),
    ({"world_to_camera": np.eye(4), "status": "tracking"}, .1, "Pose candidate"),
    ({"world_to_camera": np.eye(4), "status": "tracking"}, 1.01, "Guidance delayed"),
    ({"world_to_camera": None, "status": "lost"}, .1, "Tracking lost"),
    ({"world_to_camera": None, "status": "initializing"}, .1, "Need shared features"),
])
def test_advice_distinguishes_candidates_stale_results_and_missing_support(row, age, expected):
    text, _, _ = module.capture_advice(sharp_frame(), row, age)
    assert text.startswith(expected)


def test_current_quality_overrides_old_candidate_and_failure_is_explicit():
    row = {"world_to_camera": np.eye(4), "status": "tracking"}
    frame = np.full((64, 64, 3), 100, np.uint8)
    assert "blurred" in module.capture_advice(frame, row, .1)[0]
    clipped = np.repeat(((np.indices((64, 64)).sum(axis=0) % 2)*255).astype(np.uint8)[..., None], 3, 2)
    assert "clipped" in module.capture_advice(clipped, row, .1)[0]
    assert "failed" in module.capture_advice(sharp_frame(), row, .1, "Broken model")[0]


@pytest.fixture
def worker_setup(monkeypatch, tmp_path):
    y, x = np.mgrid[:64, :64].astype(np.float32)
    monkeypatch.setattr(module, "calibration_maps", lambda _: (
        (64, 64), np.eye(3), x, y, np.ones((64, 64), bool)))
    monkeypatch.setattr(module, "YoloPersonExclusion", lambda _: lambda f: np.zeros(f.shape[:2], bool))
    model = tmp_path / "model.pt"
    model.write_bytes(b"test model")
    return model


def test_worker_replaces_pending_frame_copies_pixels_and_logs_provenance(monkeypatch, tmp_path, worker_setup):
    entered, release, last = Event(), Event(), Event()
    calls = []

    class Frontend:
        def __init__(self, *args, **kwargs):
            pass

        def process(self, index, timestamp, frame, allowed):
            calls.append((index, timestamp, frame.copy()))
            assert allowed.all()
            if index == 0:
                entered.set()
                assert release.wait(3)
            if index == 2:
                last.set()
            return {"frame_id": index, "world_to_camera": None, "status": "initializing"}

    monkeypatch.setattr(module, "PoseFrontend", Frontend)
    log = tmp_path / "guidance.jsonl"
    worker = module.CaptureGuidance(None, worker_setup, log, backend="custom")
    frame = sharp_frame()
    original = frame.copy()
    worker.start()
    try:
        worker.submit(0, 1_000_000_000, frame)
        assert entered.wait(3)
        worker.submit(1, 2_000_000_000, frame)
        worker.submit(2, 3_000_000_000, frame)
        frame[:] = 0
        release.set()
        assert last.wait(3)
    finally:
        release.set()
        assert worker.close()
    assert [c[0] for c in calls] == [0, 2]
    assert calls[-1][1] == 3.0
    np.testing.assert_array_equal(calls[-1][2], original)
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert [r["frame_id"] for r in rows] == [0, 2]
    assert all(r["mapping_approved"] is False for r in rows)
    assert rows[-1]["host_monotonic_ns"] == 3_000_000_000
    row, error = worker.snapshot()
    assert row["frame_id"] == 2 and error is None
    assert worker.pending is None


def test_worker_surfaces_inference_error_and_stops(monkeypatch, tmp_path, worker_setup):
    class BrokenFrontend:
        def __init__(self, *args, **kwargs):
            pass

        def process(self, *args):
            raise ValueError("injected inference error")

    monkeypatch.setattr(module, "PoseFrontend", BrokenFrontend)
    worker = module.CaptureGuidance(None, worker_setup, tmp_path / "guidance.jsonl", backend="custom")
    with pytest.raises(ValueError):
        worker.submit(0, 1, np.zeros((32, 32, 3), np.uint8))
    worker.submit(0, 1, sharp_frame())
    worker.start()
    worker.thread.join(timeout=3)
    assert not worker.thread.is_alive()
    row, error = worker.snapshot()
    assert row is None and "injected inference error" in error
    assert worker.close()


def test_guided_recorder_saves_raw_pixels_timestamps_and_cleans_up(monkeypatch, tmp_path):
    from segment_gaussian.tools import capture
    source = sharp_frame(640)[:480].copy()
    written, photos, camera_closed, guide_closed = [], [], [], []

    class Camera:
        def __init__(self, *args):
            pass
        def isOpened(self): return True
        def set(self, *args): return True
        def get(self, *args): return 30.
        def read(self): return True, source.copy()
        def release(self): camera_closed.append(True)

    class Writer:
        def __init__(self, *args): pass
        def isOpened(self): return True
        def write(self, frame): written.append(frame.copy())
        def release(self): pass

    class Guidance:
        metadata = {"backend": "orbslam3"}
        def statistics(self): return {"mapping_approved": False}
        def __init__(self, *args):
            self.size = (640, 480)
            self.frontend = type("Frontend", (), {"model_sha256": "a"*64})()
        def start(self): pass
        def submit(self, *args): pass
        def snapshot(self): return None, None
        def close(self): guide_closed.append(True); return True

    monkeypatch.setattr(module, "CaptureGuidance", Guidance)
    monkeypatch.setattr(cv2, "VideoCapture", Camera)
    monkeypatch.setattr(cv2, "VideoWriter", Writer)
    for name in ["namedWindow", "imshow", "destroyAllWindows"]:
        monkeypatch.setattr(cv2, name, lambda *args: None)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: 1)
    keys = iter([ord("v"), ord("s"), ord("q")])
    monkeypatch.setattr(cv2, "waitKey", lambda *args: next(keys))
    monkeypatch.setattr(cv2, "imwrite", lambda path, image: photos.append(image.copy()) or True)
    calibration, model = tmp_path / "calibration.json", tmp_path / "model.pt"
    calibration.write_text("{}")
    model.write_bytes(b"test")
    monkeypatch.setattr("sys.argv", ["capture", "--output", str(tmp_path / "captures"),
                                  "--calibration", str(calibration), "--model", str(model)])
    capture.main()
    assert len(written) == 2 and len(photos) == 1
    for image in written + photos:
        np.testing.assert_array_equal(image, source)
    session = next((tmp_path / "captures").iterdir())
    metadata = json.loads((session / "session.json").read_text())
    assert metadata["guidance"]["mapping_approved"] is False
    timestamps = (session / "videos/video_001.timestamps.csv").read_text().splitlines()
    assert len(timestamps) == 3
    assert timestamps[1].startswith("0,0,") and timestamps[2].startswith("1,1,")
    assert camera_closed and guide_closed
