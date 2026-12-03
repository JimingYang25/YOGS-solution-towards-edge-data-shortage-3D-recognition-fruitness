import io
import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

from segment_gaussian import native_tracking as module


def reply(index=0, ns=1000, **changes):
    row = {"type": "pose", "frame_id": index, "host_monotonic_ns": ns, "timestamp_s": (ns-1000)/1e9,
           "tracking_state": 2, "map_id": 0, "map_generation": 0, "map_change_index": 0,
           "big_change_index": 0, "tracking_ms": 7.0, "world_to_camera": np.eye(4).ravel().tolist(),
           "mapping_approved": False}
    row.update(changes)
    return row


def test_pose_reply_preserves_identity_and_separates_reset_and_correction():
    first = module.validate_pose(reply(), 0, 1000, 1000)
    revised = module.validate_pose(reply(3, 2000, map_change_index=1), 3, 2000, 1000, first)
    assert revised["revision_changed"] and not revised["coordinate_reset"]
    reset = module.validate_pose(reply(5, 3000, map_generation=4), 5, 3000, 1000, revised)
    assert reset["coordinate_reset"] and not reset["revision_changed"]
    assert reset["map_id"] == revised["map_id"]  # clear/reinitialize can reuse a native map ID.
    assert reset["world_to_camera"] == np.eye(4).tolist()
    assert not reset["pose_history_valid"] and not reset["mapping_approved"]
    lost = module.validate_pose(reply(tracking_state=3, world_to_camera=None), 0, 1000, 1000)
    assert lost["status"] == "lost" and lost["world_to_camera"] is None


@pytest.mark.parametrize("changes", [
    {"frame_id": 1}, {"host_monotonic_ns": 1001}, {"timestamp_s": .1},
    {"tracking_ms": float("nan")}, {"tracking_ms": True}, {"timestamp_s": False}, {"map_generation": None}, {"map_id": True},
    {"tracking_state": 3}, {"mapping_approved": True},
    {"world_to_camera": [float("nan")]*16},
    {"world_to_camera": np.diag([-1, 1, 1, 1]).ravel().tolist()},
])
def test_native_reply_rejects_invalid_or_mismatched_data(changes):
    with pytest.raises(ValueError):
        module.validate_pose(reply(**changes), 0, 1000, 1000)


@pytest.fixture
def native(tmp_path, monkeypatch):
    root = tmp_path / "project"
    code = root / "src/segment_gaussian/native_tracking.py"
    code.parent.mkdir(parents=True)
    launcher = root / ".runtime/orbslam3_build/stream.sh"
    launcher.parent.mkdir(parents=True)
    launcher.write_text("# test launcher\n")
    monkeypatch.setattr(module, "__file__", str(code))
    monkeypatch.setattr(module, "linux_path", lambda path: str(path))
    calibration = root / "calibration.json"
    calibration.write_text(json.dumps({"camera_matrix": [[365, 0, 335.9], [0, 365, 211.4], [0, 0, 1]],
                                       "distortion_coefficients": [.065, -.075, 0, 0, 0], "image_size_px": [640, 480]}))
    tracker = module.NativeTracker(calibration, root / "guidance.jsonl", 20)
    yield tracker
    tracker.close()


class FakeProcess:
    def __init__(self, rows):
        self.stdin = io.BytesIO()
        self.stdout = io.BytesIO(b"".join(json.dumps(row).encode()+b"\n" for row in rows))
        self.returncode = None
    def poll(self): return self.returncode
    def kill(self): self.returncode = -1
    def wait(self, timeout=None): self.returncode = 0; return 0


def test_binary_transport_keeps_unprocessed_bgr_and_host_identity(native, monkeypatch):
    rows = [{"type": "starting", "protocol": module.PROTOCOL, "pid": 23456},
            {"type": "ready", "protocol": module.PROTOCOL}, reply(7), {"type": "closed"}]
    process = FakeProcess(rows)
    monkeypatch.setattr(module.subprocess, "Popen", lambda *args, **kwargs: process)
    native.start()
    raw = np.arange(480*640*3, dtype=np.uint8).reshape(480, 640, 3)
    untouched = raw.copy()
    result = native.process_frame(7, 1000, raw)
    assert process.stdin.getvalue() == module.HEADER.pack(7, 1000, 640, 480, raw.nbytes)+raw.tobytes()
    np.testing.assert_array_equal(raw, untouched)
    assert result["frame_id"] == 7 and result["host_monotonic_ns"] == 1000
    with pytest.raises(ValueError, match="increase"):
        native.process_frame(7, 2000, raw)
    assert native.close()
    assert process.poll() == 0


def test_deadline_kills_only_the_known_native_group(native, monkeypatch):
    process = FakeProcess([])
    native.process, native.pid = process, 23456
    commands = []
    monkeypatch.setattr(module.subprocess, "run", lambda command, **kwargs: commands.append(command))
    native.deadline = time.monotonic()-1
    native._watch()
    assert native.failure == "Native worker deadline exceeded"
    assert process.poll() == -1
    assert commands == [["wsl", "-d", "Ubuntu-24.04", "--", "/bin/kill", "-KILL", "--", "-23456"]]


def test_native_cleanup_failure_is_reported(native):
    native.process = FakeProcess([{"type": "unexpected"}])
    assert native.close()
    assert "cleanup failed" in native.failure
    assert native.process.poll() is not None


def test_map_reset_feedback_keeps_previous_coordinates_separate():
    from segment_gaussian.capture_guidance import capture_advice
    raw = np.random.default_rng(3).integers(20, 235, (480, 640, 3), np.uint8)
    row = {"world_to_camera": np.eye(4).tolist(), "coordinate_reset": True}
    message, color, _ = capture_advice(raw, row, .01)
    assert "separate" in message and color == (0, 200, 255)


def test_protocol_rejects_truncated_and_unexpected_lines(native):
    for content in (b"", b'{"type":"pose"}', b'{"type":"ready"}\n', b'x'*16385):
        native.process = SimpleNamespace(stdout=io.BytesIO(content), poll=lambda: 0, stdin=io.BytesIO())
        with pytest.raises((ValueError, RuntimeError)):
            native._read("pose")
