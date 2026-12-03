"""Strict binary connection to the isolated headless ORB-SLAM3 worker."""
import json
import math
import struct
import subprocess
from pathlib import Path
from threading import Event, Thread
from time import monotonic

import numpy as np

from .io import read_json, sha256
from .tools.orbslam3_baseline import settings_text


PROTOCOL = "orbslam3_stream_v1"
HEADER = struct.Struct("<QQIIQ")


def linux_path(path):
    path = Path(path).resolve()
    if len(path.drive) != 2 or path.drive[1] != ":":
        raise ValueError("Native capture currently requires a local Windows drive path")
    return f"/mnt/{path.drive[0].lower()}/{path.as_posix()[3:]}"


def validate_pose(row, index, received_ns, first_ns, previous=None):
    """Reject mismatched replies and conservatively label coordinate revisions."""
    if row.get("type") != "pose" or row.get("frame_id") != index or row.get("host_monotonic_ns") != received_ns:
        raise ValueError("Native reply does not match its submitted frame")
    for key in ("frame_id", "host_monotonic_ns", "tracking_state", "map_id", "map_generation", "map_change_index", "big_change_index"):
        value = row.get(key)
        if type(value) is not int or (key != "tracking_state" and value < 0):
            raise ValueError(f"Invalid native integer: {key}")
    if row["tracking_state"] not in (-1, 0, 1, 2, 3, 4, 5) or row.get("mapping_approved") is not False:
        raise ValueError("Invalid native tracking state or mapping approval")
    stamp, cost = row.get("timestamp_s"), row.get("tracking_ms")
    if type(stamp) not in (int, float) or not math.isfinite(stamp) or abs(stamp-(received_ns-first_ns)/1e9) > 1e-9:
        raise ValueError("Native reply timestamp disagrees with host receipt")
    if type(cost) not in (int, float) or not math.isfinite(cost) or cost < 0:
        raise ValueError("Invalid native processing time")
    pose = row.get("world_to_camera")
    if row["tracking_state"] == 2:
        T = np.asarray(pose, dtype=float)
        if T.shape != (16,):
            raise ValueError("Native tracked pose must have sixteen row-major entries")
        T = T.reshape(4, 4)
        if not np.isfinite(T).all() or not np.allclose(T[3], [0, 0, 0, 1], atol=1e-6):
            raise ValueError("Invalid native homogeneous pose")
        R = T[:3, :3]
        if not np.allclose(R.T @ R, np.eye(3), atol=1e-4) or not np.isclose(np.linalg.det(R), 1, atol=1e-4):
            raise ValueError("Native pose rotation is not rigid")
        pose = T.tolist()
    elif pose is not None:
        raise ValueError("Failed native states must not contain a pose")
    key = (row["map_id"], row["map_generation"])
    old_key = None if previous is None else (previous["map_id"], previous["map_generation"])
    coordinate_reset = old_key is not None and key != old_key
    revision_changed = (previous is not None and not coordinate_reset and
                        (row["map_change_index"], row["big_change_index"]) !=
                        (previous["map_change_index"], previous["big_change_index"]))
    return dict(row, world_to_camera=pose, backend="orbslam3",
                status="tracking" if pose is not None else "lost" if row["tracking_state"] in (3, 4, 5) else "initializing",
                coordinate_reset=coordinate_reset, revision_changed=revision_changed,
                pose_history_valid=False, mapping_approved=False)


class NativeTracker:
    """One request in flight; watchdog bounds blocked native reads and writes."""
    def __init__(self, calibration, output, fps):
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Native nominal FPS must be finite and positive")
        self.output = Path(output)
        self.settings = self.output.with_suffix(".camera.yaml")
        with self.settings.open("x", encoding="utf-8") as stream:
            stream.write(settings_text(read_json(calibration), np.array([0.0, 1.0 / fps])))
        self.stderr_path = self.output.with_suffix(".native.log")
        self.launcher = Path(__file__).resolve().parents[2] / ".runtime/orbslam3_build/stream.sh"
        if not self.launcher.is_file():
            raise FileNotFoundError("Build the native ORB-SLAM3 streaming worker first")
        self.metadata = {"backend": "orbslam3", "protocol": PROTOCOL, "nominal_fps": fps,
                         "settings_sha256": sha256(self.settings), "launcher_sha256": sha256(self.launcher),
                         "pose_history_valid": False, "mapping_approved": False}
        self.process = None
        self.pid = None
        self.deadline = None
        self.stop = Event()
        self.monitor = None
        self.stderr = None
        self.failure = None
        self.first_ns = None
        self.previous = None

    def _abort(self):
        if self.stop.is_set():
            return
        self.stop.set()
        if self.pid is not None:
            try:
                subprocess.run(["wsl", "-d", "Ubuntu-24.04", "--", "/bin/kill", "-KILL", "--", f"-{self.pid}"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3)
            except (OSError, subprocess.TimeoutExpired):
                pass
        if self.process is not None and self.process.poll() is None:
            self.process.kill()

    def _watch(self):
        while not self.stop.wait(.1):
            if self.deadline is not None and monotonic() > self.deadline:
                self.failure = "Native worker deadline exceeded"
                self._abort()
                return

    def _read(self, expected):
        line = self.process.stdout.readline(16385)
        if not line or len(line) > 16384 or not line.endswith(b"\n"):
            raise RuntimeError(self.failure or "Native worker closed or returned an invalid protocol line; inspect native log")
        row = json.loads(line)
        if not isinstance(row, dict) or row.get("type") != expected:
            raise ValueError("Unexpected native protocol response")
        return row

    def start(self):
        self.stderr = self.stderr_path.open("xb")
        self.process = subprocess.Popen(["wsl", "-d", "Ubuntu-24.04", "--", "bash", linux_path(self.launcher), linux_path(self.settings)],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr)
        self.deadline = monotonic() + 60
        self.monitor = Thread(target=self._watch, daemon=True)
        self.monitor.start()
        starting = self._read("starting")
        if starting.get("protocol") != PROTOCOL or type(starting.get("pid")) is not int or starting["pid"] <= 1:
            raise ValueError("Invalid native startup identity")
        self.pid = starting["pid"]
        if self._read("ready").get("protocol") != PROTOCOL:
            raise ValueError("Unsupported native streaming protocol")
        self.deadline = None

    def process_frame(self, index, received_ns, raw):
        if type(index) is not int or type(received_ns) is not int or not (0 <= index < 2**64 and 0 <= received_ns < 2**64):
            raise ValueError("Native frame identity must be an unsigned 64-bit integer")
        if raw.dtype != np.uint8 or raw.shape != (480, 640, 3):
            raise ValueError("Native frame must be unprocessed uint8 640x480 BGR")
        if self.previous is not None and (index <= self.previous["frame_id"] or received_ns <= self.previous["host_monotonic_ns"]):
            raise ValueError("Native frame identities and timestamps must increase")
        if self.first_ns is None:
            self.first_ns = received_ns
        self.deadline = monotonic() + 5
        self.process.stdin.write(HEADER.pack(index, received_ns, 640, 480, raw.nbytes))
        self.process.stdin.write(raw.tobytes())
        self.process.stdin.flush()
        row = validate_pose(self._read("pose"), index, received_ns, self.first_ns, self.previous)
        self.previous = row
        self.deadline = None
        return row

    def close(self):
        try:
            if self.process is not None and self.process.poll() is None and not self.stop.is_set():
                self.deadline = monotonic() + 7
                self.process.stdin.close()
                self._read("closed")
                if self.process.wait(timeout=1) != 0:
                    raise RuntimeError("Native worker exited unsuccessfully")
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
            self.failure = self.failure or f"Native worker cleanup failed: {exc}"
            self._abort()
        finally:
            self.stop.set()
            if self.monitor is not None:
                self.monitor.join(timeout=4)
            if self.process is not None:
                if self.process.poll() is None:
                    try:
                        self.process.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        self.failure = self.failure or "Native process did not exit after termination"
                if self.process.poll() not in (None, 0):
                    self.failure = self.failure or "Native worker exited unsuccessfully"
                for stream in (self.process.stdin, self.process.stdout):
                    try:
                        stream.close()
                    except OSError:
                        pass
            if self.stderr is not None:
                self.stderr.close()
        return self.process is None or self.process.poll() is not None
