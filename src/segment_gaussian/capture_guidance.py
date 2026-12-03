"""Bounded asynchronous capture advice. This does not approve target masks or poses."""
import json
from pathlib import Path
from threading import Condition, Event, Thread
from time import perf_counter_ns

import cv2
import numpy as np

from .frontend import PoseFrontend
from .io import sha256
from .keyframes import GateConfig, image_quality
from .tools.replay_frontend import YoloPersonExclusion, calibration_maps, json_safe


def capture_advice(frame, row=None, age_s=None, error=None):
    quality = image_quality(frame)
    if error:
        return "Guidance failed; raw recording still available", (0, 0, 255), quality
    if quality["sharpness"] < GateConfig().min_sharpness:
        return "Too blurred: slow down and hold steady", (0, 0, 255), quality
    if quality["clipped_fraction"] > GateConfig().max_clipped_fraction:
        return "Exposure clipped: reduce glare or adjust lighting", (0, 0, 255), quality
    if row is None:
        return "Initializing: move sideways slowly", (0, 200, 255), quality
    if age_s is None or age_s > 1:
        return "Guidance delayed: hold steady", (0, 200, 255), quality
    if row.get("coordinate_reset"):
        return "New map: previous coordinates are separate", (0, 200, 255), quality
    if row.get("world_to_camera") is not None:
        return "Pose candidate: continue a slow sideways arc", (0, 200, 0), quality
    if row.get("status") == "lost":
        return "Tracking lost: return toward the last view", (0, 0, 255), quality
    return "Need shared features: keep textured background visible", (0, 200, 255), quality


class CaptureGuidance:
    """One active frame and one replaceable pending frame; raw capture never waits."""
    def __init__(self, calibration, model, output, backend="orbslam3", fps=30):
        self.size, K, self.mx, self.my, self.support = calibration_maps(calibration)
        self.backend = backend
        self.native = None
        if backend == "orbslam3":
            from .native_tracking import NativeTracker
            if self.size != (640, 480):
                raise ValueError("The native stream currently requires calibrated 640x480 input")
            self.native = NativeTracker(calibration, output, fps)
            self.metadata = dict(self.native.metadata, segmentation_used_for_poses=False)
        elif backend == "custom":
            self.exclude = YoloPersonExclusion(model)
            self.frontend = PoseFrontend(K, self.size, sha256(model), allow_low_baseline_keyframes=True)
            self.metadata = {"backend": "custom", "model_sha256": sha256(model),
                             "allow_low_baseline_keyframes": True, "segmentation_used_for_poses": True}
        else:
            raise ValueError("Unknown guidance backend")
        self.output = Path(output)
        self.condition = Condition()
        self.pending = self.result = self.error = None
        self.stopping = False
        self.ready = Event()
        self.submitted = self.replaced = self.processed = self.discarded_on_close = 0
        self.last_submission = None
        self.thread = Thread(target=self._run, name="capture-guidance", daemon=True)

    def start(self):
        self.thread.start()

    def submit(self, index, received_ns, raw, *, arrival_ns=None):
        if type(index) is not int or type(received_ns) is not int or index < 0 or received_ns < 0:
            raise ValueError("Guidance frame identities must be nonnegative integers")
        if raw.dtype != np.uint8 or raw.shape != (self.size[1], self.size[0], 3):
            raise ValueError("Guidance requires calibrated native uint8 BGR frames")
        with self.condition:
            if self.last_submission is not None and (index <= self.last_submission[0] or received_ns <= self.last_submission[1]):
                raise ValueError("Guidance frame identities and timestamps must increase")
            if not self.stopping and self.error is None:
                self.submitted += 1
                self.replaced += self.pending is not None
                self.last_submission = (index, received_ns)
                self.pending = (index, received_ns, raw.copy(), received_ns if arrival_ns is None else arrival_ns)
                self.condition.notify_all()

    def snapshot(self):
        with self.condition:
            return self.result, self.error

    def statistics(self):
        with self.condition:
            return {"backend": self.backend, "submitted": self.submitted, "processed": self.processed,
                    "replaced_pending": self.replaced, "discarded_on_close": self.discarded_on_close,
                    "pending_frame_capacity": 1, "mapping_approved": False, "error": self.error}

    def close(self):
        with self.condition:
            self.stopping = True
            self.discarded_on_close += self.pending is not None
            self.pending = None
            self.condition.notify_all()
        if self.thread.ident is not None:
            self.thread.join(timeout=8)
            if self.thread.is_alive() and self.native is not None:
                self.native._abort()
                self.thread.join(timeout=5)
        return not self.thread.is_alive()

    def _run(self):
        try:
            if self.native is not None:
                self.native.start()
            self.ready.set()
            with self.output.open("x", encoding="utf-8") as stream:
                while True:
                    with self.condition:
                        self.condition.wait_for(lambda: self.pending is not None or self.stopping)
                        if self.stopping:
                            return
                        index, received_ns, raw, arrival_ns = self.pending
                        self.pending = None
                    started = perf_counter_ns()
                    if self.native is not None:
                        row = self.native.process_frame(index, received_ns, raw)
                    else:
                        excluded = self.exclude(raw)
                        frame = cv2.remap(raw, self.mx, self.my, cv2.INTER_LINEAR)
                        allowed = self.support & (cv2.remap((~excluded).astype(np.float32),
                                                   self.mx, self.my, cv2.INTER_LINEAR) >= 1-1e-6)
                        row = json_safe(self.frontend.process(index, received_ns / 1e9, frame, allowed))
                        row.update(person_excluded_pixels=int(excluded.sum()), backend="custom")
                    completed_ns = perf_counter_ns()
                    row.update(host_monotonic_ns=received_ns, arrival_monotonic_ns=arrival_ns, completed_monotonic_ns=completed_ns,
                               processing_ms=(completed_ns-started)/1e6,
                               arrival_to_result_ms=(completed_ns-arrival_ns)/1e6, mapping_approved=False)
                    with self.condition:
                        self.processed += 1
                        row.update(replaced_pending=self.replaced, submitted_frames=self.submitted)
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
                        stream.flush()
                        self.result = row
                        self.condition.notify_all()
        except Exception as exc:
            with self.condition:
                self.error = f"{type(exc).__name__}: {exc}"
                self.condition.notify_all()
        finally:
            if self.native is not None:
                if not self.native.close() or self.native.failure:
                    with self.condition:
                        self.error = self.error or self.native.failure or "Native worker cleanup failed"
            self.ready.set()
