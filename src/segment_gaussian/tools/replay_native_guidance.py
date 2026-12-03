"""Replay a saved capture through the same bounded native worker used by the UI."""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from ..capture_guidance import CaptureGuidance, capture_advice
from ..io import new_output, sha256, write_image, write_json
from .review_video import read_timestamps


def replay(video, timestamps, calibration, output):
    inputs = {"video": Path(video).resolve(), "timestamps": Path(timestamps).resolve(), "calibration": Path(calibration).resolve()}
    before = {name: sha256(path) for name, path in inputs.items()}
    times = read_timestamps(inputs["timestamps"])
    with inputs["timestamps"].open(newline="", encoding="utf-8") as stream:
        source = list(csv.DictReader(stream))
    output = new_output(Path(output))
    worker = CaptureGuidance(inputs["calibration"], None, output / "guidance.jsonl", fps=(len(times)-1)/times[-1])
    camera = cv2.VideoCapture(str(inputs["video"]))
    samples = set(np.linspace(0, len(times)-1, 16, dtype=int))
    previews, late_ms = [], []
    started = time.perf_counter()
    worker.start()
    try:
        if not worker.ready.wait(65) or worker.error:
            raise RuntimeError(worker.error or "Native worker startup timed out")
        startup_s = time.perf_counter()-started
        origin = time.perf_counter()
        for index, stamp in enumerate(times):
            ok, raw = camera.read()
            if not ok or raw.shape != (480, 640, 3):
                raise ValueError("Saved native frame count or dimensions disagree with timestamps")
            delay = origin+stamp-time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            arrived = time.perf_counter_ns()
            late_ms.append(max(0, (arrived/1e9-origin-stamp)*1000))
            identity = int(source[index]["capture_frame_index"])
            host_ns = int(source[index]["host_monotonic_ns"])
            worker.submit(identity, host_ns, raw, arrival_ns=arrived)
            row, error = worker.snapshot()
            if error:
                raise RuntimeError(error)
            if index in samples:
                age = None if row is None else (arrived-row["arrival_monotonic_ns"])/1e9
                text, color, _ = capture_advice(raw, row, age)
                preview = raw.copy()
                cv2.putText(preview, f"video {index} / capture {identity}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1)
                cv2.putText(preview, text, (8, 42), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1)
                if row is not None:
                    detail = f"state {row['tracking_state']} map {row['map_id']}:{row['map_generation']} v{row['map_change_index']} age {age:.3f}s"
                    cv2.putText(preview, detail, (8, 64), cv2.FONT_HERSHEY_SIMPLEX, .43, (255, 255, 255), 1)
                previews.append(preview)
            if (index+1) % 100 == 0:
                print(f"{index+1}/{len(times)} frames through native guidance", flush=True)
        if camera.read()[0]:
            raise ValueError("Saved video contains more frames than its timestamp table")
        with worker.condition:
            if not worker.condition.wait_for(lambda: worker.error or (worker.result is not None and worker.result["frame_id"] == identity), timeout=10):
                raise RuntimeError("Final submitted frame did not finish")
        if worker.error:
            raise RuntimeError(worker.error)
    finally:
        camera.release()
        stopped = worker.close()
    if not stopped or worker.error:
        raise RuntimeError(worker.error or "Native worker did not stop")
    rows = [json.loads(line) for line in (output / "guidance.jsonl").read_text().splitlines()]
    originals = {int(row["capture_frame_index"]): int(row["host_monotonic_ns"]) for row in source}
    assert all(originals[row["frame_id"]] == row["host_monotonic_ns"] and row["mapping_approved"] is False for row in rows)
    assert all(rows[i]["frame_id"] < rows[i+1]["frame_id"] for i in range(len(rows)-1))
    stats = worker.statistics()
    assert stats["submitted"] == stats["processed"]+stats["replaced_pending"]+stats["discarded_on_close"] == len(times)
    after = {name: sha256(path) for name, path in inputs.items()}
    if before != after:
        raise RuntimeError("Capture inputs changed during replay")
    costs = np.array([row["arrival_to_result_ms"] for row in rows])
    groups = sorted({(row["map_id"], row["map_generation"]) for row in rows if row["tracking_state"] == 2})
    summary = dict(stats, startup_s=startup_s, decoded_frames=len(times),
                   native_ok_frames=sum(row["tracking_state"] == 2 for row in rows), map_generations=groups,
                   coordinate_reset_events=sum(row["coordinate_reset"] for row in rows),
                   revision_events=sum(row["revision_changed"] for row in rows),
                   arrival_to_result_ms_median=float(np.median(costs)), arrival_to_result_ms_p95=float(np.percentile(costs, 95)),
                   replay_lateness_ms_p95=float(np.percentile(late_ms, 95)), input_paths={k: str(v) for k, v in inputs.items()},
                   input_sha256=before, inputs_unchanged=True, native=worker.metadata,
                   limits="Warm worker; original frame IDs/host timestamps; no preview-display/camera latency or corrected pose history; no mapping admission")
    write_json(output / "summary.json", summary)
    resized = [cv2.resize(image, (320, 240)) for image in previews]
    while len(resized) < 16:
        resized.append(np.zeros((240, 320, 3), np.uint8))
    write_image(output / "contact_sheet.png", np.vstack([np.hstack(resized[i:i+4]) for i in range(0, 16, 4)]))
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("video", "timestamps", "calibration", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    replay(args.video, args.timestamps, args.calibration, args.output)


if __name__ == "__main__":
    main()
