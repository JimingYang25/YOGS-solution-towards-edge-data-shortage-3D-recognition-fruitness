import csv

import cv2
import numpy as np
import pytest

from segment_gaussian.io import read_image, sha256, write_json
from segment_gaussian.tools.review_video import FlowProbe, read_timestamps, review


def write_timestamps(path, clocks, indices=None):
    if indices is None:
        indices = range(len(clocks))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["video_frame_index", "capture_frame_index", "host_monotonic_ns"])
        writer.writerows((index, 10 + i, clock) for i, (index, clock) in enumerate(zip(indices, clocks)))


def test_timestamp_timebase_preserves_irregular_gaps(tmp_path):
    path = tmp_path / "timestamps.csv"
    start = 233161312052100
    write_timestamps(path, [start, start + 128000000, start + 384000000])
    np.testing.assert_allclose(read_timestamps(path), [0, 0.128, 0.384])
    write_timestamps(path, [start, start + 1], indices=[0, 2])
    with pytest.raises(ValueError, match="contiguous"):
        read_timestamps(path)


@pytest.mark.parametrize("clocks", [[100], [100, 100], [200, 100]])
def test_invalid_timestamps_rejected(tmp_path, clocks):
    path = tmp_path / "timestamps.csv"
    write_timestamps(path, clocks)
    with pytest.raises(ValueError):
        read_timestamps(path)


@pytest.fixture
def recorded_clip(tmp_path):
    video = tmp_path / "video.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (40, 32))
    if not writer.isOpened():
        pytest.skip("OpenCV MJPG encoder unavailable")
    try:
        for color in (40, 100, 180):
            writer.write(np.full((32, 40, 3), color, dtype=np.uint8))
    finally:
        writer.release()
    timestamps = tmp_path / "timestamps.csv"
    write_timestamps(timestamps, [1000000000, 1100000000, 1200000000])
    calibration = tmp_path / "calibration.json"
    write_json(calibration, {"image_size_px": [40, 32]})
    return video, timestamps, calibration


def test_review_decodes_all_frames_and_preserves_inputs(recorded_clip, tmp_path):
    before = [sha256(path) for path in recorded_clip]
    output = tmp_path / "review"
    report = review(*recorded_clip, output)
    assert report["decoded_frames"] == 3
    assert report["host_timestamp_span_seconds"] == pytest.approx(0.2)
    assert report["mean_host_cadence_fps"] == pytest.approx(10)
    assert report["avi_nominal_fps"] == pytest.approx(30)
    assert len(report["samples"]) == 3
    assert read_image(output / "frame_000002.png").shape == (32, 40, 3)
    assert (output / "contact_sheet.png").is_file()
    assert before == [sha256(path) for path in recorded_clip]
    with pytest.raises(FileExistsError):
        review(*recorded_clip, output)


def test_review_rejects_video_timestamp_count_mismatch(recorded_clip, tmp_path):
    video, timestamps, calibration = recorded_clip
    write_timestamps(timestamps, [1000000000, 1100000000, 1200000000, 1300000000])
    output = tmp_path / "review"
    with pytest.raises(ValueError, match="Decoded 3 frames"):
        review(video, timestamps, calibration, output)
    assert not (output / "review_report.json").exists()


def textured_frame():
    gray = np.random.default_rng(17).integers(0, 256, (512, 640), dtype=np.uint8)
    gray = cv2.GaussianBlur(gray, (3, 3), 0.8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def test_flow_probe_tracks_translation_without_reassigning_ids():
    frame = textured_frame()
    probe = FlowProbe()
    first, _ = probe.update(frame)
    initial = dict(zip(probe.ids.tolist(), probe.uv.copy()))
    assert first["added_features"] > 300
    shifted = cv2.warpAffine(frame, np.float32([[1, 0, 2], [0, 1, 1]]), (640, 512))
    observation, _ = probe.update(shifted)
    assert observation["previous_features"] == len(initial)
    assert observation["surviving_tracks"] > 0.8 * len(initial)
    displacement = [uv - initial[int(point_id)] for uv, point_id in zip(probe.uv, probe.ids)
                    if int(point_id) in initial]
    np.testing.assert_allclose(np.median(displacement, axis=0), [2, 1], atol=0.2)


def test_flow_loss_is_reported_before_replenishment(monkeypatch):
    frame = textured_frame()
    probe = FlowProbe()
    probe.update(frame)
    previous_max = int(probe.ids.max())
    monkeypatch.setattr("segment_gaussian.localization.track_map_points",
                        lambda previous, current, uv, ids: (uv[:0].copy(), ids[:0].copy()))
    observation, _ = probe.update(frame)
    assert observation["surviving_tracks"] == 0
    assert observation["survival_fraction"] == 0
    assert observation["fewer_than_30_surviving_tracks"]
    assert observation["added_features"] > 300
    assert int(probe.ids.min()) > previous_max


def test_flow_report_counts_empty_transitions(recorded_clip, tmp_path):
    output = tmp_path / "flow_review"
    report = review(*recorded_clip, output, flow=True)
    assert report["flow"]["transitions"] == 2
    assert report["flow"]["transitions_below_30_surviving_tracks"] == 2
    with (output / "flow.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3
    assert float(rows[1]["elapsed_host_seconds"]) == pytest.approx(0.1)
    assert not report["poses_estimated"]
    assert (output / report["samples"][0]["flow_overlay"]).is_file()


def test_review_rejects_calibration_size_mismatch(recorded_clip, tmp_path):
    video, timestamps, calibration = recorded_clip
    write_json(calibration, {"image_size_px": [80, 64]})
    with pytest.raises(ValueError, match="calibration size"):
        review(video, timestamps, calibration, tmp_path / "review")
