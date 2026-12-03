"""State-machine checks with real multiview geometry and rendered LK tracks."""
import copy
import csv

import cv2
import numpy as np
import pytest

from segment_gaussian.frontend import Features, PoseFrontend, permitted_rows
from segment_gaussian.io import read_json, sha256, write_json
from segment_gaussian.tools.replay_frontend import calibration_maps, json_safe, replay


K = np.array([[500., 0, 320.5], [0, 500., 240.5], [0, 0, 1]])
SIZE = (640, 480)
SHA = "a"*64


def projected(xyz, T):
    camera = xyz @ T[:3, :3].T + T[:3, 3]
    q = camera @ K.T
    return q[:, :2]/q[:, 2, None]


@pytest.fixture
def synthetic_sequence():
    rng = np.random.default_rng(62)
    uv = np.array([(x, y) for y in np.linspace(80, 400, 8)
                   for x in np.linspace(140, 560, 10)])
    depth = rng.uniform(5, 9, len(uv))
    xyz = np.column_stack(((uv-K[:2, 2])/500*depth[:, None], depth))
    descriptors = rng.integers(0, 256, (len(xyz), 32), np.uint8)
    poses, images, features = [], [], []
    patches = rng.integers(40, 220, (len(xyz), 21, 21), np.uint8)
    for i, translation in enumerate((0., -.8, -1., -1.01, -1.01, -1.01)):
        T = np.eye(4)
        T[0, 3] = translation
        positions = projected(xyz, T)
        gray = np.full((480, 640), 125, np.uint8)
        for position, patch in zip(positions, patches):
            x, y = np.round(position-.5).astype(int)
            gray[y-10:y+11, x-10:x+11] = patch
        images.append(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
        features.append(Features(i, float(i), positions, descriptors.copy(), np.full(len(xyz), -1, np.int64)))
        poses.append(T)
    return xyz, poses, images, features


@pytest.fixture
def local_map_case(synthetic_sequence):
    xyz, poses, images, features = synthetic_sequence
    frontend = PoseFrontend(K, SIZE, SHA)
    frontend.points = xyz.copy()
    older = copy.deepcopy(features[0])
    older.ids[:] = np.arange(len(xyz))
    older.T = poses[0].copy()
    older.descriptors ^= np.uint8(255)
    latest = copy.deepcopy(features[0])
    latest.frame_id, latest.time = 1, 1.
    latest.ids[:] = np.arange(len(xyz))
    latest.T = poses[0].copy()
    frontend.keyframes = [older, latest]
    current = copy.deepcopy(features[0])
    current.frame_id, current.time = 3, 3.
    # Forty top-half measurements have real consensus but insufficient vertical span.
    ids = np.arange(40, dtype=np.int64)
    uv = current.uv[ids].copy()
    return frontend, current, np.ones((480, 640), bool), uv, ids, images[0]


def test_local_map_matching_extends_narrow_consensus_with_latest_descriptors(local_map_case):
    from segment_gaussian.frontend_geometry import pose_from_landmarks

    cv2.setRNGSeed(13)
    frontend, current, allowed, uv, ids, _ = local_map_case
    before_points = frontend.points.copy()
    before_keyframes = copy.deepcopy(frontend.keyframes)
    before_current = copy.deepcopy(current)
    failed, rows, checks = pose_from_landmarks(K, frontend.points[ids], uv, SIZE)
    assert failed is None and not len(rows)
    assert checks["inliers"] == 40 and checks["support"]["y_span_fraction"] < .35
    proposal = np.asarray(checks["proposal_world_to_camera"])
    T, observed, tracked, report = frontend._local_map_pose(current, allowed, proposal, uv, ids)
    assert T is not None, report
    assert report["method"] == "projection_guided_pnp"
    assert report["added_matches"] == 40
    assert report["coverage_at_proposal"]["visible_landmarks"] == 80
    assert report["coverage_at_proposal"]["support_sufficient"]
    assert report["coverage_at_refined_pose"]["support_sufficient"]
    np.testing.assert_allclose(T, np.eye(4), atol=1e-5)
    np.testing.assert_array_equal(np.sort(tracked), np.arange(80))
    np.testing.assert_allclose(observed, projected(frontend.points[tracked], T), atol=1e-5)
    np.testing.assert_array_equal(frontend.points, before_points)
    for source, before in zip(frontend.keyframes, before_keyframes):
        np.testing.assert_array_equal(source.ids, before.ids)
        np.testing.assert_array_equal(source.descriptors, before.descriptors)
        np.testing.assert_array_equal(source.T, before.T)
    np.testing.assert_array_equal(current.ids, before_current.ids)
    np.testing.assert_array_equal(current.uv, before_current.uv)
    np.testing.assert_array_equal(current.descriptors, before_current.descriptors)


@pytest.mark.parametrize("features_available", [True, False])
def test_local_map_matching_reacquires_drifted_ids_or_preserves_tentative_tracks(
        local_map_case, features_available):
    from segment_gaussian.frontend_geometry import pose_from_landmarks

    cv2.setRNGSeed(13)
    frontend, current, allowed, _, _, _ = local_map_case
    ids = np.arange(len(frontend.points), dtype=np.int64)
    uv = current.uv.copy()
    uv[40:] += [40., 40.]
    original_uv, original_ids = uv.copy(), ids.copy()
    frozen = frontend.points.copy()
    failed, rows, checks = pose_from_landmarks(K, frontend.points[ids], uv, SIZE)
    assert failed is None and not len(rows)
    assert checks["inliers"] == 40 and checks["inlier_ratio"] == .5
    assert checks["support"]["y_span_fraction"] < .35
    proposal = np.asarray(checks["proposal_world_to_camera"])
    if not features_available:
        current.uv = np.empty((0, 2))
        current.descriptors = np.empty((0, 32), np.uint8)
        current.ids = np.empty(0, np.int64)
    T, observed, tracked, report = frontend._local_map_pose(current, allowed, proposal, uv, ids)
    assert report["coverage_at_proposal"]["support_sufficient"]
    if features_available:
        assert T is not None, report
        assert report["status"] == "localized"
        assert report["added_matches"] == 40 and report["inliers"] == 80
        assert len(np.unique(tracked)) == 80
        np.testing.assert_array_equal(np.sort(tracked), original_ids)
        np.testing.assert_allclose(T, np.eye(4), atol=1e-5)
        np.testing.assert_allclose(observed, projected(frontend.points[tracked], np.eye(4)), atol=1e-5)
    else:
        assert T is None and report["status"] == "failed"
        assert report["added_matches"] == 0
        np.testing.assert_array_equal(observed, original_uv)
        np.testing.assert_array_equal(tracked, original_ids)
    np.testing.assert_array_equal(uv, original_uv)
    np.testing.assert_array_equal(ids, original_ids)
    np.testing.assert_array_equal(frontend.points, frozen)


@pytest.mark.parametrize("distractor", ["excluded", "outside_radius"])
def test_local_map_matching_cannot_create_support_from_unusable_features(local_map_case, distractor):
    frontend, current, allowed, uv, ids, _ = local_map_case
    if distractor == "excluded":
        allowed[:] = False
    else:
        # Descriptor-identical features are twenty pixels from every matching projection.
        current.uv += [20., 0.]
    frozen = frontend.points.copy()
    source_ids = [source.ids.copy() for source in frontend.keyframes]
    T, observed, tracked, report = frontend._local_map_pose(current, allowed, np.eye(4), uv, ids)
    assert T is None and report["status"] == "failed"
    assert report["added_matches"] == 0
    assert report["coverage_at_proposal"]["visible_landmarks"] == (0 if distractor == "excluded" else 80)
    np.testing.assert_array_equal(observed, uv)
    np.testing.assert_array_equal(tracked, ids)
    np.testing.assert_array_equal(frontend.points, frozen)
    for source, before in zip(frontend.keyframes, source_ids):
        np.testing.assert_array_equal(source.ids, before)


def test_local_map_matching_rejects_ambiguity_distance_and_reused_features(local_map_case):
    frontend, current, allowed, uv, ids, _ = local_map_case
    bank = frontend.keyframes[-1].descriptors
    # Landmarks 41 and 42 compete for one feature; only one observation can survive.
    depth = frontend.points[42, 2]
    frontend.points[42, :2] = (current.uv[41]-K[:2, 2])/500*depth
    bank[42] = bank[41]
    # Another plausible feature is exactly three pixels from an existing measurement.
    near_seed = uv[0] + [3., 0.]
    depth = frontend.points[44, 2]
    frontend.points[44, :2] = (near_seed-K[:2, 2])/500*depth
    current.uv = np.array([current.uv[40], current.uv[40]+[1., 0.],
                           current.uv[41], current.uv[43], near_seed])
    current.descriptors = np.array([bank[40], bank[40], bank[41], bank[43]^np.uint8(255), bank[44]])
    current.ids = np.full(5, -1, np.int64)
    frozen = frontend.points.copy()
    T, observed, tracked, report = frontend._local_map_pose(current, allowed, np.eye(4), uv, ids)
    assert T is not None, report
    assert report["added_matches"] == 1
    np.testing.assert_array_equal(tracked, np.r_[ids, 41])
    np.testing.assert_array_equal(observed[-1], current.uv[2])
    assert len(np.unique(tracked)) == len(tracked)
    assert len(np.unique(observed, axis=0)) == len(observed)
    np.testing.assert_array_equal(frontend.points, frozen)


def test_local_map_matching_cannot_admit_a_truly_narrow_visible_map(local_map_case):
    frontend, current, allowed, _, ids, _ = local_map_case
    frontend.points[:, :2] *= .1
    current.uv = projected(frontend.points, np.eye(4))
    uv = current.uv[ids].copy()
    frozen = frontend.points.copy()
    T, observed, tracked, report = frontend._local_map_pose(current, allowed, np.eye(4), uv, ids)
    assert T is None and report["status"] == "failed"
    assert report["added_matches"] == 40 and report["inliers"] == 80
    assert report["coverage_at_proposal"]["visible_landmarks"] == 80
    assert not report["coverage_at_proposal"]["support_sufficient"]
    assert report["support"]["x_span_fraction"] < .35
    np.testing.assert_array_equal(observed, uv)
    np.testing.assert_array_equal(tracked, ids)
    np.testing.assert_array_equal(frontend.points, frozen)


def test_process_recovers_narrow_flow_support_through_existing_map(monkeypatch, local_map_case):
    import segment_gaussian.frontend as module

    frontend, current, allowed, uv, ids, image = local_map_case
    frontend.state = "tracking"
    frontend.previous = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    frontend.track_uv, frontend.track_ids = uv.copy(), ids.copy()
    frozen = frontend.points.copy()
    monkeypatch.setattr(module, "track_map_points", lambda *args: (uv.copy(), ids.copy()))
    monkeypatch.setattr(frontend, "_features", lambda *args: copy.deepcopy(current))

    def unexpected_fallback(*args, **kwargs):
        pytest.fail("Projection-guided matching should recover before global fallback")

    monkeypatch.setattr(frontend, "_reference_pose", unexpected_fallback)
    monkeypatch.setattr(frontend, "_descriptor_pose", unexpected_fallback)
    result = frontend.process(3, 3., image, allowed)
    assert result["world_to_camera"] is not None, result
    assert result["flow_pose"]["status"] == "failed"
    assert "proposal_world_to_camera" in result["flow_pose"]
    assert result["local_map_pose"]["added_matches"] == 40
    assert result["pose"]["method"] == "projection_guided_pnp"
    assert result["status"] == "tracking" and not result["relocalized"]
    assert result["tentative_tracks"] == 0 and len(frontend.track_ids) == 80
    assert not result["geometric_keyframe"] and not result["static_scene_verified"]
    assert not result["gate"]["object_keyframe"]
    np.testing.assert_allclose(result["world_to_camera"], np.eye(4), atol=1e-5)
    np.testing.assert_array_equal(frontend.points, frozen)
    assert len(frontend.keyframes) == 2


def test_bootstrap_third_view_lk_loss_and_descriptor_recovery(monkeypatch, synthetic_sequence):
    cv2.setRNGSeed(7)
    _, poses, images, features = synthetic_sequence
    frontend = PoseFrontend(K, SIZE, SHA)
    # Control feature detection only; actual triangulation, PnP, matching and LK run.
    def detect(frame_id, time, gray, allowed):
        if np.ptp(gray) == 0:
            return Features(frame_id, time, np.empty((0, 2)), np.empty((0, 32), np.uint8),
                            np.empty(0, np.int64))
        return copy.deepcopy(features[frame_id])

    monkeypatch.setattr(frontend, "_features", detect)
    allowed = np.ones((480, 640), bool)
    first = frontend.process(0, 0., images[0], allowed)
    second = frontend.process(1, 1., images[1], allowed)
    assert first["world_to_camera"] is second["world_to_camera"] is None
    assert not frontend.keyframes
    third = frontend.process(2, 2., images[2], allowed)
    assert third["world_to_camera"] is not None, third
    assert third["pose"]["third_view_verified"]
    assert len(frontend.points) >= 50
    assert third["gate"]["tracking_reason"] == "static_scene_unverified"
    assert not third["gate"]["object_keyframe"]
    snapshot = copy.deepcopy(third)
    tracked = frontend.process(3, 3., images[3], allowed)
    assert tracked["world_to_camera"] is not None, tracked
    assert not tracked["relocalized"]  # Real forward/backward optical flow succeeded.
    recovered_T = np.asarray(tracked["world_to_camera"])
    np.testing.assert_allclose(recovered_T[:3, :3], poses[3][:3, :3], atol=.02)
    np.testing.assert_allclose(recovered_T[:3, 3], poses[3][:3, 3]/.8, atol=.06)
    lost = frontend.process(4, 4., np.full_like(images[4], 125), allowed)
    assert lost["status"] == "quality_rejected" and lost["world_to_camera"] is None
    frozen = frontend.points.copy()
    recovered = frontend.process(5, 5., images[5], allowed)
    assert recovered["world_to_camera"] is not None, recovered
    assert recovered["relocalized"]
    np.testing.assert_array_equal(frontend.points, frozen)
    assert third == snapshot  # Saved tracking-time poses are independent snapshots.


@pytest.mark.parametrize("lost", [False, True])
def test_pending_bootstrap_uses_measured_flow_without_detector_matches(
        monkeypatch, synthetic_sequence, lost):
    import segment_gaussian.frontend as module

    cv2.setRNGSeed(7)
    _, poses, images, features = synthetic_sequence
    frontend = PoseFrontend(K, SIZE, SHA)

    def detect(frame_id, time, gray, allowed):
        if frame_id < 2:
            return copy.deepcopy(features[frame_id])
        return Features(frame_id, time, np.empty((0, 2)), np.empty((0, 32), np.uint8),
                        np.empty(0, np.int64))

    monkeypatch.setattr(frontend, "_features", detect)
    allowed = np.ones((480, 640), bool)
    frontend.process(0, 0., images[0], allowed)
    frontend.process(1, 1., images[1], allowed)
    assert frontend.pending is not None and not frontend.keyframes
    frozen = frontend.points.copy()
    if lost:
        # Force a flow attempt on blank data; its real LK/PnP must reject it.
        monkeypatch.setattr(module, "image_quality", lambda *args: {
            "sharpness": 100., "clipped_fraction": 0.})
    image = np.full_like(images[1], 125) if lost else images[1]
    result = frontend.process(2, 2., image, allowed)
    assert not result["static_scene_verified"]
    if lost:
        assert result["world_to_camera"] is None and not frontend.keyframes
        assert result["pose"]["flow_pose"]["status"] == "failed"
        np.testing.assert_array_equal(frontend.points, frozen)
    else:
        assert result["world_to_camera"] is not None, result
        assert result["pose"]["method"] == "pending_lk_pnp"
        assert result["pose"]["inliers"] >= 50 and result["pose"]["third_view_verified"]
        assert frontend.pending is frontend.pending_gray is None
        current = frontend.keyframes[-1]
        assigned = current.ids >= 0
        assert assigned.sum() >= 50
        assert len(current.uv) == len(current.ids) == len(current.descriptors)
        assert len(np.unique(current.ids[assigned])) == assigned.sum()
        np.testing.assert_allclose(np.asarray(result["world_to_camera"])[:3, 3],
                                   poses[1][:3, 3]/.8, atol=.02)
        assert not result["gate"]["object_keyframe"]


@pytest.mark.parametrize("anchor_count", [0, 49, 50])
def test_bootstrap_replaces_weak_anchor_without_waiting_for_expiry(
        monkeypatch, synthetic_sequence, anchor_count):
    cv2.setRNGSeed(7)
    _, _, images, features = synthetic_sequence
    frontend = PoseFrontend(K, SIZE, SHA)
    anchor = copy.deepcopy(features[0])
    anchor.uv = anchor.uv[:anchor_count]
    anchor.descriptors = anchor.descriptors[:anchor_count]
    anchor.ids = anchor.ids[:anchor_count]
    frontend.anchor = anchor

    def detect(frame_id, time, *args):
        current = copy.deepcopy(features[frame_id-1])
        current.frame_id, current.time = frame_id, time
        return current

    monkeypatch.setattr(frontend, "_features", detect)
    allowed = np.ones((480, 640), bool)
    first = frontend.process(1, .1, images[0], allowed)
    assert first["world_to_camera"] is None and frontend.pending is None
    assert not frontend.keyframes and len(frontend.points) == 0
    assert not first["gate"]["object_keyframe"]
    if anchor_count == 50:
        assert frontend.anchor is anchor
        assert first["pose"]["reason"] == "Waiting for second-view interval"
        return
    assert frontend.anchor is not anchor and frontend.anchor.frame_id == 1
    second = frontend.process(2, 1.1, images[1], allowed)
    assert second["world_to_camera"] is None and frontend.pending is not None
    assert not frontend.keyframes
    third = frontend.process(3, 2.1, images[2], allowed)
    assert third["world_to_camera"] is not None, third
    assert third["pose"]["inliers"] >= 50 and third["pose"]["third_view_verified"]
    assert [f.frame_id for f in frontend.keyframes] == [1, 2, 3]
    np.testing.assert_allclose(np.asarray(third["world_to_camera"])[0, 3], -1/.8, atol=.02)
    assert not third["static_scene_verified"] and not third["gate"]["object_keyframe"]


def test_pending_expiry_clears_provisional_ids_and_reference(monkeypatch, synthetic_sequence):
    import segment_gaussian.frontend as module

    cv2.setRNGSeed(7)
    _, _, images, features = synthetic_sequence
    frontend = PoseFrontend(K, SIZE, SHA)

    def detect(frame_id, time, *args):
        current = copy.deepcopy(features[frame_id])
        current.time = time
        return current

    monkeypatch.setattr(frontend, "_features", detect)
    allowed = np.ones((480, 640), bool)
    frontend.process(0, 0., images[0], allowed)
    frontend.process(1, 1., images[1], allowed)
    assert frontend.pending is not None
    monkeypatch.setattr(module, "check_pose", lambda *args, **kwargs: (False, np.empty(0, np.int64), {}))
    result = frontend.process(2, 5., images[2], allowed)
    assert result["world_to_camera"] is None and not frontend.keyframes
    assert "anchor_support_failure" in result["pose"]
    assert frontend.pending is frontend.pending_gray is None
    assert len(frontend.points) == 0
    assert (frontend.anchor.ids == -1).all() and frontend.anchor.T is None


@pytest.mark.parametrize("return_to_anchor", [False, True])
def test_low_keyframe_quality_preserves_verified_pose_but_never_grows_map(
        monkeypatch, synthetic_sequence, return_to_anchor):
    import segment_gaussian.frontend as module

    cv2.setRNGSeed(7)
    _, _, images, features = synthetic_sequence
    frontend = PoseFrontend(K, SIZE, SHA)
    monkeypatch.setattr(frontend, "_features", lambda frame_id, *args: copy.deepcopy(features[frame_id]))
    allowed = np.ones((480, 640), bool)
    for index in range(3):
        initialized = frontend.process(index, float(index), images[index], allowed)
    assert initialized["world_to_camera"] is not None
    frozen = frontend.points.copy()
    target = 0 if return_to_anchor else 3
    current = copy.deepcopy(features[target])
    current.frame_id, current.time = 3, 3.
    monkeypatch.setattr(frontend, "_features", lambda *args: copy.deepcopy(current))
    # Control only the quality decision; matching, LK and PnP remain real.
    monkeypatch.setattr(module, "image_quality", lambda *args: {"sharpness": 0., "clipped_fraction": 0.})

    def unexpected_growth(*args):
        pytest.fail("A low-quality frame must not grow the map")

    monkeypatch.setattr(frontend, "_grow", unexpected_growth)
    row = frontend.process(3, 3., images[target], allowed)
    assert row["world_to_camera"] is not None, row
    assert row["pose"]["inliers"] >= 30
    assert row["status"] == "tracking" and not row["keyframe_quality_passed"]
    assert not row["geometric_keyframe"] and len(frontend.keyframes) == 3
    np.testing.assert_array_equal(frontend.points, frozen)
    if not return_to_anchor:
        assert not row["relocalized"]  # Actual adjacent-frame LK remains usable.


@pytest.mark.parametrize("excluded", [False, True])
def test_reference_image_recovers_after_flow_loss_without_descriptor_matches(
        monkeypatch, synthetic_sequence, excluded):
    cv2.setRNGSeed(7)
    _, _, images, features = synthetic_sequence
    frontend = PoseFrontend(K, SIZE, SHA)
    monkeypatch.setattr(frontend, "_features", lambda frame_id, *args: copy.deepcopy(features[frame_id]))
    allowed = np.ones((480, 640), bool)
    for index in range(3):
        frontend.process(index, float(index), images[index], allowed)
    assert frontend.keyframes and frontend.flow_references
    frozen = frontend.points.copy()
    references = len(frontend.flow_references)
    monkeypatch.setattr(frontend, "_features", lambda frame_id, time, *args: Features(
        frame_id, time, np.empty((0, 2)), np.empty((0, 32), np.uint8), np.empty(0, np.int64)))
    lost = frontend.process(3, 3., np.full_like(images[2], 125), allowed)
    assert lost["world_to_camera"] is None
    assert len(frontend.flow_references) == references
    observed = frontend.process(4, 4., images[2], np.zeros_like(allowed) if excluded else allowed)
    assert not observed["gate"]["object_keyframe"]
    np.testing.assert_array_equal(frontend.points, frozen)
    if excluded:
        assert observed["world_to_camera"] is None
        assert observed["reference_pose"]["max_tracks"] == 0
        assert len(frontend.flow_references) == references
    else:
        assert observed["world_to_camera"] is not None, observed
        assert observed["relocalized"] and observed["pose"]["method"] == "reference_lk_pnp"
        assert observed["pose"]["inliers"] >= 30
        assert observed["reference_pose"]["reference_frame_id"] == 2


def test_rejected_pose_retains_only_tentative_tracks_until_full_verification(
        monkeypatch, synthetic_sequence):
    import segment_gaussian.frontend as module

    cv2.setRNGSeed(7)
    _, _, images, features = synthetic_sequence
    frontend = PoseFrontend(K, SIZE, SHA)
    monkeypatch.setattr(frontend, "_features", lambda frame_id, *args: copy.deepcopy(features[frame_id]))
    allowed = np.ones((480, 640), bool)
    for index in range(3):
        frontend.process(index, float(index), images[index], allowed)
    frozen = frontend.points.copy()
    references = len(frontend.flow_references)
    actual_pose = module.pose_from_landmarks

    def reject_pose(*args, **kwargs):
        _, _, metrics = actual_pose(*args, **kwargs)
        return None, np.empty(0, np.int64), {**metrics, "status": "failed",
                                            "reason": "Controlled strict-support rejection"}

    monkeypatch.setattr(module, "pose_from_landmarks", reject_pose)
    monkeypatch.setattr(frontend, "_features", lambda frame_id, time, *args: Features(
        frame_id, time, np.empty((0, 2)), np.empty((0, 32), np.uint8), np.empty(0, np.int64)))
    rejected = frontend.process(3, 3., images[2], allowed)
    assert rejected["world_to_camera"] is None and rejected["status"] == "lost"
    assert rejected["tentative_tracks"] >= 30
    assert not rejected["geometric_keyframe"]
    assert rejected["gate"]["tracking_reason"] == "pose_unavailable"
    assert len(frontend.flow_references) == references
    monkeypatch.setattr(module, "pose_from_landmarks", actual_pose)
    recovered = frontend.process(4, 4., images[2], allowed)
    assert recovered["world_to_camera"] is not None, recovered
    assert recovered["pose"]["inliers"] >= 30 and not recovered["relocalized"]
    assert recovered["tentative_tracks"] == 0
    np.testing.assert_array_equal(frontend.points, frozen)
    assert len(frontend.keyframes) == 3


def test_weak_keyframe_support_does_not_mutate_map(synthetic_sequence):
    xyz, poses, _, features = synthetic_sequence
    frontend = PoseFrontend(K, SIZE, SHA)
    frontend.points = xyz.copy()
    source = copy.deepcopy(features[0])
    source.ids[:] = np.arange(len(xyz))
    source.T = poses[0]
    frontend.keyframes = [source]
    current = copy.deepcopy(features[1])
    current.T = poses[1]
    current.descriptors[:] = 0  # Ambiguous/no ratio-test matches.
    assert frontend._grow(current) is None
    assert len(frontend.keyframes) == 1
    np.testing.assert_array_equal(frontend.points, xyz)


@pytest.mark.parametrize("refine_anchor", [False, True])
def test_low_parallax_observation_keyframe_runs_ba_without_new_landmarks(
        monkeypatch, synthetic_sequence, refine_anchor):
    from segment_gaussian.frontend import center, parallax

    cv2.setRNGSeed(7)
    xyz, poses, images, features = synthetic_sequence
    frontend = PoseFrontend(K, SIZE, SHA, refine_second_anchor=refine_anchor)
    rng = np.random.default_rng(71)
    frontend.points = xyz + rng.normal(0, .001, xyz.shape)
    for index in range(3):
        source = copy.deepcopy(features[index])
        source.ids[:] = np.arange(len(xyz))
        source.T = poses[index].copy()
        frontend.keyframes.append(source)
    T = poses[2].copy()
    T[0, 3] -= .23
    current = Features(3, 3., projected(xyz, T), features[3].descriptors.copy(),
                       np.full(len(xyz), -1, np.int64))
    depth = (xyz @ T[:3, :3].T + T[:3, 3])[:, 2]
    assert np.linalg.norm(center(T)-center(poses[2]))/np.median(depth) >= .03
    assert np.median(parallax(xyz, poses[2], T)) < 2
    monkeypatch.setattr(frontend, "_features", lambda *args: copy.deepcopy(current))
    before = frontend.points.copy()
    anchors = [f.T.copy() for f in frontend.keyframes[:2]]
    result = frontend.process(3, 3., images[3], np.ones((480, 640), bool))
    assert result["world_to_camera"] is not None, result
    assert result["growth_measurements"]["parallax_deg"] < 2
    assert result["growth_measurements"]["observation_keyframe_eligible"]
    assert result["geometric_keyframe"] and result["new_landmarks"] == 0
    assert len(frontend.points) == len(xyz) and len(frontend.keyframes) == 4
    event = frontend.ba_events[-1]
    assert event["accepted"], event
    assert event["new_landmarks"] == 0 and event["keyframe_observations"] >= 30
    assert event["final_squared_error"] < event["initial_squared_error"]
    assert np.linalg.norm(frontend.points-xyz) < np.linalg.norm(before-xyz)
    assert event["refine_second_anchor"] == refine_anchor
    for source, fixed in zip(frontend.keyframes[:1 if refine_anchor else 2], anchors):
        np.testing.assert_array_equal(source.T, fixed)
    assert np.linalg.norm(center(frontend.keyframes[1].T)-center(frontend.keyframes[0].T)) == pytest.approx(
        np.linalg.norm(center(anchors[1])-center(anchors[0])), abs=1e-10)
    assert not result["gate"]["tracking_keyframe"] and not result["gate"]["object_keyframe"]


def test_oriented_track_descriptors_match_real_orb_detection():
    from segment_gaussian.frontend import oriented_track_keypoints

    gray = np.random.default_rng(184).integers(0, 256, (240, 320), np.uint8)
    orb = cv2.ORB_create(nfeatures=800)
    detected, descriptors = orb.detectAndCompute(gray, None)
    rows = [i for i, point in enumerate(detected)
            if point.octave == 0 and 40 <= point.pt[0] < 280 and 40 <= point.pt[1] < 200][:64]
    assert len(rows) == 64
    uv = np.array([detected[i].pt for i in rows]) + .5
    points = oriented_track_keypoints(gray, uv)
    assert isinstance(points, list) and len(points) == len(rows)
    assert {point.class_id for point in points} == set(range(len(rows)))
    for point in points:
        assert point.angle == pytest.approx(detected[rows[point.class_id]].angle, abs=1e-4)

    # Reverse the supplied order so descriptor comparisons must follow class_id.
    computed, actual = orb.compute(gray, points[::-1])
    assert actual is not None and len(computed) == len(rows)
    by_id = {point.class_id: descriptor for point, descriptor in zip(computed, actual)}
    assert set(by_id) == set(range(len(rows)))
    np.testing.assert_array_equal(np.array([by_id[i] for i in range(len(rows))]), descriptors[rows])

    unoriented = [cv2.KeyPoint(float(x-.5), float(y-.5), 31, class_id=i)
                  for i, (x, y) in enumerate(uv)]
    assert all(point.angle == -1 for point in unoriented)
    computed, actual = orb.compute(gray, unoriented)
    assert actual is not None and len(computed) == len(rows)
    by_id = {point.class_id: descriptor for point, descriptor in zip(computed, actual)}
    assert set(by_id) == set(range(len(rows)))
    wrong = np.array([by_id[i] for i in range(len(rows))])
    assert np.count_nonzero(np.any(wrong != descriptors[rows], axis=1)) > len(rows)//2


def test_oriented_track_keypoints_keep_fractional_pixels_and_original_indices():
    from segment_gaussian.frontend import oriented_track_keypoints

    gray = np.random.default_rng(185).integers(0, 256, (64, 80), np.uint8)
    pixels = np.array([
        [14., 30.], [15., 15.], [np.nan, 30.], [65., 30.],
        [31.25, 32.75], [30., np.inf], [30., 14.], [64., 48.],
        [30., 49.], [-np.inf, 30.],
    ])
    uv = pixels + .5
    before = uv.copy()
    points = oriented_track_keypoints(gray, uv)
    assert isinstance(points, list)
    assert [point.class_id for point in points] == [1, 4, 7]
    np.testing.assert_array_equal(np.array([point.pt for point in points]), pixels[[1, 4, 7]])
    assert all(point.size == 31 and point.octave == 0 for point in points)
    assert all(np.isfinite(point.angle) and 0 <= point.angle < 360 for point in points)
    np.testing.assert_array_equal(uv, before)


def test_keyframe_descriptors_retain_measured_track_pixels(synthetic_sequence):
    xyz, _, images, features = synthetic_sequence
    frontend = PoseFrontend(K, SIZE, SHA)
    current = copy.deepcopy(features[3])
    current.ids[:] = np.arange(len(xyz))
    measured = current.uv + [.2, -.1]
    gray = cv2.cvtColor(images[3], cv2.COLOR_BGR2GRAY)
    frontend._describe_tracks(current, gray, measured, np.arange(len(xyz)))
    assigned = current.ids >= 0
    assert assigned.sum() >= 30
    assert len(np.unique(current.ids[assigned])) == assigned.sum()
    assert len(current.uv) == len(current.descriptors) == len(current.ids)
    np.testing.assert_array_equal(current.uv[assigned], measured[current.ids[assigned]])


@pytest.mark.parametrize("invalid_nearer_reference", [False, True])
def test_triangulation_can_use_older_keyframe_after_low_parallax_insertion(
        synthetic_sequence, invalid_nearer_reference):
    from segment_gaussian.frontend import parallax

    xyz, poses, _, features = synthetic_sequence
    frontend = PoseFrontend(K, SIZE, SHA)
    frontend.points = xyz.copy()
    extra = xyz[:12] + [.01, .01, .4]
    descriptors = np.random.default_rng(93).integers(0, 256, (12, 32), np.uint8)
    for index in range(3):
        source = copy.deepcopy(features[index])
        source.T = poses[index].copy()
        source.uv = np.concatenate([source.uv, projected(extra, source.T)])
        source.descriptors = np.concatenate([source.descriptors, descriptors])
        source.ids = np.concatenate([np.arange(len(xyz)), np.full(len(extra), -1)])
        if invalid_nearer_reference and index == 1:
            source.uv[len(xyz):, 1] += 20
        frontend.keyframes.append(source)
    T = poses[2].copy()
    T[0, 3] -= .23
    current = Features(3, 3., projected(np.concatenate([xyz, extra]), T),
                       np.concatenate([features[3].descriptors, descriptors]),
                       np.concatenate([np.arange(len(xyz)), np.full(len(extra), -1)]), T)
    assert np.median(parallax(xyz, poses[2], T)) < 2
    added = frontend._grow(current)
    assert added == len(extra)
    assert frontend.ba_events[-1]["triangulation_reference_frame_id"] == (0 if invalid_nearer_reference else 1)
    np.testing.assert_allclose(frontend.points[len(xyz):], extra, atol=1e-5)
    assert (frontend.keyframes[2].ids[len(xyz):] == -1).all()
    if invalid_nearer_reference:
        assert (frontend.keyframes[1].ids[len(xyz):] == -1).all()


@pytest.mark.parametrize("allow_low_baseline", [False, True])
@pytest.mark.parametrize("limit", ["spacing", "translation", "capacity"])
def test_observation_keyframe_keeps_spacing_translation_and_capacity_gates(
        monkeypatch, synthetic_sequence, limit, allow_low_baseline):
    xyz, poses, images, features = synthetic_sequence
    frontend = PoseFrontend(K, SIZE, SHA, allow_low_baseline_keyframes=allow_low_baseline)
    frontend.points = xyz.copy()
    for index in range(3):
        source = copy.deepcopy(features[index])
        source.ids[:] = np.arange(len(xyz))
        source.T = poses[index].copy()
        frontend.keyframes.append(source)
    T = poses[2].copy()
    T[0, 3] -= .01 if limit == "translation" else .23
    time = 2.1 if limit == "spacing" else 3.
    current = Features(3, time, projected(xyz, T), features[3].descriptors.copy(),
                       np.full(len(xyz), -1, np.int64))
    monkeypatch.setattr(frontend, "_features", lambda *args: copy.deepcopy(current))
    if limit == "capacity":
        frontend.max_keyframes = 3
    result = frontend.process(3, time, images[3], np.ones((480, 640), bool))
    assert result["world_to_camera"] is not None, result
    if allow_low_baseline and limit == "translation":
        assert result["geometric_keyframe"] and len(frontend.keyframes) == 4
        assert frontend.ba_events[-1]["accepted"], frontend.ba_events[-1]
        assert frontend.ba_events[-1]["new_landmarks"] == 0
        assert len(frontend.points) == len(xyz)
        np.testing.assert_allclose(frontend.keyframes[0].T, poses[0], atol=0)
        np.testing.assert_allclose(frontend.keyframes[1].T, poses[1], atol=0)
        assert not result["gate"]["object_keyframe"]
    else:
        assert not result["geometric_keyframe"] and not frontend.ba_events
        assert len(frontend.keyframes) == 3
        np.testing.assert_array_equal(frontend.points, xyz)


def test_detection_respects_exclusion_and_coordinates(synthetic_sequence):
    _, _, images, _ = synthetic_sequence
    frontend = PoseFrontend(K, SIZE, SHA)
    gray = cv2.cvtColor(images[0], cv2.COLOR_BGR2GRAY)
    allowed = np.ones_like(gray, bool)
    allowed[:, :320] = False
    features = frontend._features(0, 0., gray, allowed)
    assert len(features.uv) > 0
    assert (features.uv[:, 0] >= 339).all()
    assert permitted_rows(features.uv, allowed).all()
    uv = np.array([[.5, .5], [320.5, .5], [-.1, .5], [640., 1.], [np.nan, 1.]])
    np.testing.assert_array_equal(permitted_rows(uv, allowed), [False, True, False, False, False])


def test_quality_and_input_validation(synthetic_sequence):
    _, _, images, _ = synthetic_sequence
    frontend = PoseFrontend(K, SIZE, SHA)
    allowed = np.zeros((480, 640), bool)
    row = frontend.process(0, 0., images[0], allowed)
    assert row["status"] == "quality_rejected"
    assert row["world_to_camera"] is None
    with pytest.raises(ValueError, match="strictly increase"):
        frontend.process(0, 1., images[0], allowed)
    with pytest.raises(ValueError, match="boolean"):
        frontend.process(1, 1., images[0], allowed.astype(np.uint8))


@pytest.fixture
def replay_inputs(tmp_path):
    video = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
    if not writer.isOpened():
        pytest.skip("MJPG encoder unavailable")
    try:
        for value in (80, 120, 160):
            writer.write(np.full((48, 64, 3), value, np.uint8))
    finally:
        writer.release()
    times = tmp_path / "clip.timestamps.csv"
    with times.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["video_frame_index", "capture_frame_index", "host_monotonic_ns"])
        writer.writerows([(0, 0, 1000000000), (1, 1, 1128000000), (2, 2, 1512000000)])
    calibration = tmp_path / "calibration.json"
    write_json(calibration, {"model": "opencv", "image_size_px": [64, 48],
                            "camera_matrix": [[60, 0, 32], [0, 60, 24], [0, 0, 1]],
                            "distortion_coefficients": [0]*5})
    model = tmp_path / "test-model.pt"
    model.write_bytes(b"test-only injected exclusion: no YOLO loader")
    return video, times, calibration, model


def no_person(frame):
    return np.zeros(frame.shape[:2], bool)


def test_replay_preserves_time_inputs_and_reports_no_initialization(replay_inputs, tmp_path):
    before = [sha256(p) for p in replay_inputs]
    output = tmp_path / "replay"
    report = replay(*replay_inputs, output, exclude_people=no_person)
    assert report["decoded_frames"] == 3 and report["candidate_pose_frames"] == 0
    assert report["host_span_s"] == pytest.approx(.512)
    assert not report["mapping_approved"] and report["inputs_unchanged"]
    assert report["person_exclusion"] == "Injected test exclusion"
    assert read_json(output / "keyframes.json")["keyframes"] == []
    assert len((output / "frames.jsonl").read_text().splitlines()) == 3
    with (output / "tracking.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [float(r["timestamp_s"]) for r in rows] == [0, .128, .512]
    assert (output / "trajectory.png").is_file() and (output / "contact_sheet.png").is_file()
    assert before == [sha256(p) for p in replay_inputs]
    with pytest.raises(FileExistsError):
        replay(*replay_inputs, output, exclude_people=no_person)


def test_replay_rejects_count_mismatch_and_preserves_failure(replay_inputs, tmp_path):
    with replay_inputs[1].open("a", encoding="utf-8") as stream:
        stream.write("3,3,1700000000\n")
    output = tmp_path / "failed"
    with pytest.raises(ValueError, match="Decoded 3 frames"):
        replay(*replay_inputs, output, exclude_people=no_person)
    assert read_json(output / "failure.json")["decoded_frames"] == 3
    assert not (output / "frontend_report.json").exists()


def test_calibration_coordinate_contract_and_json_safety(replay_inputs):
    size, Kgeo, mx, my, valid = calibration_maps(replay_inputs[2])
    assert size == (64, 48)
    np.testing.assert_array_equal(Kgeo[:2, 2], [32.5, 24.5])
    np.testing.assert_allclose(mx[20, 20], 20, atol=1e-6)
    np.testing.assert_allclose(my[20, 20], 20, atol=1e-6)
    assert valid[20, 20]
    assert json_safe({"failure": np.float64(np.inf), "rows": np.array([1, 2])}) == {
        "failure": None, "rows": [1, 2]}
