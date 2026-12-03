"""Recovery proposals need measured broad support before a pose is admitted."""
import copy

import cv2
import numpy as np
import pytest

from segment_gaussian.frontend import Features, PoseFrontend
from segment_gaussian.frontend_geometry import check_pose, match_descriptors, pose_from_landmarks


K = np.array([[500., 0, 320.5], [0, 500., 240.5], [0, 0, 1]])
SIZE = (640, 480)


@pytest.fixture
def recovery_case():
    cv2.setRNGSeed(13)
    rng = np.random.default_rng(62)
    uv = np.array([(x, y) for y in np.linspace(80, 400, 8)
                   for x in np.linspace(140, 560, 10)])
    depth = rng.uniform(5, 9, len(uv))
    xyz = np.column_stack(((uv-K[:2, 2])/500*depth[:, None], depth))
    descriptors = rng.integers(0, 256, (len(xyz), 32), np.uint8)
    frontend = PoseFrontend(K, SIZE, "a"*64)
    frontend.points = xyz.copy()
    frontend.keyframes = [Features(i, float(i), uv.copy(), descriptors.copy(),
                                   np.arange(80, dtype=np.int64), np.eye(4))
                          for i in range(2)]
    # Reverse detector rows so returned IDs cannot be inferred from row positions.
    current = Features(3, 3., uv[::-1].copy(), descriptors[::-1].copy(),
                       np.full(80, -1, np.int64))
    gray = rng.integers(40, 220, (480, 640), np.uint8)
    allowed = np.ones(gray.shape, bool)
    return frontend, current, gray, allowed, uv


def assert_narrow_proposal(frontend, uv, ids):
    T, rows, report = pose_from_landmarks(K, frontend.points[ids], uv, SIZE)
    assert T is None and not len(rows)
    assert report["inliers"] == 40
    assert report["support"]["y_span_fraction"] < .35
    assert "proposal_world_to_camera" in report


def assert_supported(frontend, T, observed, ids, report, expected_uv):
    assert T is not None, report
    assert report["method"] == "projection_guided_pnp"
    assert report["added_matches"] == 40
    assert report["coverage_at_proposal"]["support_sufficient"]
    assert report["coverage_at_refined_pose"]["support_sufficient"]
    np.testing.assert_array_equal(np.sort(ids), np.arange(80))
    np.testing.assert_array_equal(observed, expected_uv[ids])
    accepted, rows, checks = check_pose(K, T, frontend.points[ids], observed, SIZE, 30)
    assert accepted and len(rows) == 80, checks
    assert checks["support"]["y_span_fraction"] >= .35
    assert checks["support"]["convex_hull_area_fraction"] >= .10


def assert_map_unchanged(frontend, before):
    np.testing.assert_array_equal(frontend.points, before[0])
    assert len(frontend.keyframes) == len(before[1])
    for source, frozen in zip(frontend.keyframes, before[1]):
        for attribute in ("uv", "ids", "descriptors", "T"):
            np.testing.assert_array_equal(getattr(source, attribute), getattr(frozen, attribute))
    assert not frontend.ba_events


def split_descriptor_sources(frontend):
    # Each retrieval has only one narrow half; together the bank covers the image.
    frontend.keyframes[0].ids[40:] = -1
    frontend.keyframes[1].ids[:40] = -1


@pytest.mark.parametrize("support", ["available", "no_features", "excluded"])
def test_reference_spatial_proposal_requires_measured_expansion(monkeypatch, recovery_case, support):
    import segment_gaussian.frontend as module

    frontend, current, gray, allowed, expected_uv = recovery_case
    ids = np.arange(40, dtype=np.int64)
    # LK measurements differ from detector positions: expansion must retain these pixels.
    observed = expected_uv[ids] + [.2, -.1]
    expected_uv = expected_uv.copy()
    expected_uv[ids] = observed
    assert_narrow_proposal(frontend, observed, ids)
    frontend.flow_references = [(1, 1., gray.copy(), observed.copy(), ids.copy())]
    monkeypatch.setattr(module, "track_map_points", lambda *args: (observed.copy(), ids.copy()))
    if support == "no_features":
        current.uv = np.empty((0, 2))
        current.descriptors = np.empty((0, 32), np.uint8)
        current.ids = np.empty(0, np.int64)
    elif support == "excluded":
        allowed[240:] = False
    before = frontend.points.copy(), copy.deepcopy(frontend.keyframes)
    before_current = copy.deepcopy(current)

    T, matched_uv, matched_ids, report = frontend._reference_pose(gray, allowed, current=current)

    if support == "available":
        assert_supported(frontend, T, matched_uv, matched_ids, report, expected_uv)
        assert report["reference_frame_id"] == 1
    else:
        assert T is None and report["status"] == "failed", report
        assert report["max_tracks"] == 40
        failed = report["failed_pose"]
        assert failed["added_matches"] == 0
        assert failed["support"]["y_span_fraction"] < .35
    for attribute in ("uv", "ids", "descriptors"):
        np.testing.assert_array_equal(getattr(current, attribute), getattr(before_current, attribute))
    assert_map_unchanged(frontend, before)


@pytest.mark.parametrize("support", ["available", "no_features", "excluded"])
def test_descriptor_spatial_proposal_associates_added_detector_rows(recovery_case, support):
    frontend, current, _, allowed, expected_uv = recovery_case
    split_descriptor_sources(frontend)
    if support == "no_features":
        # Keep initial lower-half descriptor observations, remove expansion features.
        current.uv = current.uv[:40].copy()
        current.descriptors = current.descriptors[:40].copy()
        current.ids = current.ids[:40].copy()
    elif support == "excluded":
        allowed[:] = False
    for source in frontend.keyframes:
        matches = match_descriptors(source.descriptors, current.descriptors)
        matches = matches[source.ids[matches[:, 0]] >= 0]
        if len(matches):
            assert len(matches) == 40
            assert_narrow_proposal(frontend, current.uv[matches[:, 1]], source.ids[matches[:, 0]])
    before = frontend.points.copy(), copy.deepcopy(frontend.keyframes)
    before_current = copy.deepcopy(current)

    T, matched_uv, matched_ids, report = frontend._descriptor_pose(current, allowed=allowed)

    if support == "available":
        assert_supported(frontend, T, matched_uv, matched_ids, report, expected_uv)
        assert report["max_landmark_matches"] == 40
        assert report["initial_pose"]["inliers"] == 40
        assert report["initial_pose"]["support"]["y_span_fraction"] < .35
        # Forty IDs were absent from the winning source's descriptor pair list.
        np.testing.assert_array_equal(current.ids, np.arange(79, -1, -1))
        np.testing.assert_array_equal(current.uv, expected_uv[current.ids])
    else:
        assert T is None and report["status"] == "failed", report
        assert report["max_landmark_matches"] == 40
        assert report["failed_pose"]["added_matches"] == 0
        np.testing.assert_array_equal(current.ids, before_current.ids)
    np.testing.assert_array_equal(current.uv, before_current.uv)
    np.testing.assert_array_equal(current.descriptors, before_current.descriptors)
    assert_map_unchanged(frontend, before)


@pytest.mark.parametrize("pending", [False, True])
def test_descriptor_expansion_requires_allowed_mask_and_verified_map(recovery_case, pending):
    frontend, current, _, allowed, _ = recovery_case
    split_descriptor_sources(frontend)
    before = frontend.points.copy(), copy.deepcopy(frontend.keyframes)
    kwargs = {"pending": frontend.keyframes, "allowed": allowed} if pending else {}

    T, _, _, report = frontend._descriptor_pose(current, **kwargs)

    assert T is None and report["status"] == "failed", report
    assert report["max_landmark_matches"] == 40
    assert "proposal_world_to_camera" in report["failed_pose"]
    assert "added_matches" not in report["failed_pose"]
    assert (current.ids == -1).all()
    assert_map_unchanged(frontend, before)


@pytest.mark.parametrize("route", ["reference", "descriptor"])
def test_process_supplies_features_and_exclusion_to_recovery(monkeypatch, recovery_case, route):
    import segment_gaussian.frontend as module

    frontend, current, gray, allowed, expected_uv = recovery_case
    frontend.state = "lost"
    if route == "reference":
        ids = np.arange(40, dtype=np.int64)
        observed = expected_uv[ids] + [.2, -.1]
        expected_uv = expected_uv.copy()
        expected_uv[ids] = observed
        frontend.flow_references = [(1, 1., gray.copy(), observed.copy(), ids.copy())]
        monkeypatch.setattr(module, "track_map_points", lambda *args: (observed.copy(), ids.copy()))
    else:
        split_descriptor_sources(frontend)
    monkeypatch.setattr(frontend, "_features", lambda *args: copy.deepcopy(current))
    before = frontend.points.copy(), copy.deepcopy(frontend.keyframes)

    result = frontend.process(3, 3., cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), allowed)

    assert result["world_to_camera"] is not None, result
    assert result["status"] == "tracking" and result["relocalized"]
    assert result["tentative_tracks"] == 0
    assert not result["geometric_keyframe"] and not result["static_scene_verified"]
    assert not result["gate"]["object_keyframe"]
    assert_supported(frontend, np.asarray(result["world_to_camera"]), frontend.track_uv,
                     frontend.track_ids, result["pose"], expected_uv)
    if route == "reference":
        assert result["reference_pose"]["added_matches"] == 40
    else:
        assert result["reference_pose"]["status"] == "failed"
        assert result["pose"]["max_landmark_matches"] == 40
    assert_map_unchanged(frontend, before)
