"""Synthetic geometry checks; intentionally not executed by the implementation agent."""
import cv2
import numpy as np
import pytest

from segment_gaussian.frontend_geometry import (
    bootstrap_pair,
    check_pose,
    local_bundle_adjust,
    match_descriptors,
    pose_from_landmarks,
    project_visible_landmarks,
    triangulate,
)


SIZE = (640, 480)
K = np.array([[500., 0., 320.5], [0., 500., 240.5], [0., 0., 1.]])


def pixels(xyz, T):
    # Independent, direct pinhole projection, including negative depth.
    camera = xyz @ T[:3, :3].T + T[:3, 3]
    homogeneous = camera @ K.T
    return homogeneous[:, :2] / homogeneous[:, 2, None]


def scene(count=240):
    rng = np.random.default_rng(38)
    uv = rng.uniform([130., 65.], [570., 415.], (count, 2))
    depth = rng.uniform(4., 9., count)
    xyz = np.column_stack(((uv - K[:2, 2]) / 500. * depth[:, None], depth))
    poses = [np.eye(4) for _ in range(3)]
    poses[1][:3, 3] = [-0.8, 0.02, 0.05]
    poses[2][:3, :3] = cv2.Rodrigues(np.array([0.01, -0.015, 0.005]))[0]
    poses[2][:3, 3] = [-1.1, 0.06, 0.1]
    keep = np.ones(count, dtype=bool)
    for T in poses:
        uv = pixels(xyz, T)
        keep &= (uv >= [5, 5]).all(axis=1) & (uv < [635, 475]).all(axis=1)
    return xyz[keep], poses


def observations_for(xyz, poses):
    return [(camera, point, uv.copy()) for camera, T in enumerate(poses)
            for point, uv in enumerate(pixels(xyz, T))]


def test_mutual_orb_matches_are_unique_ratio_tested_and_empty_safe():
    rng = np.random.default_rng(3)
    a = rng.integers(0, 256, (40, 32), dtype=np.uint8)
    order = rng.permutation(len(a))
    b = a[order].copy()
    pairs = match_descriptors(a, b)
    assert pairs.shape == (40, 2)
    assert np.issubdtype(pairs.dtype, np.integer)
    np.testing.assert_array_equal(order[pairs[:, 1]], pairs[:, 0])
    assert len(np.unique(pairs[:, 0])) == len(np.unique(pairs[:, 1])) == len(pairs)
    duplicate = np.repeat(a[:1], 5, axis=0)
    assert match_descriptors(duplicate, duplicate).shape == (0, 2)
    for empty in (None, [], np.empty((0, 32), dtype=np.uint8)):
        assert match_descriptors(empty, a).shape == (0, 2)
    assert match_descriptors(a[:1], a).shape == (0, 2)
    with pytest.raises(ValueError, match="ORB descriptors"):
        match_descriptors(a.astype(float), b)
    with pytest.raises(ValueError, match="ORB descriptors"):
        match_descriptors(a[:, :16], b)


def test_bootstrap_and_third_camera_pnp_use_real_multiview_geometry():
    cv2.setRNGSeed(4)
    xyz, poses = scene()
    rng = np.random.default_rng(9)
    ua = pixels(xyz, poses[0]) + rng.normal(0, 0.08, (len(xyz), 2))
    ub = pixels(xyz, poses[1]) + rng.normal(0, 0.08, (len(xyz), 2))
    ub[-20:] = rng.uniform([5., 5.], [635., 475.], (20, 2))
    recovered, reconstructed, valid, metrics = bootstrap_pair(K, ua, ub, SIZE)
    assert recovered is not None, metrics
    assert valid.dtype == bool and valid.shape == (len(xyz),)
    assert valid.sum() >= 0.8 * len(xyz)
    assert valid[-20:].sum() <= 2
    assert metrics["support_first"]["grid_cells"] >= 6
    assert metrics["support_second"]["grid_cells"] >= 6
    assert metrics.get("static_semantics") is not True
    refinement = metrics["relative_pose_refinement"]
    assert refinement["nfev"] <= 30
    assert refinement["final_squared_error"] <= refinement["initial_squared_error"]
    assert np.linalg.norm(recovered[:3, 3]) == pytest.approx(1., abs=1e-12)
    baseline = np.linalg.norm(poses[1][:3, 3])
    np.testing.assert_allclose(recovered[:3, :3], poses[1][:3, :3], atol=0.01)
    np.testing.assert_allclose(recovered[:3, 3], poses[1][:3, 3] / baseline, atol=0.02)
    assert np.median(np.linalg.norm(reconstructed[valid] - xyz[valid] / baseline, axis=1)) < 0.12

    selected = np.flatnonzero(valid)
    third_uv = pixels(xyz[valid], poses[2])
    third_uv[-8:] += [70., -50.]
    third, inliers, report = pose_from_landmarks(K, reconstructed[valid], third_uv, SIZE)
    assert third is not None, report
    assert len(inliers) >= len(selected) - 15
    assert not np.isin(np.arange(len(selected) - 8, len(selected)), inliers).any()
    np.testing.assert_allclose(third[:3, :3], poses[2][:3, :3], atol=0.015)
    np.testing.assert_allclose(third[:3, 3], poses[2][:3, 3] / baseline, atol=0.08)
    error = np.linalg.norm(pixels(reconstructed[valid][inliers], third) - third_uv[inliers], axis=1)
    assert np.percentile(error, 95) <= 3.0


@pytest.mark.parametrize("translation", [0., 0.002])
def test_bootstrap_rejects_rotation_and_low_parallax(translation):
    xyz, _ = scene()
    second = np.eye(4)
    second[:3, :3] = cv2.Rodrigues(np.array([0., 0.035, 0.]))[0]
    second[0, 3] = translation
    T, reconstructed, valid, report = bootstrap_pair(
        K, pixels(xyz, np.eye(4)), pixels(xyz, second), SIZE
    )
    assert T is None
    assert not valid.any()
    assert reconstructed.shape == xyz.shape
    assert report["reason"]
    assert report["homography_ratio"] >= 0.9


def test_bootstrap_conservatively_rejects_planar_translation():
    xyz, poses = scene()
    xyz[:, 2] = 6.
    T, _, valid, report = bootstrap_pair(K, pixels(xyz, poses[0]), pixels(xyz, poses[1]), SIZE)
    assert T is None and not valid.any()
    assert "Homography" in report["reason"]


def test_bootstrap_requires_wide_support_in_the_second_image_too():
    xyz, _ = scene()
    second = np.eye(4)
    second[2, 3] = 20.
    T, _, valid, report = bootstrap_pair(K, pixels(xyz, np.eye(4)), pixels(xyz, second), SIZE)
    assert T is None and not valid.any(), report
    assert "spatial support" in report["reason"]
    assert report["support_first"]["x_span_fraction"] >= 0.35
    assert report["support_second"]["x_span_fraction"] < 0.35


def test_triangulation_rejects_behind_nonfinite_infinite_and_low_parallax_points():
    xyz = np.array([[0., 0., 5.], [0.3, 0.2, -5.], [0., 0., 1000.], [0.4, -0.1, 6.]])
    first, second = np.eye(4), np.eye(4)
    second[0, 3] = -0.8
    ua, ub = pixels(xyz, first), pixels(xyz, second)
    ua[-1] = np.nan
    result, valid, angles = triangulate(K, first, second, ua, ub)
    np.testing.assert_array_equal(valid, [True, False, False, False])
    np.testing.assert_allclose(result[0], xyz[0], atol=1e-8)
    assert angles[0] >= 2 and angles[2] < 2
    # Identical rays with a translated camera triangulate to infinity.
    _, infinite_valid, _ = triangulate(K, first, second, ua[:1], ua[:1])
    assert not infinite_valid.any()
    result, valid, angles = triangulate(K, first, second, np.empty((0, 2)), np.empty((0, 2)))
    assert result.shape == (0, 3) and valid.shape == angles.shape == (0,)


def test_triangulation_rejects_excessive_two_view_reprojection_error():
    xyz, poses = scene()
    ua, ub = pixels(xyz[:10], poses[0]), pixels(xyz[:10], poses[1])
    ub[:, 1] += 20.
    _, valid, _ = triangulate(K, poses[0], poses[1], ua, ub)
    assert not valid.any()


def test_pnp_rejects_narrow_support_and_preserves_original_inlier_indices():
    xyz, poses = scene()
    uv = pixels(xyz, poses[2])
    damaged_xyz, damaged_uv = xyz.copy(), uv.copy()
    damaged_xyz[0] = np.nan
    damaged_uv[1] = np.inf
    damaged_uv[-10:] += [100., 80.]
    T, indices, report = pose_from_landmarks(K, damaged_xyz, damaged_uv, SIZE)
    assert T is not None, report
    assert not np.isin([0, 1, *range(len(xyz) - 10, len(xyz))], indices).any()
    np.testing.assert_allclose(T, poses[2], atol=1e-5)
    assert report["status"] == "localized"
    assert "proposal_world_to_camera" not in report
    np.testing.assert_allclose(xyz, scene()[0])

    cv2.setRNGSeed(12)
    rng = np.random.default_rng(12)
    narrow = rng.uniform([-0.1, -0.1, 5.], [0.1, 0.1, 7.], (100, 3))
    narrow_uv = pixels(narrow, np.eye(4))
    T, indices, report = pose_from_landmarks(K, narrow, narrow_uv, SIZE)
    assert T is None and indices.shape == (0,) and indices.dtype == np.int64
    assert report["status"] == "failed"
    assert "spatial support" in report["reason"]
    assert report["inliers"] >= 30 and report["inlier_ratio"] >= 0.3
    assert report["p95_reprojection_px"] <= 3.
    assert isinstance(report["proposal_world_to_camera"], list)
    proposal = np.asarray(report["proposal_world_to_camera"])
    np.testing.assert_allclose(proposal, np.eye(4), atol=1e-5)
    accepted, proposal_indices, _ = check_pose(K, proposal, narrow, narrow_uv, SIZE, 30)
    assert not accepted and len(proposal_indices) >= 30


@pytest.mark.parametrize("translation", [[10., 0., 0.], [np.nan, 0., 0.]])
def test_pnp_does_not_propose_refinement_with_failed_consensus_or_nonfinite_pose(monkeypatch, translation):
    xyz, poses = scene()
    monkeypatch.setattr(cv2, "solvePnPRefineLM", lambda *args:
                        (np.zeros((3, 1)), np.asarray(translation).reshape(3, 1)))
    T, indices, report = pose_from_landmarks(K, xyz, pixels(xyz, poses[0]), SIZE)
    assert T is None and not len(indices)
    assert report["status"] == "failed"
    assert "proposal_world_to_camera" not in report
    if np.isfinite(translation).all():
        assert report["inliers"] < 30
    else:
        assert report["reason"] == "Nonfinite refined pose"


def test_visible_projection_filters_before_mask_indexing_with_geometric_floor_pixels():
    uv = np.array([[0.1, 0.1], [10.9, 20.9], [639.9, 479.9],
                   [11.1, 20.9], [-0.1, 20.], [640.1, 20.], [10., 480.1], [10., -0.1]])
    camera_xyz = np.column_stack(((uv - K[:2, 2]) / 500. * 5., np.full(len(uv), 5.)))
    camera_xyz = np.vstack((camera_xyz, [0., 0., -5.]))
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.array([0.03, -0.04, 0.02]))[0]
    T[:3, 3] = [-0.5, 0.2, 0.1]
    xyz = (camera_xyz - T[:3, 3]) @ T[:3, :3]
    xyz = np.vstack((xyz, [np.nan, 0., 5.], [0., np.inf, 5.]))
    allowed = np.ones((SIZE[1], SIZE[0]), dtype=bool)
    allowed[20, 11] = False
    original_xyz, original_T, original_allowed = xyz.copy(), T.copy(), allowed.copy()
    with np.errstate(all="raise"):
        ids, projected, report = project_visible_landmarks(K, T, xyz, SIZE, allowed)
    np.testing.assert_array_equal(ids, [0, 1, 2])
    assert ids.dtype == np.int64
    np.testing.assert_allclose(projected, uv[:3], atol=1e-10)
    assert report["visible_landmarks"] == 3
    assert not report["support_sufficient"]
    np.testing.assert_array_equal(xyz, original_xyz)
    np.testing.assert_array_equal(T, original_T)
    np.testing.assert_array_equal(allowed, original_allowed)


def test_visible_projection_excludes_exact_upper_bounds_and_zero_depth():
    xyz = np.array([[0., 0., 1.], [639.75, 479.75, 1.],
                    [640., 0., 1.], [0., 480., 1.], [0., 0., 0.]])
    with np.errstate(all="raise"):
        ids, uv, report = project_visible_landmarks(
            np.eye(3), np.eye(4), xyz, SIZE, np.ones((480, 640), dtype=bool)
        )
    np.testing.assert_array_equal(ids, [0, 1])
    np.testing.assert_array_equal(uv, xyz[:2, :2])
    assert report["visible_landmarks"] == 2


@pytest.mark.parametrize("wide", [False, True])
def test_visible_projection_report_agrees_with_existing_spatial_gate(wide):
    xyz, poses = scene()
    if not wide:
        xyz[:, :2] *= 0.02
    uv = pixels(xyz, poses[0])
    allowed = np.ones((SIZE[1], SIZE[0]), dtype=bool)
    # Apply the same gate to only the currently allowed projected landmarks.
    allowed[:80] = False
    ids, projected, report = project_visible_landmarks(K, poses[0], xyz, SIZE, allowed)
    accepted, indices, checks = check_pose(K, poses[0], xyz[ids], projected, SIZE, 30)
    assert len(ids) >= 30 and len(indices) == len(ids)
    assert report["support_sufficient"] is accepted
    assert accepted is wide
    assert report["visible_landmarks"] == len(ids)
    assert {key: report[key] for key in checks["support"]} == checks["support"]
    np.testing.assert_allclose(projected, uv[ids], atol=1e-10)


@pytest.mark.parametrize("offset", [0.0, -0.1])
def test_pose_support_accepts_spread_triangle_across_grid_boundaries(offset):
    x, y = np.meshgrid(np.linspace(.3, .7, 20), np.linspace(.1, .9, 20))
    xy = np.column_stack([x.ravel(), y.ravel()])
    xy = xy[xy[:, 0] + .5 * (xy[:, 1] - .1) <= .700001]
    xy[:, 0] += offset
    uv = xy * SIZE
    depth = np.random.default_rng(16).uniform(4., 8., len(uv))
    xyz = (np.column_stack([uv, np.ones(len(uv))]) @ np.linalg.inv(K).T) * depth[:, None]
    accepted, indices, report = check_pose(K, np.eye(4), xyz, uv, SIZE, 30)
    assert accepted and len(indices) == len(uv), report
    assert report["support"]["convex_hull_area_fraction"] == pytest.approx(.16, abs=1e-6)
    if offset == 0:
        assert report["support"]["grid_cells"] < 6
        bootstrap_accepted, _, _ = check_pose(K, np.eye(4), xyz, uv, SIZE, 50, require_grid=True)
        assert not bootstrap_accepted
        pose, rows, _ = pose_from_landmarks(K, xyz, uv, SIZE)
        assert pose is not None and len(rows) == len(uv)
        bootstrap_pose, _, _ = pose_from_landmarks(K, xyz, uv, SIZE, 50, require_grid=True)
        assert bootstrap_pose is None


def test_pose_support_rejects_collinear_points_even_across_many_grid_cells():
    xy = np.column_stack([np.linspace(.1, .9, 80), np.linspace(.1, .9, 80)])
    uv = xy * SIZE
    depth = np.random.default_rng(17).uniform(4., 8., len(uv))
    xyz = (np.column_stack([uv, np.ones(len(uv))]) @ np.linalg.inv(K).T) * depth[:, None]
    accepted, indices, report = check_pose(K, np.eye(4), xyz, uv, SIZE, 30)
    assert not accepted and len(indices) == len(uv)
    assert report["support"]["grid_cells"] >= 6
    assert report["support"]["convex_hull_area_fraction"] < 1e-6


def test_visible_projection_empty_and_all_excluded_have_empty_support():
    for xyz, allowed in [(np.empty((0, 3)), np.ones((480, 640), dtype=bool)),
                         (scene()[0], np.zeros((480, 640), dtype=bool))]:
        ids, uv, report = project_visible_landmarks(K, np.eye(4), xyz, SIZE, allowed)
        assert ids.shape == (0,) and ids.dtype == np.int64
        assert uv.shape == (0, 2)
        assert report == {"visible_landmarks": 0, "support_sufficient": False,
                          "grid_cells": 0, "x_span_fraction": 0., "y_span_fraction": 0.,
                          "convex_hull_area_fraction": 0.}


@pytest.mark.parametrize("bad", ["K", "T", "xyz", "mask_dtype", "mask_shape", "image_size"])
def test_visible_projection_validates_inputs(bad):
    intrinsics, pose, xyz = K.copy(), np.eye(4), np.zeros((1, 3))
    allowed = np.ones((480, 640), dtype=bool)
    size = SIZE
    if bad == "K":
        intrinsics[0, 0] = 0.
    elif bad == "T":
        pose[0, 0] = 2.
    elif bad == "xyz":
        xyz = np.zeros((3, 2))
    elif bad == "mask_dtype":
        allowed = allowed.astype(np.uint8)
    elif bad == "mask_shape":
        allowed = allowed.T
    else:
        size = (640, 0)
    with pytest.raises(ValueError):
        project_visible_landmarks(intrinsics, pose, xyz, size, allowed)


def test_bundle_adjustment_fixes_anchors_and_reduces_real_reprojection_error():
    xyz, true_poses = scene(100)
    rng = np.random.default_rng(20)
    initial_points = xyz + rng.normal(0, 0.025, xyz.shape)
    initial_poses = [T.copy() for T in true_poses]
    initial_poses[2][:3, :3] = cv2.Rodrigues(np.array([0.015, -0.01, 0.009]))[0] @ true_poses[2][:3, :3]
    initial_poses[2][:3, 3] += [0.04, -0.02, 0.03]
    original_points = initial_points.copy()
    original_poses = [T.copy() for T in initial_poses]
    observations = observations_for(xyz, true_poses)
    refined_points, refined_poses, report = local_bundle_adjust(
        K, initial_points, initial_poses, observations, image_size=SIZE
    )
    assert report["accepted"], "\n".join(f"{key}: {value}" for key, value in report.items())
    assert report["final_squared_error"] < 0.2 * report["initial_squared_error"]
    assert report["nfev"] <= 30
    for index in (0, 1):
        np.testing.assert_array_equal(refined_poses[index], true_poses[index])
    np.testing.assert_array_equal(initial_points, original_points)
    for original, after_call in zip(original_poses, initial_poses):
        np.testing.assert_array_equal(after_call, original)
    for camera, point, uv in observations:
        predicted = pixels(refined_points[point:point + 1], refined_poses[camera])[0]
        assert np.linalg.norm(predicted - uv) < 1.
        assert (refined_poses[camera][:3, :3] @ refined_points[point] + refined_poses[camera][:3, 3])[2] > 0


def test_bundle_adjustment_can_refine_second_anchor_without_changing_monocular_gauge():
    xyz, true_poses = scene(100)
    # A nonidentity first camera detects scaling about the world origin by mistake.
    world_rotation = cv2.Rodrigues(np.array([.08, -.04, .03]))[0]
    world_shift = np.array([1.2, -.7, .4])
    xyz = xyz @ world_rotation.T + world_shift
    for T in true_poses:
        T[:3, :3] = T[:3, :3] @ world_rotation.T
        T[:3, 3] -= T[:3, :3] @ world_shift
    observations = observations_for(xyz, true_poses)
    initial_points = xyz + np.random.default_rng(51).normal(0, .01, xyz.shape)
    initial_poses = [T.copy() for T in true_poses]
    initial_poses[1][:3, :3] = cv2.Rodrigues(np.array([.004, -.006, .003]))[0] @ true_poses[1][:3, :3]
    initial_poses[1][:3, 3] += [.012, -.008, .006]
    original_points = initial_points.copy()
    original_poses = [T.copy() for T in initial_poses]
    _, fixed_poses, fixed_report = local_bundle_adjust(
        K, initial_points, initial_poses, observations, SIZE)
    adjusted_points, adjusted_poses, report = local_bundle_adjust(
        K, initial_points, initial_poses, observations, SIZE, refine_second_anchor=True)
    assert fixed_report["accepted"], fixed_report
    assert report["accepted"], report
    assert fixed_report["gauge"] == "first_two_fixed_poses"
    assert fixed_report["active_cameras"] == [2]
    assert report["gauge"] == "first_pose_and_baseline_norm"
    assert report["refine_second_anchor"] and report["active_cameras"] == [1, 2]
    for index in (0, 1):
        np.testing.assert_array_equal(fixed_poses[index], original_poses[index])
    np.testing.assert_array_equal(adjusted_poses[0], original_poses[0])
    initial_rotation_error = np.linalg.norm(original_poses[1][:3, :3] - true_poses[1][:3, :3])
    final_rotation_error = np.linalg.norm(adjusted_poses[1][:3, :3] - true_poses[1][:3, :3])
    assert final_rotation_error < .25 * initial_rotation_error
    assert report["final_squared_error"] < .2 * fixed_report["final_squared_error"]
    assert report["final_squared_error"] < .05 * report["initial_squared_error"]
    center = lambda T: -T[:3, :3].T @ T[:3, 3]
    baseline = np.linalg.norm(center(original_poses[1]) - center(original_poses[0]))
    assert np.linalg.norm(center(adjusted_poses[1]) - center(adjusted_poses[0])) == pytest.approx(baseline, abs=1e-12)
    assert report["initial_baseline"] == pytest.approx(baseline)
    assert report["final_baseline"] == pytest.approx(baseline, abs=1e-12)
    assert report["scale_factor"] == pytest.approx(baseline / report["optimized_baseline"])
    residual = np.array([pixels(adjusted_points[point:point+1], adjusted_poses[camera])[0] - uv
                         for camera, point, uv in observations])
    assert float(np.sum(residual**2)) == pytest.approx(report["final_squared_error"], abs=1e-10)
    for camera in range(len(adjusted_poses)):
        accepted, rows, _ = check_pose(K, adjusted_poses[camera], adjusted_points,
                                       pixels(xyz, true_poses[camera]), SIZE, 30)
        assert accepted and len(rows) == len(xyz)
    np.testing.assert_array_equal(initial_points, original_points)
    for before, after in zip(original_poses, initial_poses):
        np.testing.assert_array_equal(before, after)


@pytest.mark.parametrize("invalid_baseline", [0., np.nan])
def test_bundle_adjustment_rejects_degenerate_refined_second_anchor(monkeypatch, invalid_baseline):
    from types import SimpleNamespace
    import segment_gaussian.frontend_geometry as geometry

    xyz, poses = scene(60)
    poses += [poses[2].copy() for _ in range(3)]
    observations = observations_for(xyz, poses)

    def collapse_anchor(residual, initial, **kwargs):
        candidate = initial.copy()
        # Camera 1 is the first active block; camera 0 is identity and fixed.
        candidate[:6] = [0., 0., 0., invalid_baseline, 0., 0.]
        return SimpleNamespace(x=candidate, nfev=1)

    monkeypatch.setattr(geometry, "least_squares", collapse_anchor)
    result, adjusted, report = local_bundle_adjust(
        K, xyz, poses, observations, SIZE, refine_second_anchor=True)
    assert not report["accepted"] and "degenerate baseline" in report["reason"]
    assert report["active_cameras"] == [1, 3, 4, 5]
    np.testing.assert_array_equal(result, xyz)
    for before, after in zip(poses, adjusted):
        np.testing.assert_array_equal(before, after)


def test_bundle_adjustment_rejects_unanchored_and_unsupported_candidates():
    xyz, poses = scene(60)
    observations = observations_for(xyz, poses)
    unanchored = [poses[0], poses[0], poses[2]]
    result, cameras, report = local_bundle_adjust(K, xyz, unanchored, observations, SIZE)
    assert not report["accepted"] and "anchor scale" in report["reason"]
    np.testing.assert_array_equal(result, xyz)
    for before, after in zip(unanchored, cameras):
        np.testing.assert_array_equal(after, before)
    sparse = [item for item in observations if item[0] < 2 or item[1] < 10]
    result, cameras, report = local_bundle_adjust(K, xyz, poses, sparse, SIZE)
    assert not report["accepted"]
    np.testing.assert_array_equal(result, xyz)
    for before, after in zip(poses, cameras):
        np.testing.assert_array_equal(after, before)


def test_projection_derivatives_match_independent_finite_differences():
    from segment_gaussian.frontend_geometry import _projection_derivatives

    xyz = scene(60)[0][:4]
    rvec, tvec = np.array([.07, -.03, .02]), np.array([-.5, .1, .2])
    camera_jac, point_jac = _projection_derivatives(K, rvec, tvec, xyz)
    parameters = np.r_[rvec, tvec]

    def projected(parameters, points=xyz):
        T = np.eye(4)
        T[:3, :3] = cv2.Rodrigues(parameters[:3])[0]
        T[:3, 3] = parameters[3:]
        return pixels(points, T)

    step = 1e-6
    for column in range(6):
        perturbation = np.eye(6)[column] * step
        numerical = (projected(parameters + perturbation) - projected(parameters - perturbation)) / (2 * step)
        np.testing.assert_allclose(camera_jac[:, column], numerical.ravel(), atol=1e-6, rtol=1e-6)
    for point in range(len(xyz)):
        for axis in range(3):
            delta = np.zeros_like(xyz)
            delta[point, axis] = step
            numerical = (projected(parameters, xyz + delta) - projected(parameters, xyz - delta)) / (2 * step)
            np.testing.assert_allclose(point_jac[point, :, axis], numerical[point], atol=1e-6, rtol=1e-6)


def test_bundle_adjustment_assembled_jacobian_matches_its_residuals(monkeypatch):
    from types import SimpleNamespace
    import segment_gaussian.frontend_geometry as geometry

    xyz, poses = scene(60)
    observations = observations_for(xyz, poses)
    order = np.random.default_rng(40).permutation(len(observations))
    observations = [observations[index] for index in order]

    def inspect_solver(residual, initial, **kwargs):
        analytic = kwargs["jac"](initial).toarray()
        for column in [*range(9), *range(len(initial) - 3, len(initial))]:
            delta = np.zeros_like(initial)
            delta[column] = 1e-6
            numerical = (residual(initial + delta) - residual(initial - delta)) / 2e-6
            np.testing.assert_allclose(analytic[:, column], numerical, atol=1e-6, rtol=1e-6)
        return SimpleNamespace(x=initial.copy(), nfev=0)

    monkeypatch.setattr(geometry, "least_squares", inspect_solver)
    _, _, report = local_bundle_adjust(K, xyz, poses, observations, SIZE)
    assert report["accepted"], report


@pytest.mark.parametrize("outlier_px, expected_scale", [(4., .5), (8., .25)])
def test_bundle_adjustment_backtracks_real_projection_outlier(monkeypatch, outlier_px, expected_scale):
    from types import SimpleNamespace
    import segment_gaussian.frontend_geometry as geometry

    xyz, poses = scene(100)
    initial_points = xyz.copy()
    initial_points[:, 0] += xyz[:, 2] * 1.2 / K[0, 0]
    candidate = xyz.copy()
    candidate[0, 0] += xyz[0, 2] * outlier_px / K[0, 0]
    observations = observations_for(xyz, poses)
    original_points = initial_points.copy()
    original_poses = [T.copy() for T in poses]
    original_uv = np.array([uv.copy() for _, _, uv in observations])

    def residuals(points, cameras):
        return np.array([pixels(points[point:point + 1], cameras[camera])[0] - uv
                         for camera, point, uv in observations])

    before = residuals(initial_points, poses)
    full = residuals(candidate, poses)
    assert np.max(np.linalg.norm(before, axis=1)) < 3.
    assert np.max(np.linalg.norm(full, axis=1)) > 3.
    assert np.sum(full**2) < np.sum(before**2)

    def inject_candidate(fun, initial, **kwargs):
        assert kwargs["max_nfev"] == 30
        parameters = initial.copy()
        parameters[6:] = candidate.ravel()
        return SimpleNamespace(x=parameters, nfev=1)

    monkeypatch.setattr(geometry, "least_squares", inject_candidate)
    result, adjusted, report = local_bundle_adjust(K, initial_points, poses, observations, SIZE)
    assert report["accepted"], report
    assert 0. < report["step_scale"] < 1.
    assert report["step_scale"] == expected_scale
    np.testing.assert_allclose(result, initial_points + expected_scale * (candidate - initial_points))
    after = residuals(result, adjusted)
    assert np.isfinite(result).all() and np.isfinite(after).all()
    assert np.max(np.linalg.norm(after, axis=1)) <= 3.
    assert np.sum(after**2) < np.sum(before**2)
    assert report["initial_squared_error"] == pytest.approx(np.sum(before**2))
    assert report["final_squared_error"] == pytest.approx(np.sum(after**2))
    assert report["max_reprojection_px"] == pytest.approx(np.max(np.linalg.norm(after, axis=1)))
    assert set(report["cameras"]) == {0, 1, 2}
    for camera, T in enumerate(adjusted):
        assert np.isfinite(T).all()
        assert ((result @ T[:3, :3].T + T[:3, 3])[:, 2] > 1e-8).all()
        accepted, rows, _ = check_pose(K, T, result, pixels(xyz, poses[camera]), SIZE, 30)
        assert accepted and len(rows) == len(xyz)
    for camera in (0, 1):
        np.testing.assert_array_equal(adjusted[camera], original_poses[camera])
    np.testing.assert_array_equal(initial_points, original_points)
    for before_pose, after_pose in zip(original_poses, poses):
        np.testing.assert_array_equal(after_pose, before_pose)
    np.testing.assert_array_equal([uv for _, _, uv in observations], original_uv)


@pytest.mark.parametrize("failure", ["remaining_outlier", "worsening", "nan", "inf"])
def test_bundle_adjustment_backtracking_is_bounded_and_rolls_back(monkeypatch, failure):
    from types import SimpleNamespace
    import segment_gaussian.frontend_geometry as geometry

    xyz, poses = scene(100)
    initial_points = xyz.copy()
    initial_points[:, 0] += xyz[:, 2] * 1.2 / K[0, 0]
    candidate = xyz.copy()
    if failure == "remaining_outlier":
        initial_points[0, 0] = xyz[0, 0] + xyz[0, 2] * 4. / K[0, 0]
        candidate[0, 0] += xyz[0, 2] * 8. / K[0, 0]
    else:
        candidate[:, 0] += xyz[:, 2] * 2.4 / K[0, 0]
    observations = observations_for(xyz, poses)
    original_points = initial_points.copy()
    original_poses = [T.copy() for T in poses]
    attempts = []
    rodrigues = cv2.Rodrigues

    def count_candidate_rotations(value, *args, **kwargs):
        if np.asarray(value).shape == (3,):
            attempts.append(1)
            assert len(attempts) <= 9  # Full candidate plus at most eight halvings.
        return rodrigues(value, *args, **kwargs)

    def inject_candidate(fun, initial, **kwargs):
        parameters = initial.copy()
        parameters[6:] = candidate.ravel()
        attempts.clear()  # Exclude the initial-state evaluation before the solver call.
        if failure in ("nan", "inf"):
            parameters[6] = float(failure)
        return SimpleNamespace(x=parameters, nfev=1)

    monkeypatch.setattr(geometry, "least_squares", inject_candidate)
    monkeypatch.setattr(cv2, "Rodrigues", count_candidate_rotations)
    result, adjusted, report = local_bundle_adjust(K, initial_points, poses, observations, SIZE)
    assert not report["accepted"], report
    assert len(attempts) == (1 if failure in ("nan", "inf") else 9)
    if failure == "worsening":
        before = np.concatenate([pixels(initial_points, T) - pixels(xyz, T) for T in poses])
        after = np.concatenate([pixels(candidate, T) - pixels(xyz, T) for T in poses])
        assert np.max(np.linalg.norm(after, axis=1)) < 3.
        assert np.sum(after**2) > np.sum(before**2) > 0.
    np.testing.assert_array_equal(result, original_points)
    np.testing.assert_array_equal(initial_points, original_points)
    for original, returned, after_call in zip(original_poses, adjusted, poses):
        np.testing.assert_array_equal(returned, original)
        np.testing.assert_array_equal(after_call, original)


def test_bundle_adjustment_rejects_remaining_outlier_even_when_global_error_does_not_increase(monkeypatch):
    from types import SimpleNamespace
    import segment_gaussian.frontend_geometry as geometry

    xyz, poses = scene(100)
    damaged = xyz.copy()
    damaged[0, 0] += .1
    observations = observations_for(xyz, poses)
    monkeypatch.setattr(geometry, "least_squares", lambda fun, initial, **kwargs:
                        SimpleNamespace(x=initial.copy(), nfev=1))
    result, adjusted, report = local_bundle_adjust(K, damaged, poses, observations, SIZE)
    assert not report["accepted"] and report["max_reprojection_px"] > 3.
    np.testing.assert_array_equal(result, damaged)
    for original, after in zip(poses, adjusted):
        np.testing.assert_array_equal(original, after)


def test_validation_and_small_inputs_fail_explicitly():
    T, xyz, valid, report = bootstrap_pair(K, np.empty((0, 2)), np.empty((0, 2)), SIZE)
    assert T is None and xyz.shape == (0, 3) and not valid.any() and report["reason"]
    T, indices, report = pose_from_landmarks(K, np.zeros((10, 3)), np.zeros((10, 2)), SIZE)
    assert T is None and not len(indices) and report["reason"]
    assert report["status"] == "failed" and "proposal_world_to_camera" not in report
    with pytest.raises(ValueError, match="lengths differ"):
        triangulate(K, np.eye(4), np.eye(4), np.zeros((1, 2)), np.zeros((2, 2)))
    with pytest.raises(ValueError, match="positive focal"):
        bootstrap_pair(np.zeros((3, 3)), np.zeros((50, 2)), np.zeros((50, 2)), SIZE)
    with pytest.raises(ValueError, match="world-to-camera"):
        triangulate(K, np.zeros((4, 4)), np.eye(4), np.zeros((1, 2)), np.zeros((1, 2)))
    xyz, poses = scene(60)
    with pytest.raises(ValueError, match="camera or point index"):
        local_bundle_adjust(K, xyz, poses, [(9, 0, np.zeros(2))], SIZE)
    with pytest.raises(ValueError, match="Duplicate"):
        local_bundle_adjust(K, xyz, poses, [(0, 0, np.zeros(2))] * 2, SIZE)
