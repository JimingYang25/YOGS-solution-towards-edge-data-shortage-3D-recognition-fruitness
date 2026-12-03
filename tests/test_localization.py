import numpy as np

from segment_gaussian.geometry import project
from segment_gaussian.localization import estimate_pose, unique_pairs


def test_unique_pairs_rejects_ambiguity_and_duplicate_point_assignments():
    votes = [
        (0, 10), (0, 10),
        (1, 20), (1, 21),
        (2, 30), (3, 30),
        (4, 40),
    ]
    assert unique_pairs(votes) == [(0, 10), (4, 40)]


def test_pose_uses_frozen_training_normalization():
    rng = np.random.default_rng(4)
    xyz = rng.uniform([-1, -1, 4], [1, 1, 7], size=(100, 3))
    K = np.array([[365., 0, 336.], [0, 365., 212.], [0, 0, 1.]])
    original = np.eye(4)
    original[:3, 3] = [0.2, -0.1, 0.3]
    uv, _ = project(xyz, original, K)

    center = np.array([0.3, -0.2, 0.5])
    scale = 2.4
    normalization = {
        "center_in_colmap_world": center.tolist(),
        "scale_in_colmap_world": scale,
    }
    T, result = estimate_pose(xyz, uv, K, normalization)
    assert result["status"] == "localized"
    assert result["inliers"] == len(xyz)
    projected, depth = project((xyz - center) / scale, T, K)
    assert (depth > 0).all()
    np.testing.assert_allclose(projected, uv, atol=1e-5)


def test_pose_reports_insufficient_correspondences():
    T, result = estimate_pose(
        np.zeros((10, 3)), np.zeros((10, 2)), np.eye(3), {}
    )
    assert T is None
    assert result["status"] == "failed"


def test_pose_rejects_nonfinite_correspondences():
    xyz = np.ones((40, 3))
    xyz[0, 0] = np.nan
    T, result = estimate_pose(xyz, np.zeros((40, 2)), np.eye(3), {})
    assert T is None
    assert result["reason"] == "Nonfinite correspondences"


def test_optical_flow_preserves_map_ids_and_coordinate_convention():
    import cv2
    from segment_gaussian.localization import track_map_points

    rng = np.random.default_rng(8)
    previous = rng.integers(0, 256, (512, 640), dtype=np.uint8)
    previous = cv2.GaussianBlur(previous, (3, 3), 0.7)

    transform = np.array([[1., 0., 2.], [0., 1., 1.]], dtype=np.float32)
    current = cv2.warpAffine(previous, transform, (640, 512))

    # Keep the tracking windows inside the image at every pyramid level.
    x, y = np.meshgrid(
        np.arange(192, 449, 32),
        np.arange(192, 321, 32),
    )
    uv = np.column_stack((x.ravel(), y.ravel())).astype(np.float32) + 0.5
    point_ids = np.arange(len(uv), dtype=np.int64) + 100

    tracked, retained_ids = track_map_points(
        previous, current, uv, point_ids
    )

    assert len(retained_ids) >= 0.9 * len(point_ids)
    assert len(np.unique(retained_ids)) == len(retained_ids)
    assert np.isin(retained_ids, point_ids).all()

    expected = uv[retained_ids - 100] + [2., 1.]
    np.testing.assert_allclose(tracked, expected, atol=0.2)


def test_optical_flow_accepts_empty_tracks():
    from segment_gaussian.localization import track_map_points

    image = np.zeros((64, 64), dtype=np.uint8)
    tracked, point_ids = track_map_points(
        image, image, np.empty((0, 2)), np.empty(0, dtype=np.int64)
    )
    assert tracked.shape == (0, 2)
    assert point_ids.shape == (0,)


def test_optical_flow_rejects_duplicate_map_ids():
    import pytest
    from segment_gaussian.localization import track_map_points

    image = np.zeros((64, 64), dtype=np.uint8)
    with pytest.raises(ValueError, match="unique map-point IDs"):
        track_map_points(image, image, [[20., 20.], [30., 30.]], [5, 5])


def test_track_pose_preserves_fixed_map_and_removes_geometric_outliers(monkeypatch):
    from types import SimpleNamespace
    import segment_gaussian.localization as localization

    rng = np.random.default_rng(12)
    xyz = rng.uniform([-1., -1., 4.], [1., 1., 7.], size=(100, 3))
    ids = np.arange(100, 200, dtype=np.int64)
    points = {
        int(point_id): SimpleNamespace(xyz=point.copy())
        for point_id, point in zip(ids, xyz)
    }
    K = np.array([[365., 0., 336.], [0., 365., 212.], [0., 0., 1.]])
    original = np.eye(4)
    original[:3, 3] = [0.2, -0.1, 0.3]
    uv, _ = project(xyz, original, K)
    measured = uv.copy()
    measured[-5:] += [80., -80.]

    monkeypatch.setattr(
        localization, "track_map_points",
        lambda *args: (measured.copy(), ids.copy()),
    )
    normalization = {
        "center_in_colmap_world": [0.3, -0.2, 0.5],
        "scale_in_colmap_world": 2.4,
    }
    retained_uv, retained_ids, T, metrics = localization.track_pose(
        None, None, uv, ids, points, K, normalization
    )

    assert metrics["status"] == "localized"
    np.testing.assert_array_equal(retained_ids, ids[:-5])
    np.testing.assert_allclose(retained_uv, uv[:-5])
    normalized = (xyz[:-5] - [0.3, -0.2, 0.5]) / 2.4
    predicted, depth = project(normalized, T, K)
    assert (depth > 0).all()
    np.testing.assert_allclose(predicted, retained_uv, atol=1e-5)

    for point_id, original_point in zip(ids, xyz):
        np.testing.assert_array_equal(points[int(point_id)].xyz, original_point)


def test_track_pose_keeps_insufficient_tracks_as_a_failed_pose(monkeypatch):
    from types import SimpleNamespace
    import segment_gaussian.localization as localization

    ids = np.arange(5, dtype=np.int64)
    uv = np.zeros((5, 2), dtype=np.float32)
    points = {
        int(point_id): SimpleNamespace(xyz=np.array([0., 0., 5.]))
        for point_id in ids
    }
    monkeypatch.setattr(
        localization, "track_map_points",
        lambda *args: (uv.copy(), ids.copy()),
    )

    retained_uv, retained_ids, T, metrics = localization.track_pose(
        None, None, uv, ids, points, np.eye(3), {}
    )
    assert T is None
    assert metrics["status"] == "failed"
    assert metrics["retained_tracks"] == 5
    np.testing.assert_array_equal(retained_ids, ids)
    np.testing.assert_array_equal(retained_uv, uv)


def test_anchor_tracks_selects_best_unique_training_observations():
    from types import SimpleNamespace
    from segment_gaussian.localization import anchor_tracks

    def observation(point_id, xy):
        return SimpleNamespace(
            point3D_id=point_id,
            xy=np.asarray(xy, dtype=np.float64),
            has_point3D=lambda: True,
        )

    points = {
        10: SimpleNamespace(
            xyz=np.array([0.2, -0.3, 4.4]), error=0.2
        ),
        20: SimpleNamespace(
            xyz=np.array([2.2, 1.7, 4.4]), error=0.2
        ),
        30: SimpleNamespace(
            xyz=np.array([0.2, -0.3, -1.6]), error=0.2
        ),
        40: SimpleNamespace(
            xyz=np.array([0.2, -0.3, 4.4]), error=4.0
        ),
        50: SimpleNamespace(
            xyz=np.array([0.2, -0.3, 4.4]), error=0.2
        ),
    }
    image = SimpleNamespace(points2D=[
        observation(10, [10., 10.]),   # Excessive reprojection error.
        observation(10, [0.8, 0.8]),   # Valid, but less accurate.
        observation(20, [0.5, 0.5]),
        observation(10, [0., 0.]),     # Best observation for point 10.
        observation(10, [1., 1.]),     # Must not replace the better one.
        observation(30, [0., 0.]),     # Behind the camera.
        observation(40, [0., 0.]),     # Unreliable training point.
        observation(50, [np.nan, 0.]),
    ])
    normalization = {
        "center_in_colmap_world": [0.2, -0.3, 0.4],
        "scale_in_colmap_world": 2.0,
    }
    before = {
        point_id: point.xyz.copy()
        for point_id, point in points.items()
    }

    uv, ids = anchor_tracks(
        image, points, np.eye(3), np.eye(4), normalization
    )

    np.testing.assert_array_equal(ids, [10, 20])
    np.testing.assert_allclose(uv, [[0., 0.], [0.5, 0.5]], atol=1e-6)
    for point_id, point in points.items():
        np.testing.assert_array_equal(point.xyz, before[point_id])