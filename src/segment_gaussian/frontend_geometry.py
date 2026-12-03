"""Conservative calibrated geometry; consistency does not establish scene stationarity.

Pixels and K use geometric pixel centers (array [0, 0] is (0.5, 0.5)).
Inputs must already be undistorted. Poses are 4x4 world-to-camera matrices;
image_size is (width, height). No pixel-center offset is applied here.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix


def _rows(value, columns, name):
    value = np.asarray(value, dtype=np.float64)
    if value.ndim != 2 or value.shape[1] != columns:
        raise ValueError(f"{name} must have shape (N, {columns})")
    return np.ascontiguousarray(value)


def _intrinsics(K):
    K = np.asarray(K, dtype=np.float64)
    if (K.shape != (3, 3) or not np.isfinite(K).all()
            or K[0, 0] <= 0 or K[1, 1] <= 0
            or not np.allclose(K[2], [0, 0, 1])
            or not np.allclose([K[0, 1], K[1, 0]], 0)):
        raise ValueError("K must be finite pinhole intrinsics with positive focal lengths")
    return K


def _pose(T):
    T = np.asarray(T, dtype=np.float64)
    if (T.shape != (4, 4) or not np.isfinite(T).all()
            or not np.allclose(T[3], [0, 0, 0, 1])
            or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(T[:3, :3]), 1, atol=1e-5)):
        raise ValueError("Pose must be a finite rigid world-to-camera 4x4 matrix")
    return T


def _size(image_size):
    size = np.asarray(image_size, dtype=np.float64)
    if size.shape != (2,) or not np.isfinite(size).all() or (size <= 0).any():
        raise ValueError("image_size must be positive (width, height)")
    return size


def _support(uv, image_size, *, require_grid=False):
    size = _size(image_size)
    inside = np.isfinite(uv).all(axis=1) & (uv >= 0).all(axis=1) & (uv < size).all(axis=1)
    uv = uv[inside]
    span = np.ptp(uv, axis=0) / size if len(uv) else np.zeros(2)
    cells = np.floor(uv / size * [4, 3]).astype(np.int64)
    count = len(np.unique(cells, axis=0))
    area = (float(cv2.contourArea(cv2.convexHull((uv / size).astype(np.float32))))
            if len(uv) >= 3 else 0.0)
    spatial = count >= 6 if require_grid else area >= 0.10
    return bool(spatial and (span >= 0.35).all()), {
        "grid_cells": count, "x_span_fraction": float(span[0]),
        "y_span_fraction": float(span[1]), "convex_hull_area_fraction": area,
    }


def _project(K, T, xyz):
    camera = xyz @ T[:3, :3].T + T[:3, 3]
    pixels = camera @ K.T
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        uv = pixels[:, :2] / pixels[:, 2, None]
    return uv, camera[:, 2]


def project_visible_landmarks(K, T, xyz, image_size, allowed):
    """Return (original-row ids, projected UV, spatial-support report).

    Visibility means positive depth, in-image projection and an allowed floor(UV)
    pixel; this does not establish occlusion or change the map.
    """
    K, T, size = _intrinsics(K), _pose(T), _size(image_size)
    xyz = _rows(xyz, 3, "xyz")
    allowed = np.asarray(allowed)
    if allowed.dtype != np.bool_ or allowed.shape != (size[1], size[0]):
        raise ValueError("allowed must be a boolean array of shape (height, width)")
    ids = np.flatnonzero(np.isfinite(xyz).all(axis=1))
    with np.errstate(over="ignore", invalid="ignore"):
        uv, depth = _project(K, T, xyz[ids])
    inside = (np.isfinite(depth) & (depth > 0) & np.isfinite(uv).all(axis=1)
              & (uv >= 0).all(axis=1) & (uv < size).all(axis=1))
    ids, uv = ids[inside], uv[inside]
    pixel = np.floor(uv).astype(np.int64)
    keep = allowed[pixel[:, 1], pixel[:, 0]]
    ids, uv = ids[keep], uv[keep]
    support, report = _support(uv, size)
    return ids.astype(np.int64, copy=False), uv, {
        "visible_landmarks": len(ids), "support_sufficient": support, **report,
    }


def match_descriptors(a, b):
    """Unique mutual ORB matches, with a strict 0.75 Hamming ratio both ways.

    None and empty inputs produce an empty (0, 2) int64 array. Malformed
    nonempty descriptors raise ValueError; OpenCV failures return no matches.
    """
    empty = np.empty((0, 2), dtype=np.int64)
    if a is None or b is None:
        return empty
    a, b = np.asarray(a), np.asarray(b)
    for descriptors in (a, b):
        if descriptors.size and (descriptors.ndim != 2 or descriptors.shape[1] != 32
                                 or descriptors.dtype != np.uint8):
            raise ValueError("ORB descriptors must be uint8 arrays of shape (N, 32)")
    if not a.size or not b.size or len(a) < 2 or len(b) < 2:
        return empty
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    try:
        forward = matcher.knnMatch(np.ascontiguousarray(a), np.ascontiguousarray(b), k=2)
        backward = matcher.knnMatch(np.ascontiguousarray(b), np.ascontiguousarray(a), k=2)
    except cv2.error:
        return empty
    reverse = {pair[0].queryIdx: pair[0].trainIdx for pair in backward
               if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance}
    pairs = [(pair[0].queryIdx, pair[0].trainIdx) for pair in forward
             if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance
             and reverse.get(pair[0].trainIdx) == pair[0].queryIdx]
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2)


def triangulate(K, Ta, Tb, ua, ub):
    """Return (xyz[N,3], valid[N], parallax_degrees[N]); invalid xyz may be NaN."""
    K, Ta, Tb = _intrinsics(K), _pose(Ta), _pose(Tb)
    ua, ub = _rows(ua, 2, "ua"), _rows(ub, 2, "ub")
    if len(ua) != len(ub):
        raise ValueError("Two-view correspondence lengths differ")
    xyz = np.full((len(ua), 3), np.nan)
    angles = np.zeros(len(ua))
    valid = np.zeros(len(ua), dtype=bool)
    indices = np.flatnonzero(np.isfinite(ua).all(axis=1) & np.isfinite(ub).all(axis=1))
    if not len(indices):
        return xyz, valid, angles
    try:
        homogeneous = cv2.triangulatePoints(K @ Ta[:3], K @ Tb[:3],
                                          ua[indices].T, ub[indices].T).T
    except cv2.error:
        return xyz, valid, angles
    good = np.isfinite(homogeneous).all(axis=1) & (np.abs(homogeneous[:, 3]) > 1e-12)
    indices = indices[good]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        xyz[indices] = homogeneous[good, :3] / homogeneous[good, 3, None]
    pa, za = _project(K, Ta, xyz[indices])
    pb, zb = _project(K, Tb, xyz[indices])
    ca = -Ta[:3, :3].T @ Ta[:3, 3]
    cb = -Tb[:3, :3].T @ Tb[:3, 3]
    ra, rb = xyz[indices] - ca, xyz[indices] - cb
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        cosine = np.sum(ra * rb, axis=1) / (np.linalg.norm(ra, axis=1) * np.linalg.norm(rb, axis=1))
        angles[indices] = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
    valid[indices] = (
        np.isfinite(xyz[indices]).all(axis=1) & np.isfinite(pa).all(axis=1)
        & np.isfinite(pb).all(axis=1) & np.isfinite(angles[indices])
        & (za > 0) & (zb > 0) & (angles[indices] >= 2.0)
        & (np.linalg.norm(pa - ua[indices], axis=1) <= 3.0)
        & (np.linalg.norm(pb - ub[indices], axis=1) <= 3.0)
    )
    return xyz, valid, angles


def _refine_relative_pose(K, T, ua, ub):
    """All-inlier Sampson refinement with a unit translation and five pose DOFs."""
    a = np.column_stack((ua, np.ones(len(ua)))) @ np.linalg.inv(K).T
    b = np.column_stack((ub, np.ones(len(ub)))) @ np.linalg.inv(K).T
    direction = T[:3, 3] / np.linalg.norm(T[:3, 3])
    basis = np.linalg.svd(direction.reshape(1, 3), full_matrices=True)[2][1:].T
    initial = np.r_[cv2.Rodrigues(T[:3, :3])[0].ravel(), 0., 0.]

    def pose(parameters):
        result = np.eye(4)
        result[:3, :3] = cv2.Rodrigues(parameters[:3])[0]
        t = direction + basis @ parameters[3:]
        result[:3, 3] = t / np.linalg.norm(t)
        return result

    def residual(parameters):
        candidate = pose(parameters)
        x, y, z = candidate[:3, 3]
        E = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]]) @ candidate[:3, :3]
        ea, etb = a @ E.T, b @ E
        denominator = np.sqrt((ea[:, :2]**2).sum(1) + (etb[:, :2]**2).sum(1))
        return (ea*b).sum(1) / np.maximum(denominator, 1e-12) * np.mean([K[0, 0], K[1, 1]])

    before = residual(initial)
    result = least_squares(residual, initial, loss="huber", f_scale=1., max_nfev=30)
    after = residual(result.x)
    report = {"nfev": int(result.nfev), "initial_squared_error": float(before @ before),
              "final_squared_error": float(after @ after)}
    if (not np.isfinite(result.x).all() or not np.isfinite(after).all()
            or report["final_squared_error"] > report["initial_squared_error"]):
        raise ValueError("Relative-pose refinement did not improve finite epipolar residuals")
    return pose(result.x), report


def bootstrap_pair(K, ua, ub, image_size):
    """Return (T_second or None, xyz[N,3], valid[N], metrics).

    The first camera is identity and translation has arbitrary unit scale.
    A dominant homography is conservatively rejected, including planar scenes.
    """
    K, size = _intrinsics(K), _size(image_size)
    ua, ub = _rows(ua, 2, "ua"), _rows(ub, 2, "ub")
    if len(ua) != len(ub):
        raise ValueError("Two-view correspondence lengths differ")
    xyz, valid = np.full((len(ua), 3), np.nan), np.zeros(len(ua), dtype=bool)
    metrics = {"status": "failed", "correspondences": len(ua)}

    def fail(reason):
        return None, xyz, np.zeros(len(ua), dtype=bool), {**metrics, "reason": reason}

    finite = (np.isfinite(ua).all(axis=1) & np.isfinite(ub).all(axis=1)
              & (ua >= 0).all(axis=1) & (ua < size).all(axis=1)
              & (ub >= 0).all(axis=1) & (ub < size).all(axis=1))
    indices = np.flatnonzero(finite)
    if len(indices) < 50:
        return fail("Fewer than 50 finite in-image correspondences")
    a, b = ua[indices], ub[indices]
    try:
        _, hmask = cv2.findHomography(a, b, cv2.RANSAC, 1.5, confidence=0.999)
        homography_ratio = float(np.count_nonzero(hmask) / len(a)) if hmask is not None else 0.0
        metrics["homography_ratio"] = homography_ratio
        if homography_ratio >= 0.9:
            return fail("Homography-dominant correspondences (planar, rotation or low parallax)")
        E, emask = cv2.findEssentialMat(a, b, K, method=cv2.RANSAC, prob=0.999, threshold=1.5)
        if E is None or emask is None:
            return fail("Essential RANSAC failed")
        # OpenCV may return stacked essential solutions; test each using the E mask.
        if E.ndim != 2 or E.shape[1] != 3 or E.shape[0] % 3:
            return fail("Invalid essential matrix")
        best = None
        for essential in E.reshape(-1, 3, 3):
            _, R, t, recovered = cv2.recoverPose(essential, a, b, K, mask=emask.copy())
            if recovered is None:
                continue
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, t.ravel()
            candidate_xyz, candidate_valid, angles = triangulate(K, np.eye(4), T, a, b)
            candidate_valid &= recovered.ravel().astype(bool) & emask.ravel().astype(bool)
            if best is None or candidate_valid.sum() > best[2].sum():
                best = T, candidate_xyz, candidate_valid, angles
    except cv2.error as error:
        return fail(f"OpenCV two-view failure: {error}")
    if best is None:
        return fail("Pose recovery failed")
    T, candidate_xyz, candidate_valid, angles = best
    if candidate_valid.sum() >= 50:
        try:
            T, refinement = _refine_relative_pose(K, T, a[candidate_valid], b[candidate_valid])
            refined_xyz, refined_valid, angles = triangulate(K, np.eye(4), T, a, b)
            candidate_valid &= refined_valid
            candidate_xyz = refined_xyz
            metrics["relative_pose_refinement"] = refinement
        except (ValueError, RuntimeError, FloatingPointError, cv2.error) as error:
            return fail(f"Relative-pose refinement failed: {error}")
    xyz[indices], valid[indices] = candidate_xyz, candidate_valid
    count = int(valid.sum())
    metrics.update(inliers=count, inlier_ratio=count / len(ua))
    if count < 50 or metrics["inlier_ratio"] < 0.3:
        return fail("Insufficient triangulated consensus or parallax")
    support_a, report_a = _support(ua[valid], size, require_grid=True)
    support_b, report_b = _support(ub[valid], size, require_grid=True)
    metrics.update(support_first=report_a, support_second=report_b,
                   median_parallax_degrees=float(np.median(angles[candidate_valid])))
    if not support_a or not support_b:
        return fail("Insufficient spatial support in one or both images")
    return T, xyz, valid, {**metrics, "status": "initialized"}


def check_pose(K, T, xyz, uv, image_size, minimum, *, require_grid=False):
    predicted, depth = _project(K, T, xyz)
    errors = np.linalg.norm(predicted - uv, axis=1)
    size = _size(image_size)
    keep = (np.isfinite(errors) & np.isfinite(depth) & (depth > 0) & (errors <= 3.0)
            & np.isfinite(xyz).all(axis=1) & np.isfinite(uv).all(axis=1)
            & (uv >= 0).all(axis=1) & (uv < size).all(axis=1))
    indices = np.flatnonzero(keep)
    support, report = _support(uv[indices], size, require_grid=require_grid)
    ratio = len(indices) / max(len(xyz), 1)
    p95 = float(np.percentile(errors[indices], 95)) if len(indices) else float("inf")
    metrics = {"correspondences": len(xyz), "inliers": len(indices), "inlier_ratio": ratio,
               "p95_reprojection_px": p95, "support": report}
    accepted = len(indices) >= minimum and ratio >= 0.3 and p95 <= 3.0 and support
    return accepted, indices, metrics


def pose_from_landmarks(K, xyz, uv, image_size, minimum=30, *, require_grid=False):
    """Return (T or None, original-row inlier indices, metrics) using fixed-map PnP.

    A refined pose failing only spatial support is exposed in metrics as
    proposal_world_to_camera; it remains unadmitted with None and empty indices.
    """
    K, size = _intrinsics(K), _size(image_size)
    xyz, uv = _rows(xyz, 3, "xyz"), _rows(uv, 2, "uv")
    if len(xyz) != len(uv):
        raise ValueError("Landmark/observation lengths differ")
    if not isinstance(minimum, (int, np.integer)) or minimum < 30:
        raise ValueError("minimum must be an integer >= 30")
    empty = np.empty(0, dtype=np.int64)
    metrics = {"status": "failed", "correspondences": len(xyz)}
    finite = (np.isfinite(xyz).all(axis=1) & np.isfinite(uv).all(axis=1)
              & (uv >= 0).all(axis=1) & (uv < size).all(axis=1))
    indices = np.flatnonzero(finite)
    if len(indices) < minimum:
        return None, empty, {**metrics, "reason": "Insufficient finite in-image landmarks"}
    try:
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            xyz[indices], uv[indices], K, None, iterationsCount=10000,
            reprojectionError=3.0, confidence=0.999, flags=cv2.SOLVEPNP_EPNP,
        )
        consensus = 0 if inliers is None else len(inliers)
        if not ok or consensus < minimum or consensus / len(xyz) < 0.3:
            return None, empty, {**metrics, "reason": "Insufficient PnP consensus",
                                 "ransac_inliers": consensus, "ransac_inlier_ratio": consensus / len(xyz)}
        selected = indices[inliers.ravel()]
        rvec, tvec = cv2.solvePnPRefineLM(xyz[selected], uv[selected], K, None, rvec, tvec)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = cv2.Rodrigues(rvec)[0], tvec.ravel()
    except cv2.error as error:
        return None, empty, {**metrics, "reason": f"OpenCV PnP failure: {error}"}
    if not np.isfinite(T).all():
        return None, empty, {**metrics, "reason": "Nonfinite refined pose"}
    accepted, indices, checks = check_pose(K, T, xyz, uv, size, minimum, require_grid=require_grid)
    if not accepted:
        if (checks["inliers"] >= minimum and checks["inlier_ratio"] >= 0.3
                and checks["p95_reprojection_px"] <= 3.0
                and not _support(uv[indices], size, require_grid=require_grid)[0]):
            checks["proposal_world_to_camera"] = T.tolist()
        return None, empty, {**checks, "status": "failed", "reason": "Refined PnP failed consensus or spatial support"}
    return T, indices, {**checks, "status": "localized"}


def _projection_derivatives(K, rvec, tvec, xyz):
    _, camera_jacobian = cv2.projectPoints(xyz, rvec, tvec, K, None)
    R = cv2.Rodrigues(rvec)[0]
    camera = xyz @ R.T + tvec
    x, y, z = camera.T
    projection = np.zeros((len(xyz), 2, 3))
    projection[:, 0, 0], projection[:, 1, 1] = K[0, 0] / z, K[1, 1] / z
    projection[:, 0, 2] = -K[0, 0] * x / z**2
    projection[:, 1, 2] = -K[1, 1] * y / z**2
    return camera_jacobian[:, :6], projection @ R


def local_bundle_adjust(K, points, poses, observations, image_size=None, *, refine_second_anchor=False):
    """Return (points_new, poses_new, metrics); rejection returns unchanged copies.

    Fix the first two poses and optimize the last up to three remaining cameras
    and points seen by at least two cameras. With refine_second_anchor=True,
    also optimize camera 1 and restore the original first-to-second baseline by
    scaling the whole result about the fixed first camera center. Intermediate
    cameras outside the active window receive only this global scale transform.
    image_size is (width, height).
    shortcut: omitted image_size assumes centered K; pass the real size for cropped cameras.
    """
    K = _intrinsics(K)
    points = _rows(points, 3, "points")
    poses = [_pose(T).copy() for T in poses]
    size = _size(image_size if image_size is not None else [2 * K[0, 2], 2 * K[1, 2]])
    if len(poses) < 3 or not np.isfinite(points).all():
        raise ValueError("BA requires at least three poses and finite points")
    metrics = {"accepted": False, "refine_second_anchor": bool(refine_second_anchor),
               "gauge": "first_pose_and_baseline_norm" if refine_second_anchor else "first_two_fixed_poses"}

    def reject(reason):
        return points.copy(), [T.copy() for T in poses], {**metrics, "reason": reason}

    cameras, point_ids, measured = [], [], []
    seen = set()
    for camera, point, uv in observations:
        if (not isinstance(camera, (int, np.integer)) or not isinstance(point, (int, np.integer))
                or not 0 <= camera < len(poses) or not 0 <= point < len(points)):
            raise ValueError("Invalid BA camera or point index")
        uv = np.asarray(uv, dtype=np.float64)
        if uv.shape != (2,) or not np.isfinite(uv).all():
            raise ValueError("BA observations must be finite pixel pairs")
        if (camera, point) in seen:
            raise ValueError("Duplicate BA camera/point observation")
        seen.add((camera, point))
        cameras.append(camera)
        point_ids.append(point)
        measured.append(uv)
    cameras, point_ids = np.asarray(cameras, dtype=int), np.asarray(point_ids, dtype=int)
    measured = np.asarray(measured, dtype=float).reshape(-1, 2)
    if not len(measured):
        return reject("No observations")
    centers = [-T[:3, :3].T @ T[:3, 3] for T in poses[:2]]
    baseline = float(np.linalg.norm(centers[1] - centers[0]))
    metrics["initial_baseline"] = baseline
    if not np.isfinite(baseline) or baseline <= 1e-8:
        return reject("First two poses do not anchor scale")
    active_cameras = list(range(max(2, len(poses) - 3), len(poses)))
    if refine_second_anchor:
        active_cameras = sorted({1, *active_cameras})
    metrics["active_cameras"] = active_cameras
    counts = np.bincount(point_ids, minlength=len(points))
    active_points = np.flatnonzero(counts >= 2)
    camera_columns = {camera: 6 * i for i, camera in enumerate(active_cameras)}
    offset = 6 * len(active_cameras)
    point_columns = {int(point): offset + 3 * i for i, point in enumerate(active_points)}
    initial = np.concatenate([
        np.concatenate([cv2.Rodrigues(poses[c][:3, :3])[0].ravel(), poses[c][:3, 3]])
        for c in active_cameras
    ] + [points[active_points].ravel()])

    def unpack(parameters):
        new_poses = [T.copy() for T in poses]
        new_points = points.copy()
        for camera, column in camera_columns.items():
            new_poses[camera][:3, :3] = cv2.Rodrigues(parameters[column:column + 3])[0]
            new_poses[camera][:3, 3] = parameters[column + 3:column + 6]
        new_points[active_points] = parameters[offset:].reshape(-1, 3)
        return new_points, new_poses

    def evaluate_state(new_points, new_poses):
        camera_xyz = np.empty((len(measured), 3))
        for camera in np.unique(cameras):
            selected = cameras == camera
            T = new_poses[camera]
            camera_xyz[selected] = new_points[point_ids[selected]] @ T[:3, :3].T + T[:3, 3]
        homogeneous = camera_xyz @ K.T
        z = homogeneous[:, 2]
        denominator = np.where(np.abs(z) > 1e-8, z, np.where(z >= 0, 1e-8, -1e-8))
        residual = homogeneous[:, :2] / denominator[:, None] - measured
        return residual.ravel(), camera_xyz[:, 2]

    def admissible(new_points, new_poses, residual, depth):
        return (np.isfinite(new_points).all() and all(np.isfinite(T).all() for T in new_poses)
                and np.isfinite(residual).all() and np.isfinite(depth).all()
                and (depth > 1e-8).all()
                and np.isfinite([before @ before, residual @ residual]).all()
                and np.max(np.linalg.norm(residual.reshape(-1, 2), axis=1)) <= 3.0
                and residual @ residual <= before @ before)

    def evaluate(parameters):
        return evaluate_state(*unpack(parameters))

    def jacobian(parameters):
        new_points, new_poses = unpack(parameters)
        rows, columns, values = [], [], []
        for camera in np.unique(cameras):
            selected = np.flatnonzero(cameras == camera)
            ids = point_ids[selected]
            T = new_poses[camera]
            column = camera_columns.get(camera)
            rvec = (parameters[column:column + 3] if column is not None
                    else cv2.Rodrigues(T[:3, :3])[0].ravel())
            camera_jac, point_jac = _projection_derivatives(K, rvec, T[:3, 3], new_points[ids])
            pixel_rows = 2 * selected[:, None] + np.arange(2)
            if column is not None:
                rows.extend(np.repeat(pixel_rows.ravel(), 6))
                columns.extend(np.tile(np.arange(column, column + 6), 2 * len(selected)))
                values.extend(camera_jac.ravel())
            moving = np.array([point in point_columns for point in ids])
            point_cols = np.array([point_columns[int(point)] for point in ids[moving]], dtype=int)
            rows.extend(np.repeat(pixel_rows[moving].ravel(), 3))
            columns.extend(np.broadcast_to(point_cols[:, None, None] + np.arange(3),
                                           (len(point_cols), 2, 3)).ravel())
            values.extend(point_jac[moving].ravel())
        return coo_matrix((values, (rows, columns)), shape=(2 * len(measured), len(initial))).tocsr()

    try:
        before, initial_depth = evaluate(initial)
        if not np.isfinite(before).all() or (np.abs(initial_depth) <= 1e-8).any():
            return reject("Nonfinite or undefined initial residuals")
        # Huber has zero curvature outside its quadratic region; smooth tails stabilize BA.
        result = least_squares(lambda parameters: evaluate(parameters)[0], initial,
                               jac=jacobian, tr_solver="lsmr",
                               tr_options={"atol": 1e-10, "btol": 1e-10, "maxiter": 1000},
                               loss="soft_l1", f_scale=1.0, max_nfev=30, x_scale="jac")
        new_points, new_poses = unpack(result.x)
        optimized_center = -new_poses[1][:3, :3].T @ new_poses[1][:3, 3]
        optimized_baseline = float(np.linalg.norm(optimized_center - centers[0]))
        metrics["optimized_baseline"] = optimized_baseline
        scale = 1.0
        if refine_second_anchor:
            if not np.isfinite(optimized_baseline) or optimized_baseline <= 1e-8:
                return reject("Optimized second anchor has a degenerate baseline")
            scale = baseline / optimized_baseline
            new_points = centers[0] + scale * (new_points - centers[0])
            for T in new_poses:
                T[:3, 3] = scale * T[:3, 3] + (scale - 1) * (T[:3, :3] @ centers[0])
            new_poses[0] = poses[0].copy()
        metrics["scale_factor"] = scale
        final_center = -new_poses[1][:3, :3].T @ new_poses[1][:3, 3]
        metrics["final_baseline"] = float(np.linalg.norm(final_center - centers[0]))
        after, depth = evaluate_state(new_points, new_poses)
        step_scale = 1.0
        # Robust optimization can reduce total error while exceeding the hard pixel limit.
        while (not refine_second_anchor and step_scale > 1/256
               and np.isfinite(result.x).all() and not admissible(new_points, new_poses, after, depth)):
            step_scale /= 2
            new_points, new_poses = unpack(initial + step_scale * (result.x - initial))
            after, depth = evaluate_state(new_points, new_poses)
    except (ValueError, RuntimeError, FloatingPointError, cv2.error) as error:
        return reject(f"Bundle adjustment failed: {error}")
    metrics.update(initial_squared_error=float(before @ before),
                   final_squared_error=float(after @ after), nfev=int(result.nfev),
                   jacobian="analytic_projection", linear_solver="lsmr",
                   robust_loss="soft_l1", loss_scale_px=1.0, step_scale=step_scale,
                   max_reprojection_px=float(np.max(np.linalg.norm(after.reshape(-1, 2), axis=1))))
    if not np.isfinite(result.x).all() or not admissible(new_points, new_poses, after, depth):
        return reject("Candidate failed finite, depth, reprojection or original squared-error checks")
    reports = {}
    for camera in range(len(new_poses)):
        selected = cameras == camera
        if not selected.any():
            continue
        accepted, _, report = check_pose(K, new_poses[camera], new_points[point_ids[selected]],
                                           measured[selected], size, 30)
        reports[camera] = report
        if not accepted:
            metrics["cameras"] = reports
            return reject("Adjusted camera failed PnP consensus or spatial support checks")
    return new_points, new_poses, {**metrics, "cameras": reports, "accepted": True}
