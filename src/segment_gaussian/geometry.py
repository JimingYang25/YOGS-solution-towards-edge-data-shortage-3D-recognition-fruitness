"""Explicit camera conventions and conservative sparse-object seed filtering."""
from __future__ import annotations

import numpy as np


def project(xyz: np.ndarray, world_to_camera: np.ndarray, K: np.ndarray):
    camera_xyz = xyz @ world_to_camera[:3, :3].T + world_to_camera[:3, 3]
    depth = camera_xyz[:, 2]
    pixels_h = camera_xyz @ K.T
    pixels = pixels_h[:, :2] / np.where(depth[:, None] > 1e-8, depth[:, None], 1.0)
    return pixels, depth


def sample_labels(pixels: np.ndarray, foreground: np.ndarray, background: np.ndarray):
    """Labels at COLMAP/gsplat coordinates: center of array [0,0] is (0.5,0.5).

    Return 1 foreground, -1 known background, 0 unknown/out of frame.
    """
    height, width = foreground.shape
    finite = np.isfinite(pixels).all(axis=1)
    safe = np.where(finite[:, None], pixels, -1e8)
    xy = np.floor(safe).astype(np.int64)
    inside = finite & (xy[:, 0] >= 0) & (xy[:, 0] < width) & (xy[:, 1] >= 0) & (xy[:, 1] < height)
    labels = np.zeros(len(pixels), dtype=np.int8)
    x, y = xy[inside, 0], xy[inside, 1]
    labels[inside] = foreground[y, x].astype(np.int8) - background[y, x].astype(np.int8)
    return labels


def silhouette_consistent(xyz, cameras, regions, max_outside_fraction=0.05):
    """Reject seeds projecting into known background in other registered views.

    This is a silhouette-consistency check, NOT a visibility/depth test. Explicit
    validity masks must mark occluders unknown. Transparent-object background
    points can still pass all silhouettes; masks do not prove surface membership.
    """
    positive = np.zeros(len(xyz), dtype=np.int32)
    negative = np.zeros(len(xyz), dtype=np.int32)
    for camera in cameras:
        pixels, depth = project(xyz, np.asarray(camera["world_to_camera"]),
                                np.asarray(camera["K"]))
        fg, bg = regions[camera["name"]]
        labels = sample_labels(pixels, fg, bg)
        labels[depth <= 1e-6] = 0
        positive += labels == 1
        negative += labels == -1
    fraction = negative / np.maximum(positive + negative, 1)
    return (positive >= 2) & (fraction <= max_outside_fraction)


def normalize_scene(xyz: np.ndarray, cameras: list[dict]):
    """X_original = scale * X_normalized + center; adjust T_cw consistently."""
    center = np.median(xyz, axis=0)
    scale = float(np.percentile(np.linalg.norm(xyz - center, axis=1), 95))
    if not np.isfinite(scale) or scale < 1e-8:
        raise ValueError("Degenerate object seed geometry")
    normalized_cameras = []
    for camera in cameras:
        T = np.asarray(camera["world_to_camera"], dtype=np.float64).copy()
        T[:3, 3] = (T[:3, :3] @ center + T[:3, 3]) / scale
        normalized_cameras.append({**camera, "world_to_camera": T.tolist()})
    return ((xyz - center) / scale).astype(np.float32), normalized_cameras, {
        "center_in_colmap_world": center.tolist(), "scale_in_colmap_world": scale,
        "inverse": "X_colmap = scale_in_colmap_world * X_normalized + center_in_colmap_world"}
