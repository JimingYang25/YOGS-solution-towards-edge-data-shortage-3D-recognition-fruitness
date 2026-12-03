"""Keyframe admission; callers supply verified geometry, never 2D-flow counts."""
from dataclasses import asdict, dataclass, fields
from math import isfinite

import cv2
import numpy as np


@dataclass(frozen=True)
class GateConfig:
    min_sharpness: float = 80.0
    max_clipped_fraction: float = 0.6
    min_interval_s: float = 0.5
    min_inliers: int = 30
    min_inlier_ratio: float = 0.3
    max_reprojection_p95_px: float = 3.0
    min_parallax_deg: float = 2.0
    min_baseline_depth_ratio: float = 0.03
    min_new_landmark_fraction: float = 0.25
    min_object_view_deg: float = 5.0
    queue_capacity: int = 2

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, bool) or not isfinite(value) or value <= 0:
                raise ValueError(f"{field.name} must be finite and positive")
        for name in ("max_clipped_fraction", "min_inlier_ratio", "min_new_landmark_fraction"):
            if getattr(self, name) > 1:
                raise ValueError(f"{name} must not exceed 1")
        for name in ("min_inliers", "queue_capacity"):
            if not isinstance(getattr(self, name), int):
                raise ValueError(f"{name} must be an integer")
        if self.min_interval_s < 0.5:
            raise ValueError("Keyframe admission must not exceed two per second")


@dataclass(frozen=True)
class PoseEvidence:
    world_to_camera: np.ndarray
    correspondences: int
    inliers: int
    reprojection_p95_px: float
    median_depth: float
    parallax_deg: float
    new_landmark_fraction: float
    static_scene_verified: bool = False
    bootstrap: bool = False
    third_view_verified: bool = False


@dataclass(frozen=True)
class YoloEvidence:
    frame_id: int
    reference_id: str
    model_sha256: str
    mask_sha256: str
    identity_verified: bool = False
    geometry_verified: bool = False
    ambiguous: bool = True
    reliable_pixels: int = 0
    clipped: bool = True
    sharpness: float = 0.0
    clipped_fraction: float = 1.0
    backend: str = "yolo"


@dataclass(frozen=True)
class Decision:
    frame_id: int
    timestamp_s: float
    tracking_keyframe: bool
    object_keyframe: bool
    tracking_reason: str
    object_reason: str
    measurements: dict

    def to_dict(self):
        return {"protocol": "keyframe_hard_gates_v1", **asdict(self)}


def image_quality(image, mask=None):
    """Native uint8 BGR; optional reliable mask excludes boundary-induced sharpness."""
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
            or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 11):
        raise ValueError("Expected a native-resolution uint8 BGR image of at least 11x11")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    support = np.ones(gray.shape, dtype=bool)
    if mask is not None:
        if mask.shape != gray.shape or mask.dtype != bool:
            raise ValueError("Reliable object mask must be boolean HxW")
        support = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8),
                            borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
        if np.count_nonzero(support) < 121:
            raise ValueError("Insufficient interior support for object image quality")
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    return {"sharpness": float(laplacian[support].var()),
            "clipped_fraction": float(np.mean(((gray <= 5) | (gray >= 250))[support]))}


def _camera_center(pose):
    T = np.asarray(pose.world_to_camera, dtype=float)
    if (T.shape != (4, 4) or not np.isfinite(T).all()
            or not np.allclose(T[3], [0, 0, 0, 1], atol=1e-6, rtol=0)
            or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-5, rtol=0)
            or not np.isclose(np.linalg.det(T[:3, :3]), 1, atol=1e-5, rtol=0)):
        raise ValueError("world_to_camera must be a finite rigid transform")
    for name in ("correspondences", "inliers"):
        value = getattr(pose, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    for name in ("static_scene_verified", "bootstrap", "third_view_verified"):
        if not isinstance(getattr(pose, name), bool):
            raise ValueError(f"{name} must be an explicit boolean")
    if pose.inliers > pose.correspondences:
        raise ValueError("Inliers cannot exceed correspondences")
    for name in ("reprojection_p95_px", "median_depth", "parallax_deg", "new_landmark_fraction"):
        value = getattr(pose, name)
        if not isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if pose.median_depth <= 0 or pose.parallax_deg > 180 or pose.new_landmark_fraction > 1:
        raise ValueError("Invalid depth, parallax or new-landmark fraction")
    return -T[:3, :3].T @ T[:3, 3]


def _sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


class KeyframeGate:
    """One ordered session, fixed target/map coordinates, one bounded input queue.

    Call once per frame, after the coordinator can reserve a queue slot. True means
    admitted; the caller must enqueue that exact RGB/pose/mask atomically. This class
    neither estimates poses nor verifies the upstream identity/geometry assertions.
    """

    def __init__(self, reference_id, model_sha256, *, config=None, object_center_world=None):
        if not _sha256(model_sha256):
            raise ValueError("Provide the frozen YOLO checkpoint SHA256")
        if not isinstance(reference_id, str) or not reference_id.strip():
            raise ValueError("Provide a frozen target reference ID")
        self.reference_id = reference_id
        self.config = config or GateConfig()
        self.object_center = None
        if object_center_world is not None:
            center = np.asarray(object_center_world, dtype=float)
            if center.shape != (3,) or not np.isfinite(center).all():
                raise ValueError("Object center must be finite XYZ in the pose map")
            self.object_center = center.copy()
        self._last_seen = None
        self._tracking = None
        self._object = None
        self._model_sha = model_sha256

    def consider(self, frame_id, timestamp_s, image, *, pose=None, target=None,
                 pending_keyframes=0, relocalized=False, correction_pending=False):
        if isinstance(frame_id, bool) or not isinstance(frame_id, int) or frame_id < 0:
            raise ValueError("frame_id must be a nonnegative integer")
        if not isfinite(timestamp_s) or timestamp_s < 0:
            raise ValueError("timestamp_s must be finite and nonnegative")
        if self._last_seen is not None and (frame_id <= self._last_seen[0]
                                           or timestamp_s <= self._last_seen[1]):
            raise ValueError("Frame IDs and host timestamps must strictly increase")
        if (isinstance(pending_keyframes, bool) or not isinstance(pending_keyframes, int)
                or pending_keyframes < 0):
            raise ValueError("pending_keyframes must be a nonnegative integer")
        if not isinstance(relocalized, bool) or not isinstance(correction_pending, bool):
            raise ValueError("Recovery and correction flags must be explicit booleans")
        metrics = image_quality(image)
        center = _camera_center(pose) if pose is not None else None
        self._last_seen = (frame_id, timestamp_s)
        cfg = self.config

        def reject(reason):
            return Decision(frame_id, timestamp_s, False, False, reason, reason, metrics)

        if metrics["sharpness"] < cfg.min_sharpness:
            return reject("blur")
        if metrics["clipped_fraction"] > cfg.max_clipped_fraction:
            return reject("exposure_clipping")
        if correction_pending:
            return reject("map_correction_pending")
        if pose is None:
            return reject("pose_unavailable")
        if not pose.static_scene_verified:
            return reject("static_scene_unverified")
        ratio = pose.inliers / max(pose.correspondences, 1)
        metrics.update(inliers=pose.inliers, inlier_ratio=ratio,
                       reprojection_p95_px=pose.reprojection_p95_px)
        if pose.inliers < (max(50, cfg.min_inliers) if pose.bootstrap else cfg.min_inliers):
            return reject("insufficient_pose_inliers")
        if ratio < cfg.min_inlier_ratio:
            return reject("low_pose_inlier_ratio")
        if pose.reprojection_p95_px > cfg.max_reprojection_p95_px:
            return reject("pose_reprojection_error")
        if pose.bootstrap and (not pose.third_view_verified or pose.parallax_deg < cfg.min_parallax_deg):
            return reject("bootstrap_unverified")
        if self._tracking is None:
            tracking_reason = "initial_trusted_pose"
        else:
            when, previous = self._tracking
            if timestamp_s - when < cfg.min_interval_s:
                return reject("rate_limit")
            baseline = float(np.linalg.norm(center - previous) / pose.median_depth)
            metrics["baseline_depth_ratio"] = baseline
            if relocalized:
                tracking_reason = "verified_relocalization"
            elif baseline >= cfg.min_baseline_depth_ratio and pose.parallax_deg >= cfg.min_parallax_deg:
                tracking_reason = "parallax"
            elif baseline >= cfg.min_baseline_depth_ratio and pose.new_landmark_fraction >= cfg.min_new_landmark_fraction:
                tracking_reason = "new_landmarks"
            else:
                return reject("redundant_view")
        if pending_keyframes >= cfg.queue_capacity:
            return reject("queue_full")

        object_reason = self._object_reason(frame_id, center, target, metrics)
        self._tracking = (timestamp_s, center.copy())
        accepted = object_reason == "accepted"
        if accepted:
            self._object = center.copy()
        return Decision(frame_id, timestamp_s, True, accepted, tracking_reason, object_reason, metrics)

    def _object_reason(self, frame_id, center, target, metrics):
        if target is None:
            return "yolo_evidence_missing"
        if target.backend != "yolo":
            return "segmentation_backend_rejected"
        if type(target.frame_id) is not int or target.frame_id != frame_id:
            return "stale_yolo_mask"
        if target.reference_id != self.reference_id:
            return "wrong_target_reference"
        if not _sha256(target.model_sha256) or not _sha256(target.mask_sha256):
            return "yolo_provenance_missing"
        if target.model_sha256 != self._model_sha:
            return "yolo_model_changed"
        if target.ambiguous is not False or target.identity_verified is not True:
            return "target_identity_unverified"
        if target.geometry_verified is not True:
            return "target_geometry_unverified"
        if (target.clipped is not False or type(target.reliable_pixels) is not int
                or target.reliable_pixels < 121):
            return "target_support_insufficient"
        metrics.update(
            target_sharpness=float(target.sharpness) if isfinite(target.sharpness) else None,
            target_clipped_fraction=float(target.clipped_fraction) if isfinite(target.clipped_fraction) else None)
        if (not isfinite(target.sharpness) or target.sharpness < self.config.min_sharpness
                or not isfinite(target.clipped_fraction)
                or not 0 <= target.clipped_fraction <= self.config.max_clipped_fraction):
            return "target_image_quality"
        if self.object_center is None:
            return "object_center_unavailable"
        ray = center - self.object_center
        if np.linalg.norm(ray) < 1e-9:
            return "object_view_undefined"
        if self._object is not None:
            previous = self._object - self.object_center
            cosine = np.dot(previous, ray) / (np.linalg.norm(previous) * np.linalg.norm(ray))
            angle = float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
            metrics["object_view_change_deg"] = angle
            if angle < self.config.min_object_view_deg:
                return "redundant_object_view"
        return "accepted"
