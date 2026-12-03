from dataclasses import replace
import json

import numpy as np
import pytest

from segment_gaussian.keyframes import GateConfig, KeyframeGate, PoseEvidence, YoloEvidence, image_quality

MODEL_SHA = "a" * 64


@pytest.fixture
def image():
    return np.random.default_rng(42).integers(32, 224, (96, 128, 3), dtype=np.uint8)


def pose(x=0.0, **changes):
    T = np.eye(4)
    T[0, 3] = -x
    return replace(PoseEvidence(T, 100, 60, 1.0, 3.0, 3.0, 0.3,
                                static_scene_verified=True), **changes)


def target(frame_id=0, **changes):
    return replace(YoloEvidence(frame_id, "red_can", MODEL_SHA, "b" * 64,
                                identity_verified=True, geometry_verified=True,
                                ambiguous=False, reliable_pixels=1000, clipped=False,
                                sharpness=200.0, clipped_fraction=0.0), **changes)


def gate(**kwargs):
    return KeyframeGate("red_can", MODEL_SHA, object_center_world=[0, 0, 3], **kwargs)


def test_initial_admission_and_serializable_decision(image):
    decision = gate().consider(0, 0.0, image, pose=pose(), target=target())
    assert decision.tracking_keyframe and decision.object_keyframe
    assert decision.tracking_reason == "initial_trusted_pose"
    assert json.loads(json.dumps(decision.to_dict(), allow_nan=False))["object_reason"] == "accepted"


@pytest.mark.parametrize("changes, reason", [
    ({"inliers": 29}, "insufficient_pose_inliers"),
    ({"correspondences": 300}, "low_pose_inlier_ratio"),
    ({"reprojection_p95_px": 3.01}, "pose_reprojection_error"),
    ({"static_scene_verified": False}, "static_scene_unverified"),
    ({"bootstrap": True, "inliers": 49}, "insufficient_pose_inliers"),
    ({"bootstrap": True}, "bootstrap_unverified"),
    ({"bootstrap": True, "third_view_verified": True, "parallax_deg": 1.9}, "bootstrap_unverified"),
])
def test_pose_gates_cannot_be_overridden_by_novelty(image, changes, reason):
    decision = gate().consider(0, 0, image, pose=pose(**changes), target=target(), relocalized=True)
    assert not decision.tracking_keyframe and not decision.object_keyframe
    assert decision.tracking_reason == reason


def test_verified_bootstrap_and_exact_pose_thresholds(image):
    p = pose(bootstrap=True, third_view_verified=True, inliers=50, parallax_deg=2.0)
    assert gate().consider(0, 0, image, pose=p).tracking_keyframe
    p = pose(inliers=30, correspondences=100, reprojection_p95_px=3.0)
    assert gate().consider(0, 0, image, pose=p).tracking_keyframe


def test_missing_pose_and_pending_correction(image):
    assert gate().consider(0, 0, image).tracking_reason == "pose_unavailable"
    assert gate().consider(0, 0, image, pose=pose(), correction_pending=True).tracking_reason == "map_correction_pending"


def test_quality_blocks_before_pose_and_mask(image):
    flat = np.full_like(image, 127)
    assert gate().consider(0, 0, flat).tracking_reason == "blur"
    clipped = image.copy()
    clipped[:80] = 255
    assert gate().consider(0, 0, clipped, pose=pose()).tracking_reason == "exposure_clipping"
    mask = np.zeros(image.shape[:2], dtype=bool)
    mask[20:76, 20:100] = True
    blurred_target = image.copy()
    blurred_target[mask] = 127
    assert image_quality(blurred_target)["sharpness"] > 80
    assert image_quality(blurred_target, mask)["sharpness"] == 0
    evidence = target(**image_quality(blurred_target, mask))
    d = gate().consider(0, 0, blurred_target, pose=pose(), target=evidence)
    assert d.tracking_keyframe and d.object_reason == "target_image_quality"


def test_rejections_do_not_advance_last_admitted_pose_or_rate(image):
    g = gate()
    assert g.consider(0, 0, image, pose=pose()).tracking_keyframe
    assert g.consider(1, 0.2, image, pose=pose(0.4)).tracking_reason == "rate_limit"
    assert g.consider(2, 0.5, image, pose=pose(0.4), pending_keyframes=2).tracking_reason == "queue_full"
    assert g.consider(3, 0.6, image, pose=pose(0.4)).tracking_keyframe
    assert g.consider(4, 1.1, image, pose=pose(0.4)).tracking_reason == "redundant_view"


def test_roll_is_not_new_coverage_but_verified_relocalization_can_retain_pose(image):
    g = gate()
    assert g.consider(0, 0, image, pose=pose(), target=target()).object_keyframe
    T = np.eye(4)
    T[:2, :2] = [[0, -1], [1, 0]]
    rolled = pose(world_to_camera=T, new_landmark_fraction=1.0, parallax_deg=90)
    assert g.consider(1, 0.5, image, pose=rolled).tracking_reason == "redundant_view"
    d = g.consider(2, 1.0, image, pose=rolled, target=target(2), relocalized=True)
    assert d.tracking_keyframe and d.object_reason == "redundant_object_view"


def test_object_novelty_uses_last_object_not_last_tracking_keyframe(image):
    g = gate()
    assert g.consider(0, 0, image, pose=pose(), target=target()).object_keyframe
    d = g.consider(1, 0.5, image, pose=pose(0.2), target=target(1))
    assert d.tracking_keyframe and d.object_reason == "redundant_object_view"
    assert g.consider(2, 1.0, image, pose=pose(0.4), target=target(2)).object_keyframe


def test_new_landmarks_need_translation_and_scene_units_cancel(image):
    g = gate()
    g.consider(0, 0, image, pose=pose())
    d = g.consider(1, 0.5, image, pose=pose(0.4, parallax_deg=0.5))
    assert d.tracking_reason == "new_landmarks"
    scaled = gate()
    scaled.consider(0, 0, image, pose=pose(median_depth=30))
    assert scaled.consider(1, 0.5, image, pose=pose(4, median_depth=30)).tracking_reason == "parallax"


@pytest.mark.parametrize("changes, reason", [
    ({"frame_id": 1}, "stale_yolo_mask"),
    ({"reference_id": "old_jar"}, "wrong_target_reference"),
    ({"backend": "other"}, "segmentation_backend_rejected"),
    ({"mask_sha256": ""}, "yolo_provenance_missing"),
    ({"model_sha256": "c" * 64}, "yolo_model_changed"),
    ({"ambiguous": True}, "target_identity_unverified"),
    ({"identity_verified": False}, "target_identity_unverified"),
    ({"geometry_verified": False}, "target_geometry_unverified"),
    ({"clipped": True}, "target_support_insufficient"),
    ({"reliable_pixels": float("nan")}, "target_support_insufficient"),
    ({"sharpness": float("nan")}, "target_image_quality"),
    ({"clipped_fraction": 0.7}, "target_image_quality"),
])
def test_object_abstention_preserves_tracking_admission(image, changes, reason):
    d = gate().consider(0, 0, image, pose=pose(), target=target(**changes))
    assert d.tracking_keyframe and not d.object_keyframe
    assert d.object_reason == reason


def test_missing_target_or_object_center_abstains(image):
    assert gate().consider(0, 0, image, pose=pose()).object_reason == "yolo_evidence_missing"
    g = KeyframeGate("red_can", MODEL_SHA)
    assert g.consider(0, 0, image, pose=pose(), target=target()).object_reason == "object_center_unavailable"


def test_input_validation_and_pose_snapshot(image):
    g = gate()
    first = pose()
    g.consider(0, 0, image, pose=first)
    first.world_to_camera[0, 3] = -0.4
    assert g.consider(1, 0.5, image, pose=pose(0.4)).tracking_keyframe
    with pytest.raises(ValueError, match="increase"):
        g.consider(1, 1.0, image)
    with pytest.raises(ValueError, match="rigid"):
        gate().consider(0, 0, image, pose=pose(world_to_camera=np.zeros((4, 4))))
    with pytest.raises(ValueError, match="finite"):
        gate().consider(0, 0, image, pose=pose(reprojection_p95_px=float("nan")))
    with pytest.raises(ValueError, match="timestamp"):
        gate().consider(0, float("nan"), image)
    with pytest.raises(ValueError, match="interior"):
        image_quality(image, np.zeros(image.shape[:2], dtype=bool))


@pytest.mark.parametrize("changes", [{"min_sharpness": float("nan")},
                                     {"min_interval_s": 0.2}, {"queue_capacity": 1.5},
                                     {"min_inlier_ratio": 1.1}])
def test_invalid_configuration(changes):
    with pytest.raises(ValueError):
        GateConfig(**changes)
