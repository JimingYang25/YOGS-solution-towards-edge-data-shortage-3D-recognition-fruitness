from copy import deepcopy

import pytest
import torch

from segment_gaussian.evaluation import image_metrics, partition_status


def example_partition():
    split = {
        "partitions": {
            "train": {"names": ["a.png", "b.png", "c.png"]},
            "evaluation": {"names": ["d.png", "e.png"]},
        }
    }
    training = {
        "cameras": [
            {"name": name} for name in split["partitions"]["train"]["names"]
        ],
        "normalization": {"center": [0, 0, 0], "scale": 1},
        "source_calibration_sha256": "same-calibration",
    }
    evaluation = {
        **deepcopy(training),
        "cameras": [{"name": "d.png"}],
    }
    localization = {
        "results": [
            {"name": "d.png", "status": "localized"},
            {"name": "e.png", "status": "failed"},
        ]
    }
    return split, training, evaluation, localization


def test_partial_coverage_keeps_failed_frame():
    assert partition_status(*example_partition()) == (["d.png"], ["e.png"])


def test_partition_rejects_training_evaluation_overlap():
    values = example_partition()
    values[0]["partitions"]["evaluation"]["names"].append("a.png")
    with pytest.raises(ValueError, match="overlap"):
        partition_status(*values)


def test_partition_rejects_changed_normalization():
    values = example_partition()
    values[2]["normalization"]["scale"] = 2
    with pytest.raises(ValueError, match="normalization"):
        partition_status(*values)


def test_partition_rejects_camera_with_failed_localization():
    values = example_partition()
    values[2]["cameras"].append({"name": "e.png"})
    with pytest.raises(ValueError, match="accepted localization"):
        partition_status(*values)


def test_metrics_use_foreground_and_report_background_opacity():
    target = torch.ones(2, 2, 3)
    rgb = torch.full_like(target, 0.5)
    alpha = torch.full((2, 2, 1), 0.25)
    foreground = torch.tensor([[True, False], [False, False]])
    background = ~foreground

    result = image_metrics(rgb, alpha, target, foreground, background)
    assert result["foreground_pixels"] == 1
    assert result["fg_l1"] == pytest.approx(0.5)
    assert result["fg_psnr_db"] == pytest.approx(6.0206, abs=1e-4)
    assert result["bg_alpha_mean"] == pytest.approx(0.25)

    with pytest.raises(ValueError, match="Nonfinite"):
        image_metrics(rgb * float("nan"), alpha, target, foreground, background)