"""Explicit unsegmented supervision, input isolation and unchanged object checks."""
import numpy as np
import pytest

from segment_gaussian.config import TrainConfig
from segment_gaussian.io import binary_mask, read_json, write_json
from segment_gaussian.pipeline import input_snapshot, load_pipeline_config, run_pipeline
from segment_gaussian.validation import check_supervision


def full_scene_fixture(toy_inputs, tmp_path):
    images, _, _, calibration = toy_inputs
    write_json(tmp_path / "train.json", TrainConfig(iterations=6, initial_max_gaussians=8,
                                                   max_gaussians=16).to_dict())
    path = tmp_path / "full_scene.json"
    write_json(path, {"schema_version": 1, "reconstruction_mode": "full_scene",
                     "images": str(images), "calibration": str(calibration), "output": "run",
                     "training": {"renderer": "torch_reference", "config": "train.json"}})
    return path


def test_full_scene_has_no_segmentation_dependency_and_covers_valid_pixels(toy_inputs, tmp_path):
    path = full_scene_fixture(toy_inputs, tmp_path)
    config = load_pipeline_config(path)
    snapshot = input_snapshot(config, path)
    assert len(snapshot) == 6  # three RGBs, calibration, train config, pipeline config
    assert not any(name.endswith(".pt") for name in snapshot)
    state = run_pipeline(path, through="prepare")
    root = tmp_path / "run/dataset/prepared"
    manifest = read_json(root / "manifest.json")
    assert manifest["reconstruction_mode"] == "full_scene"
    assert manifest["segmentation_backend"] == "none"
    assert manifest["boundary_px"] == 0
    assert manifest["K"][0][2] == manifest["K_opencv"][0][2] + .5
    for frame in manifest["frames"]:
        shape = (manifest["height"], manifest["width"])
        fg, bg, valid = [binary_mask(root / frame[key], shape) for key in ("foreground", "background", "valid")]
        check_supervision(fg, bg, valid, full_scene=True)
        assert np.array_equal(fg, valid) and not bg.any()
    assert run_pipeline(path, through="prepare", resume=True) == state


@pytest.mark.parametrize("extra", [{"mask_manifest": "not_used.json"},
                                    {"preparation": {"boundary_px": 8}},
                                    {"reconstruction_mode": "typo"}])
def test_full_scene_rejects_ambiguous_configuration(toy_inputs, tmp_path, extra):
    path = full_scene_fixture(toy_inputs, tmp_path)
    data = read_json(path)
    data.update(extra)
    write_json(path, data)
    with pytest.raises(ValueError):
        load_pipeline_config(path)


def test_full_scene_checks_reject_holes_and_object_mode_still_requires_background():
    valid = np.ones((4, 5), bool)
    fg, bg = valid.copy(), np.zeros_like(valid)
    check_supervision(fg, bg, valid, full_scene=True)
    fg[0, 0] = False
    with pytest.raises(ValueError, match="every valid pixel"):
        check_supervision(fg, bg, valid, full_scene=True)
    with pytest.raises(ValueError, match="known background"):
        check_supervision(valid, bg)
    bg[0, 0] = True
    check_supervision(fg, bg)
