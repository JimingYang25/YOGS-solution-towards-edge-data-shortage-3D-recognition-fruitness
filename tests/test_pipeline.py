"""Pipeline reuse, immutable-input resume and unknown-region behavior on small datasets."""
from pathlib import Path
import numpy as np
import pytest

from segment_gaussian.config import TrainConfig
from segment_gaussian.io import read_json, sha256, write_image, write_json
from segment_gaussian.pipeline import load_pipeline_config, run_pipeline
from segment_gaussian.pipeline_data import unknown_validity


def pipeline_fixture(toy_inputs, tmp_path):
    images, masks, _, calibration = toy_inputs
    checkpoint = tmp_path / "yolo_fixture.pt"
    checkpoint.write_bytes(b"synthetic manifest fixture, no inference")
    selections = tmp_path / "selections.json"
    write_json(selections, {"schema_version": 1, "backend": "yolo", "checkpoint": checkpoint.name,
               "checkpoint_sha256": sha256(checkpoint), "experimental_only": True,
               "approved_for_reconstruction": False,
               "frames": [{"source_name": p.name, "source_rgb_sha256": sha256(p),
                           "mask": str(masks / p.name), "mask_sha256": sha256(masks / p.name)}
                          for p in sorted(images.iterdir())]})
    train = tmp_path / "train.json"
    write_json(train, TrainConfig(iterations=7, initial_max_gaussians=8, max_gaussians=16).to_dict())
    config = tmp_path / "pipeline.json"
    write_json(config, {"schema_version": 1, "images": str(images), "mask_manifest": selections.name,
                       "calibration": str(calibration), "output": "run",
                       "preparation": {"boundary_px": 1},
                       "training": {"renderer": "torch_reference", "config": train.name}})
    return config


def test_three_frame_prepare_and_verified_resume(toy_inputs, tmp_path):
    config = pipeline_fixture(toy_inputs, tmp_path)
    state = run_pipeline(config, through="prepare")
    manifest = read_json(tmp_path / "run/dataset/prepared/manifest.json")
    assert len(manifest["frames"]) == 3
    assert manifest["K"][0][2] == manifest["K_opencv"][0][2] + .5
    assert manifest["segmentation_backend"] == "yolo"
    assert run_pipeline(config, through="prepare", resume=True) == state
    with pytest.raises(FileExistsError):
        run_pipeline(config, through="prepare")


def test_resume_rejects_calibration_change(toy_inputs, tmp_path):
    config = pipeline_fixture(toy_inputs, tmp_path)
    run_pipeline(config, through="prepare")
    calibration = toy_inputs[-1]
    data = read_json(calibration)
    data["camera_matrix"][0][0] += 10
    write_json(calibration, data)
    with pytest.raises(ValueError, match="inputs/configuration changed"):
        run_pipeline(config, through="prepare", resume=True)


def test_resume_rejects_prepared_artifact_tampering(toy_inputs, tmp_path):
    config = pipeline_fixture(toy_inputs, tmp_path)
    run_pipeline(config, through="prepare")
    target = tmp_path / "run/dataset/prepared/foreground/frame_0000.png"
    write_image(target, np.zeros((32, 40), np.uint8))
    with pytest.raises(ValueError, match="artifacts changed"):
        run_pipeline(config, through="prepare", resume=True)


def test_mask_manifest_rejects_missing_frame_and_changed_model(toy_inputs, tmp_path):
    config = pipeline_fixture(toy_inputs, tmp_path)
    selections = tmp_path / "selections.json"
    data = read_json(selections)
    data["frames"].pop()
    write_json(selections, data)
    with pytest.raises(ValueError, match="every source image"):
        load_pipeline_config(config)
    (tmp_path / "yolo_fixture.pt").write_bytes(b"changed model")
    with pytest.raises(ValueError, match="checkpoint hash"):
        load_pipeline_config(config)


def test_unknown_policy_never_turns_uncertain_lid_into_background():
    mask = np.zeros((40, 40), bool)
    mask[15:30, 15:25] = True
    validity = unknown_validity(mask, {"mode": "bbox", "padding_px": 8})
    assert validity[20, 20] and not validity[10, 20] and validity[0, 0]
    with pytest.raises(ValueError, match="nonnegative integer"):
        unknown_validity(mask, {"mode": "silhouette", "padding_px": -1})
