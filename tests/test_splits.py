"""Synthetic split tests; no real reconstruction or GPU work."""
import numpy as np
import pytest

from segment_gaussian.config import TrainConfig
from segment_gaussian.io import read_image, read_json, sha256, write_image, write_json
from segment_gaussian.pipeline import load_pipeline_config
from segment_gaussian.pipeline_data import image_paths
from segment_gaussian.splits import create_split


@pytest.fixture
def split_config(toy_inputs, tmp_path):
    images, masks, _, calibration = toy_inputs
    extra = read_image(images / "frame_0002.png").copy()
    extra[0, 0, 0] ^= np.uint8(1)
    write_image(images / "frame_0003.png", extra)
    write_image(
        masks / "frame_0003.png",
        read_image(masks / "frame_0002.png", grayscale=True),
    )

    checkpoint = tmp_path / "fixture.pt"
    checkpoint.write_bytes(b"synthetic YOLO provenance fixture; no inference")
    manifest = tmp_path / "masks.json"
    write_json(manifest, {
        "schema_version": 1,
        "backend": "yolo",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint),
        "experimental_only": True,
        "approved_for_reconstruction": False,
        "frames": [
            {
                "source_name": path.name,
                "source_rgb_sha256": sha256(path),
                "mask": str(masks / path.name),
                "mask_sha256": sha256(masks / path.name),
            }
            for path in image_paths(images)
        ],
    })
    train = tmp_path / "training.json"
    write_json(train, TrainConfig(
        iterations=6, initial_max_gaussians=4, max_gaussians=8
    ).to_dict())
    config = tmp_path / "pipeline.json"
    write_json(config, {
        "schema_version": 1,
        "images": str(images),
        "mask_manifest": str(manifest),
        "calibration": str(calibration),
        "output": str(tmp_path / "original_run"),
        "preparation": {
            "boundary_px": 1,
            "policy_overrides": {
                "frame_0001.png": {"mode": "bbox", "padding_px": 2}
            },
        },
        "training": {"renderer": "torch_reference", "config": str(train)},
    })
    return config


def test_split_excludes_evaluation_and_preserves_hashes(split_config, tmp_path):
    output = tmp_path / "split"
    report = create_split(split_config, output, ["frame_0001.png"])
    train = load_pipeline_config(output / "train.json")
    assert len(image_paths(train["images"])) == 3
    assert "frame_0001.png" not in {
        path.name for path in image_paths(train["images"])
    }
    assert train["preparation"]["policy_overrides"] == {}
    assert report["partitions"]["evaluation"]["names"] == ["frame_0001.png"]
    for relative, digest in report["generated_sha256"].items():
        assert sha256(output / relative) == digest
    assert not (tmp_path / "train_run").exists()
    with pytest.raises(FileExistsError):
        create_split(split_config, output, ["frame_0001.png"])


@pytest.mark.parametrize("evaluation", [
    ["frame_0000.png", "frame_0000.png"],
    ["missing.png"],
    ["frame_0000.png", "frame_0001.png"],
])
def test_split_rejects_invalid_partition(split_config, tmp_path, evaluation):
    with pytest.raises(ValueError):
        create_split(split_config, tmp_path / "invalid", evaluation)
    assert not (tmp_path / "invalid").exists()


def test_split_rejects_changed_source(split_config, tmp_path):
    config = read_json(split_config)
    manifest = read_json(config["mask_manifest"])
    mask = manifest["frames"][0]["mask"]
    write_image(mask, np.zeros((32, 40), dtype=np.uint8))
    with pytest.raises(ValueError, match="hash changed"):
        create_split(split_config, tmp_path / "changed", ["frame_0001.png"])
    assert not (tmp_path / "changed").exists()