"""Synthetic fixtures only: tests never alter the user's real data or masks."""
import numpy as np
import pytest

from segment_gaussian.dataset import prepare
from segment_gaussian.io import write_image, write_json


@pytest.fixture
def toy_inputs(tmp_path):
    images, masks, validity = (tmp_path / name for name in ("images", "masks", "validity"))
    for folder in (images, masks, validity):
        folder.mkdir()
    height, width = 32, 40
    yy, xx = np.indices((height, width))
    for i in range(3):
        image = np.stack((xx * 5, yy * 7, np.full_like(xx, 90 + i)), -1).astype(np.uint8)
        mask = np.zeros((height, width), np.uint8)
        mask[8:24, 10:30] = 255
        valid = np.full_like(mask, 255)
        valid[14:17, 18:21] = 0
        name = f"frame_{i:04d}.png"
        write_image(images / name, image)
        write_image(masks / name, mask)
        write_image(validity / name, valid)
    calibration = tmp_path / "calibration.json"
    write_json(calibration, {"model": "OpenCV pinhole", "image_size_px": [width, height],
               "camera_matrix": [[40, 0, 19.3], [0, 41, 15.7], [0, 0, 1]],
               "distortion_coefficients": [0, 0, 0, 0, 0]})
    return images, masks, validity, calibration


@pytest.fixture
def prepared_dataset(toy_inputs, tmp_path):
    images, masks, validity, calibration = toy_inputs
    return prepare(images, masks, calibration, tmp_path / "prepared", boundary=1, validity=validity)
