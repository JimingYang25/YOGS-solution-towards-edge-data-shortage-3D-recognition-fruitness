import numpy as np
import pytest

from segment_gaussian.dataset import prepare, supervision_regions
from segment_gaussian.geometry import normalize_scene, project, sample_labels, silhouette_consistent
from segment_gaussian.io import binary_mask, local_path, read_image, read_json, write_image, write_json


def test_preparation_keeps_full_rgb_and_unknown_pixels(prepared_dataset, toy_inputs):
    manifest = read_json(prepared_dataset)
    root = prepared_dataset.parent
    frame = manifest["frames"][0]
    source = read_image(toy_inputs[0] / frame["source_name"])
    actual = read_image(root / frame["image"])
    np.testing.assert_array_equal(source, actual)
    fg = binary_mask(root / frame["foreground"], (32, 40))
    bg = binary_mask(root / frame["background"], (32, 40))
    assert fg[10, 12] and bg[5, 5]
    assert not fg[15, 19] and not bg[15, 19]  # Explicitly unknown/occluded.
    assert not fg[8, 15] and not bg[8, 15]  # Uncertain segmentation edge.
    assert not (fg & bg).any()
    np.testing.assert_allclose(np.array(manifest["K"])[:2, 2], [19.8, 16.2])
    np.testing.assert_allclose(np.array(manifest["K_opencv"])[:2, 2], [19.3, 15.7])
    assert frame["source_validity_sha256"]


def test_missing_masks_fail_without_output(toy_inputs, tmp_path):
    images, _, _, calibration = toy_inputs
    empty = tmp_path / "empty_masks"
    empty.mkdir()
    output = tmp_path / "must_not_exist"
    with pytest.raises(FileNotFoundError):
        prepare(images, empty, calibration, output)
    assert not output.exists()


def test_fisheye_model_is_not_silently_accepted(toy_inputs, tmp_path):
    images, masks, _, calibration = toy_inputs
    config = read_json(calibration)
    config["model"] = "OpenCV fisheye"
    config["distortion_coefficients"] = [0, 0, 0, 0]
    write_json(calibration, config)
    with pytest.raises(ValueError, match="pinhole"):
        prepare(images, masks, calibration, tmp_path / "wrong_model")


def test_nonbinary_mask_rejected(toy_inputs, tmp_path):
    images, masks, _, calibration = toy_inputs
    write_image(masks / "frame_0000.png", np.full((32, 40), 128, np.uint8))
    with pytest.raises(ValueError, match="0/255"):
        prepare(images, masks, calibration, tmp_path / "bad_masks")


def test_distorted_remaps_keep_masks_binary(toy_inputs, tmp_path):
    images, masks, validity, calibration = toy_inputs
    config = read_json(calibration)
    config["distortion_coefficients"] = [-0.25, 0.1, 0, 0, 0]
    write_json(calibration, config)
    manifest_path = prepare(images, masks, calibration, tmp_path / "warped", validity=validity)
    manifest = read_json(manifest_path)
    for frame in manifest["frames"]:
        for key in ("mask", "valid", "foreground", "background"):
            binary_mask(manifest_path.parent / frame[key], (32, 40))


def test_output_directories_are_never_overwritten(prepared_dataset, toy_inputs):
    images, masks, _, calibration = toy_inputs
    with pytest.raises(FileExistsError):
        prepare(images, masks, calibration, prepared_dataset.parent)


def test_labels_use_corner_origin_pixel_centers():
    fg = np.array([[True, False, True]])
    bg = ~fg
    pixels = np.array([[0.5, 0.5], [1.5, 0.5], [2.5, 0.5],
                       [-0.1, 0.5], [3, 0.5], [np.nan, 0], [np.inf, 0]])
    assert sample_labels(pixels, fg, bg).tolist() == [1, -1, 1, 0, 0, 0, 0]


def test_normalization_preserves_all_image_projections():
    rng = np.random.default_rng(10)
    xyz = rng.normal(size=(50, 3)) + [10, -3, 12]
    T = np.eye(4)
    T[:3, 3] = [-9, 3, 1]
    K = np.array([[40, 0, 20], [0, 41, 16], [0, 0, 1]])
    cameras = [{"name": "a", "world_to_camera": T.tolist(), "K": K.tolist()}]
    normalized, result, transform = normalize_scene(xyz, cameras)
    before, _ = project(xyz, T, K)
    after, _ = project(normalized, np.array(result[0]["world_to_camera"]), K)
    np.testing.assert_allclose(before, after, atol=1e-5)
    restored = normalized * transform["scale_in_colmap_world"] + transform["center_in_colmap_world"]
    np.testing.assert_allclose(restored, xyz, atol=1e-6)


def test_silhouette_check_ignores_unknown_not_known_background():
    xyz = np.array([[0, 0, 2], [1, 0, 2]])
    K = np.array([[4, 0, 2.5], [0, 4, 2.5], [0, 0, 1]])
    cameras = [{"name": str(i), "world_to_camera": np.eye(4).tolist(), "K": K.tolist()} for i in range(3)]
    regions = {}
    for camera in cameras:
        fg = np.zeros((5, 5), bool)
        fg[2, 2] = True
        fg[2, 4] = True
        regions[camera["name"]] = (fg, ~fg)
    regions["2"][0][2, 4] = False
    regions["2"][1][2, 4] = False  # Unknown third view is not a rejection.
    assert silhouette_consistent(xyz, cameras, regions).tolist() == [True, True]
    regions["2"][1][2, 4] = True
    assert silhouette_consistent(xyz, cameras, regions).tolist() == [True, False]


def test_dataset_paths_cannot_escape_root(tmp_path):
    with pytest.raises(ValueError, match="escapes"):
        local_path(tmp_path, "../outside.png")


def test_regions_zero_boundary_preserves_exact_mask():
    mask = np.array([[True, False], [False, True]])
    fg, bg = supervision_regions(mask, np.ones_like(mask), 0)
    np.testing.assert_array_equal(fg, mask)
    np.testing.assert_array_equal(bg, ~mask)
