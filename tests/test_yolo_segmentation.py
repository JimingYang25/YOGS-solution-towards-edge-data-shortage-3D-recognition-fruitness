"""Test automatic mask handling without downloading weights or requiring CUDA."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from segment_gaussian.io import binary_mask, read_image, write_image


from segment_gaussian.tools import segment


def result(masks=None, scores=None, classes=None):
    if masks is None:
        return SimpleNamespace(boxes=None, masks=None)
    count = len(masks)
    return SimpleNamespace(
        boxes=SimpleNamespace(cls=np.array(classes if classes is not None else [1] * count),
                              conf=np.array(scores if scores is not None else [0.9] * count)),
        masks=SimpleNamespace(data=np.asarray(masks, dtype=np.float32)))


def bottle_mask():
    mask = np.zeros((32, 40), np.float32)
    mask[8:24, 10:30] = 1
    return mask


class FakeYOLO:
    names = {0: "person", 1: "bottle"}
    ckpt_path = "fake-no-download.pt"

    def __init__(self, predictions):
        self.predictions = iter(predictions)
        self.calls = []

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        assert kwargs["retina_masks"] is True
        assert kwargs["classes"] == [1]
        return [next(self.predictions)]


def test_class_name_is_resolved_without_hardcoded_coco_id():
    assert segment.find_class_id({13: "Bottle", 4: "person"}, "bottle") == 13
    with pytest.raises(ValueError, match="does not contain"):
        segment.find_class_id({0: "person"}, "bottle")


def test_missing_detection_has_no_fabricated_mask():
    mask, info = segment.choose_mask(result(), 1, (32, 40))
    assert mask is None and info["status"] == "missing"


def test_multiple_bottles_require_explicit_selection():
    prediction = result([bottle_mask(), bottle_mask()], scores=[0.9, 0.8])
    mask, info = segment.choose_mask(prediction, 1, (32, 40))
    assert mask is None and info["status"] == "ambiguous"


def test_largest_and_confidence_policies_are_distinct():
    small = bottle_mask()
    small[12:, :] = 0
    large = bottle_mask()
    prediction = result([small, large], scores=[0.95, 0.6])
    largest, info = segment.choose_mask(prediction, 1, (32, 40), selection="largest", min_pixels=1)
    assert largest.sum() == large.sum() and info["confidence"] == 0.6
    highest, _ = segment.choose_mask(prediction, 1, (32, 40), selection="highest-confidence", min_pixels=1)
    assert highest.sum() == small.sum()


def test_other_classes_are_not_used_even_with_higher_confidence():
    prediction = result([bottle_mask(), bottle_mask()], scores=[0.99, 0.7], classes=[0, 1])
    mask, info = segment.choose_mask(prediction, 1, (32, 40))
    assert mask is not None and info["candidates"] == 1 and info["confidence"] == 0.7


def test_wrong_resolution_is_rejected_not_silently_resized():
    prediction = result([np.ones((16, 20), np.float32)])
    with pytest.raises(ValueError, match="mask grid"):
        segment.choose_mask(prediction, 1, (32, 40))


def test_tiny_mask_is_rejected():
    prediction = result([np.zeros((32, 40), np.float32)])
    mask, info = segment.choose_mask(prediction, 1, (32, 40))
    assert mask is None and info["status"] == "too_small"


def test_full_resolution_outputs_preserve_source_rgb(toy_inputs, tmp_path):
    images, _, _, _ = toy_inputs
    before = {path.name: path.read_bytes() for path in images.iterdir()}
    model = FakeYOLO([result([bottle_mask()], scores=[0.4])] * 3)
    output = tmp_path / "yolo"
    report = segment.generate_masks(model, images, output, device="cpu")
    assert report["saved"] == 3 and report["unresolved"] == 0 and report["completed"]
    assert report["flagged_for_review"] == 3
    for path in images.iterdir():
        assert path.read_bytes() == before[path.name]
        actual = binary_mask(output / "masks" / path.name, (32, 40))
        np.testing.assert_array_equal(actual, bottle_mask().astype(bool))
        assert read_image(output / "overlays" / path.name).shape == (32, 40, 3)
    assert len(model.calls) == 3
    assert json.loads((output / "segmentation_report.json").read_text())["saved"] == 3


def test_unresolved_images_never_receive_blank_or_merged_masks(toy_inputs, tmp_path):
    images, _, _, _ = toy_inputs
    model = FakeYOLO([result(), result([bottle_mask(), bottle_mask()]), result([bottle_mask()])])
    output = tmp_path / "mixed"
    report = segment.generate_masks(model, images, output, device="cpu")
    assert report["saved"] == 1 and report["unresolved"] == 2
    assert not (output / "masks/frame_0000.png").exists()
    assert not (output / "masks/frame_0001.png").exists()
    assert (output / "masks/frame_0002.png").exists()


def test_existing_masks_are_not_recomputed_without_overwrite(toy_inputs, tmp_path):
    images, _, _, _ = toy_inputs
    output = tmp_path / "resume"
    segment.generate_masks(FakeYOLO([result([bottle_mask()])] * 3), images, output, device="cpu")
    unused = FakeYOLO([])
    report = segment.generate_masks(unused, images, output, device="cpu")
    assert report["existing"] == 3 and report["saved"] == 0 and not unused.calls
    assert report["flagged_for_review"] == 0
    assert report["images"][0]["confidence"] == 0.9  # Preserve original provenance and scores.


def test_changed_rgb_with_same_filename_is_not_silently_reused(toy_inputs, tmp_path):
    images, _, _, _ = toy_inputs
    output = tmp_path / "changed_source"
    segment.generate_masks(FakeYOLO([result([bottle_mask()])] * 3), images, output, device="cpu")
    write_image(images / "frame_0000.png", np.full((32, 40, 3), 17, np.uint8))
    report = segment.generate_masks(FakeYOLO([]), images, output, device="cpu")
    assert report["existing"] == 2 and report["unresolved"] == 1
    assert report["images"][0]["status"] == "stale_existing"


def test_changed_settings_require_explicit_overwrite(toy_inputs, tmp_path):
    images, _, _, _ = toy_inputs
    output = tmp_path / "changed_settings"
    segment.generate_masks(FakeYOLO([result([bottle_mask()])] * 3), images, output, device="cpu")
    report = segment.generate_masks(FakeYOLO([]), images, output, device="cpu", confidence=0.3)
    assert report["unresolved"] == 3 and report["existing"] == 0


def test_overwrite_archives_stale_masks_before_failed_predictions(toy_inputs, tmp_path):
    images, _, _, _ = toy_inputs
    output = tmp_path / "overwrite"
    segment.generate_masks(FakeYOLO([result([bottle_mask()])] * 3), images, output, device="cpu")
    report = segment.generate_masks(FakeYOLO([result()] * 3), images, output, device="cpu", overwrite=True)
    assert report["unresolved"] == 3 and not list((output / "masks").glob("*.png"))
    assert len(list((output / "previous").glob("*/masks/*.png"))) == 3
    assert len(list((output / "previous").glob("*/overlays/*.png"))) == 3


def test_incomplete_existing_outputs_are_explicit_errors(toy_inputs, tmp_path):
    images, _, _, _ = toy_inputs
    output = tmp_path / "incomplete"
    (output / "masks").mkdir(parents=True)
    write_image(output / "masks/frame_0000.png", bottle_mask().astype(np.uint8) * 255)
    report = segment.generate_masks(FakeYOLO([result([bottle_mask()])] * 2), images, output, device="cpu")
    assert report["unresolved"] == 1
    assert report["images"][0]["status"] == "invalid_existing"


def test_interrupted_inference_report_marks_unprocessed_frames(toy_inputs, tmp_path):
    images, _, _, _ = toy_inputs
    output = tmp_path / "interrupted"
    class BrokenYOLO(FakeYOLO):
        def predict(self, **kwargs):
            raise RuntimeError("test inference failure")
    with pytest.raises(RuntimeError, match="test inference failure"):
        segment.generate_masks(BrokenYOLO([]), images, output, device="cpu")
    report = json.loads((output / "segmentation_report.json").read_text())
    assert report["unresolved"] == 3 and report["unprocessed"] == 3 and not report["completed"]
    assert report["failed_source"] == "frame_0000.png" and "test inference failure" in report["error"]


def test_cli_help_does_not_import_ultralytics_or_download_weights(capsys):
    with pytest.raises(SystemExit) as status:
        segment.main(["--help"])
    assert status.value.code == 0
    output = capsys.readouterr().out
    assert "YOLO" in output and "--select" in output
