"""Reusable manifest-driven YOLO supervision; dataset-specific choices stay in JSON."""
from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np

from .dataset import prepare
from .io import binary_mask, new_output, read_image, read_json, sha256, write_image, write_json


def resolve(root, value):
    return (Path(root) / value).resolve()


def image_paths(directory):
    return sorted(p for p in Path(directory).iterdir()
                  if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg"))


def load_mask_manifest(path, images):
    """Require exactly one provenance-bound YOLO mask for every input image."""
    path = Path(path).resolve()
    data = read_json(path)
    if data.get("schema_version") != 1 or data.get("backend") != "yolo":
        raise ValueError("Mask manifest requires schema_version=1 and backend=yolo")
    checkpoint = resolve(path.parent, data["checkpoint"])
    if sha256(checkpoint) != data["checkpoint_sha256"]:
        raise ValueError("YOLO checkpoint hash changed")
    frames = data["frames"]
    paths = image_paths(images)
    names = [item["source_name"] for item in frames]
    if len(names) != len(set(names)) or set(names) != {p.name for p in paths}:
        raise ValueError("Mask manifest must account for every source image exactly once")
    if len({p.stem.casefold() for p in paths}) != len(paths):
        raise ValueError("Image stems must be unique, including case")
    for item in frames:
        source = Path(images) / item["source_name"]
        mask_path = resolve(path.parent, item["mask"])
        if sha256(source) != item["source_rgb_sha256"] or sha256(mask_path) != item["mask_sha256"]:
            raise ValueError(f"Source or selected YOLO mask hash changed: {source.name}")
        mask = binary_mask(mask_path, read_image(source).shape[:2])
        if not mask.any():
            raise ValueError(f"Empty YOLO mask: {source.name}")
    return data


def unknown_validity(mask, policy):
    """Mask interior is valid; uncertain exterior is excluded before undistortion."""
    if set(policy) != {"mode", "padding_px"}:
        raise ValueError("Unknown policy requires exactly mode and padding_px")
    padding = policy["padding_px"]
    if not isinstance(padding, int) or padding < 0:
        raise ValueError("padding_px must be a nonnegative integer")
    if policy["mode"] == "silhouette":
        neighborhood = cv2.dilate(mask.astype(np.uint8), np.ones((padding*2+1, padding*2+1), np.uint8)) > 0
    elif policy["mode"] == "bbox":
        yy, xx = np.where(mask)
        if not len(xx):
            raise ValueError("Cannot bound an empty mask")
        neighborhood = np.zeros_like(mask)
        neighborhood[max(0, yy.min()-padding):min(mask.shape[0], yy.max()+padding+1),
                     max(0, xx.min()-padding):min(mask.shape[1], xx.max()+padding+1)] = True
    else:
        raise ValueError(f"Unknown uncertainty mode: {policy['mode']}")
    return mask | ~neighborhood


def prepare_full_scene(images, calibration, output):
    """Supervise all valid undistorted pixels; coverage masks are not segmentation."""
    images, calibration = Path(images).resolve(), Path(calibration).resolve()
    paths = image_paths(images)
    if len(paths) < 3:
        raise ValueError("At least three overlapping RGB views are required")
    output = new_output(output)
    masks, validity = output / "selected_masks", output / "validity"
    masks.mkdir()
    validity.mkdir()
    for source in paths:
        coverage = np.full(read_image(source).shape[:2], 255, np.uint8)
        name = source.stem + ".png"
        write_image(masks / name, coverage)
        write_image(validity / name, coverage)
    manifest_path = prepare(images, masks, calibration, output / "prepared", boundary=0, validity=validity)
    manifest = read_json(manifest_path)
    manifest.update({"reconstruction_mode": "full_scene", "segmentation_backend": "none",
                     "experimental_only": True, "approved_for_reconstruction": False,
                     "supervision": "All valid undistorted RGB pixels; no object segmentation"})
    write_json(manifest_path, manifest)
    return manifest_path


def prepare_dataset(images, mask_manifest, calibration, output, boundary_px=2,
                    unknown_policy=None, policy_overrides=None):
    """Prepare a new raw-to-pinhole dataset without modifying selected YOLO masks."""
    images, mask_manifest, calibration = map(lambda p: Path(p).resolve(), (images, mask_manifest, calibration))
    selection = load_mask_manifest(mask_manifest, images)
    default = unknown_policy or {"mode": "silhouette", "padding_px": 16}
    overrides = policy_overrides or {}
    names = {row["source_name"] for row in selection["frames"]}
    if set(overrides) - names:
        raise ValueError("Uncertainty override refers to an unknown source image")
    output = new_output(output)
    masks, validity = output / "selected_masks", output / "validity"
    masks.mkdir(); validity.mkdir()
    policies = {}
    for row in selection["frames"]:
        source = images / row["source_name"]
        shape = read_image(source).shape[:2]
        mask = binary_mask(resolve(mask_manifest.parent, row["mask"]), shape)
        name = source.stem + ".png"
        policy = overrides.get(source.name, default)
        valid = unknown_validity(mask, policy)
        write_image(masks / name, mask.astype(np.uint8)*255)
        write_image(validity / name, valid.astype(np.uint8)*255)
        policies[name] = policy
    manifest_path = prepare(images, masks, calibration, output / "prepared", boundary_px, validity)
    manifest = read_json(manifest_path)
    manifest.update({"experimental_only": selection.get("experimental_only", True),
                     "approved_for_reconstruction": selection.get("approved_for_reconstruction", False),
                     "segmentation_backend": "yolo", "mask_manifest": str(mask_manifest),
                     "mask_manifest_sha256": sha256(mask_manifest), "unknown_policies": policies})
    write_json(manifest_path, manifest)
    return manifest_path
