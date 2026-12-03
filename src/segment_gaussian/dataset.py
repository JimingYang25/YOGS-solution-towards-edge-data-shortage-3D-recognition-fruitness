"""Keep full RGB for SfM; prepare separate foreground/background/unknown labels."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .io import binary_mask, new_output, read_image, read_json, sha256, write_image, write_json


def supervision_regions(mask: np.ndarray, valid: np.ndarray, boundary: int):
    """Return disjoint reliable foreground and known background. Neither = unknown.

    The uncertainty band and invalid/occluded pixels receive NO RGB or alpha loss.
    For foreground occlusions, users must supply a validity mask; a binary object
    mask alone cannot distinguish an occluder from known empty background.
    """
    if boundary < 0:
        raise ValueError("boundary must be nonnegative")
    kernel = np.ones((2 * boundary + 1, 2 * boundary + 1), np.uint8)
    eroded = cv2.erode(mask.astype(np.uint8), kernel) > 0
    dilated = cv2.dilate(mask.astype(np.uint8), kernel) > 0
    return eroded & valid, (~dilated) & valid


def prepare(images: Path, masks: Path, calibration: Path, output: Path,
            boundary: int = 2, validity: Path | None = None) -> Path:
    """Undistort raw images and same-grid masks together, without cropping/resizing.

    Already-undistorted inputs require a calibration file containing their actual
    pinhole K and zero distortion. Never apply raw distortion parameters twice.
    """
    images, masks, calibration = (Path(p).resolve() for p in (images, masks, calibration))
    config = read_json(calibration)
    width, height = map(int, config["image_size_px"])
    model_name = str(config.get("model", "")).lower()
    if "fisheye" in model_name or not ("pinhole" in model_name or model_name == "opencv"):
        raise ValueError("Calibration must explicitly identify an OpenCV pinhole model, not fisheye")
    if min(width, height) <= 0:
        raise ValueError("Calibration image dimensions must be positive")
    K = np.asarray(config["camera_matrix"], dtype=np.float64)
    distortion = np.asarray(config["distortion_coefficients"], dtype=np.float64)
    if K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0:
        raise ValueError("Invalid pinhole intrinsic matrix")
    if not np.allclose(K[2], [0, 0, 1]) or abs(K[0, 1]) > 1e-10:
        raise ValueError("Only zero-skew OpenCV intrinsics are supported")
    if distortion.size not in (4, 5, 8, 12, 14) or not np.isfinite(distortion).all():
        raise ValueError("Expected OpenCV distortion coefficients, not a fisheye model")
    if boundary < 0:
        raise ValueError("boundary must be nonnegative")
    paths = sorted(p for p in images.iterdir()
                   if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if len(paths) < 3:
        raise ValueError("At least three overlapping RGB views are required")
    if len({p.stem.casefold() for p in paths}) != len(paths):
        raise ValueError("Image stems must be unique, including case")
    # Preflight every input before creating an output directory.
    for path in paths:
        rgb = read_image(path)
        if rgb.shape[:2] != (height, width):
            raise ValueError(f"{path.name}: resolution differs from calibration {(width, height)}")
        mask = binary_mask(masks / (path.stem + ".png"), (height, width))
        if not mask.any():
            raise ValueError(f"Empty object mask: {path.name}")
        if validity is not None:
            binary_mask(Path(validity) / (path.stem + ".png"), (height, width))

    map_x, map_y = cv2.initUndistortRectifyMap(K, distortion, None, K,
                                            (width, height), cv2.CV_32FC1)
    # Reject synthetic black border pixels, including partial bilinear footprints.
    support = (map_x >= 0) & (map_y >= 0) & (map_x <= width - 1) & (map_y <= height - 1)
    output = new_output(output)
    for directory in ("images", "masks", "valid", "foreground", "background"):
        (output / directory).mkdir()
    frames = []
    for path in paths:
        name = path.stem + ".png"
        rgb = cv2.remap(read_image(path), map_x, map_y, cv2.INTER_LINEAR)
        object_mask = binary_mask(masks / name, (height, width))
        valid = np.ones((height, width), bool) if validity is None else binary_mask(
            Path(validity) / name, (height, width))
        object_mask = cv2.remap(object_mask.astype(np.uint8), map_x, map_y,
                                cv2.INTER_NEAREST) > 0
        # Bilinear remap of validity conservatively rejects interpolation across unknowns.
        valid = (cv2.remap(valid.astype(np.float32), map_x, map_y,
                          cv2.INTER_LINEAR) >= 1.0 - 1e-6) & support
        foreground, background = supervision_regions(object_mask, valid, boundary)
        if not foreground.any():
            raise ValueError(f"No reliable object interior after erosion: {name}; reduce --boundary")
        write_image(output / "images" / name, rgb)  # Full RGB, NOT masked RGB.
        for directory, mask in (("masks", object_mask), ("valid", valid),
                                ("foreground", foreground), ("background", background)):
            write_image(output / directory / name, mask.astype(np.uint8) * 255)
        frames.append({"name": name, "source_name": path.name,
                       "source_rgb_sha256": sha256(path),
                       "source_mask_sha256": sha256(masks / name),
                       "source_validity_sha256": None if validity is None else sha256(Path(validity) / name),
                       "image": f"images/{name}", "mask": f"masks/{name}",
                       "valid": f"valid/{name}", "foreground": f"foreground/{name}",
                       "background": f"background/{name}"})
    # OpenCV places pixel centers at integers; COLMAP and gsplat use i+0.5.
    # Shift only geometric coordinates, not image arrays or undistortion maps.
    K_corner = K.copy()
    K_corner[:2, 2] += 0.5
    manifest = {"schema_version": 1, "width": width, "height": height,
                "K": K_corner.tolist(), "K_opencv": K.tolist(),
                "distortion": [0.0] * 5, "boundary_px": boundary,
                "source_calibration": str(calibration),
                "source_calibration_sha256": sha256(calibration),
                "calibration_status": config.get("status", "unspecified"),
                "coordinate_convention": "x right, y down, z forward; K uses COLMAP/gsplat pixel centers at i+0.5",
                "processing": "Undistorted to original OpenCV K; no crop or resize; geometric K shifted +0.5 px",
                "frames": frames}
    write_json(output / "manifest.json", manifest)
    print(f"Prepared {len(frames)} full RGB views and aligned masks: {output}")
    return output / "manifest.json"
