"""Small shared I/O helpers. All artifacts are JSON, PNG or pickle-free NPZ."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, data: dict) -> None:
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def new_output(path: Path) -> Path:
    """Refuse overwrites; a failed run is retained for debugging."""
    path = Path(path).resolve()
    path.mkdir(parents=True, exist_ok=False)
    return path


def read_image(path: Path, grayscale: bool = False) -> np.ndarray:
    """imdecode handles Windows Unicode paths more reliably than cv2.imread."""
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image


def write_image(path: Path, image: np.ndarray) -> None:
    ok, data = cv2.imencode(Path(path).suffix, image)
    if not ok:
        raise OSError(f"Cannot encode image: {path}")
    data.tofile(path)


def binary_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    mask = read_image(path, grayscale=True)
    if mask.shape != shape or not np.isin(mask, [0, 255]).all():
        raise ValueError(f"Mask must be {shape} with values 0/255: {path}")
    return mask == 255


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def local_path(root: Path, relative: str) -> Path:
    """Scene manifests may reference only files within their prepared dataset."""
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes the dataset: {relative}")
    return path
