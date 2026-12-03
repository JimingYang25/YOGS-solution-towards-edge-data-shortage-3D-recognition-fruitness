"""Build the 2x3 hero showcase board for YOGS (Jar baseline + Red-can ablations)."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Missing image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _overlay_trimask(rgb: np.ndarray, mask_path: Path, boundary_px: int = 8, padding_px: int = 16) -> np.ndarray:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Missing mask: {mask_path}")
    fg = (mask > 127).astype(np.uint8)
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * boundary_px + 1, 2 * boundary_px + 1))
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * padding_px + 1, 2 * padding_px + 1))
    reliable_fg = cv2.erode(fg, k_erode)
    outer = cv2.dilate(fg, k_dil)

    vis = rgb.copy()
    unknown_band = (outer > 0) & (reliable_fg == 0)
    vis[unknown_band] = np.clip(0.75 * vis[unknown_band] + 0.25 * np.array([255, 220, 40]), 0, 255).astype(np.uint8)
    contours_fg, _ = cv2.findContours(reliable_fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours_out, _ = cv2.findContours(outer, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, contours_fg, -1, (0, 255, 90), 2)
    cv2.drawContours(vis, contours_out, -1, (255, 215, 0), 2)
    return vis


def _tight_tiles_2x2(
    sheet_rgb: np.ndarray,
    total_cols: int,
    pick_cols: tuple[int, int, int, int],
    labels: tuple[str, str, str, str],
    out_hw: tuple[int, int] = (480, 640),
) -> np.ndarray:
    """Slice top row of a comparison sheet into 4 tightly-cropped zoom tiles arranged 2x2."""
    top_row = sheet_rgb[: sheet_rgb.shape[0] // 2, :, :]
    cell_w = top_row.shape[1] // total_cols
    cells = [top_row[28:, c * cell_w : (c + 1) * cell_w, :] for c in pick_cols]

    # Compute shared foreground bounding box across picked cells so object scale stays consistent.
    union_mask = np.zeros(cells[0].shape[:2], dtype=bool)
    for cell in cells:
        union_mask |= cell.max(axis=2) > 12
    ys, xs = np.where(union_mask)
    cy, cx = int(np.mean(ys)), int(np.mean(xs))
    span_y = int((ys.max() - ys.min()) * 1.35)
    span_x = int(span_y * (out_hw[1] / out_hw[0]))
    half_h, half_w = max(span_y // 2, 60), max(span_x // 2, 80)

    tile_h, tile_w = out_hw[0] // 2, out_hw[1] // 2
    rendered_tiles: list[np.ndarray] = []
    for cell, lbl in zip(cells, labels):
        y0 = max(0, cy - half_h)
        y1 = min(cell.shape[0], cy + half_h)
        x0 = max(0, cx - half_w)
        x1 = min(cell.shape[1], cx + half_w)
        crop = cell[y0:y1, x0:x1]
        resized = cv2.resize(crop, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        cv2.putText(resized, lbl, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 246, 252), 1, cv2.LINE_AA)
        rendered_tiles.append(resized)

    top = np.hstack([rendered_tiles[0], rendered_tiles[1]])
    bot = np.hstack([rendered_tiles[2], rendered_tiles[3]])
    grid = np.vstack([top, bot])
    cv2.line(grid, (tile_w, 0), (tile_w, out_hw[0] - 1), (48, 54, 61), 2)
    cv2.line(grid, (0, tile_h), (out_hw[1] - 1, tile_h), (48, 54, 61), 2)
    return grid


def main() -> None:
    yogs_root = Path(__file__).resolve().parents[1]

    p1_rgb = _load_rgb(yogs_root / "data/jar_frames/frame_0003.png")
    p1 = _overlay_trimask(p1_rgb, yogs_root / "data/segmentation/jar/masks/frame_0003.png")

    sheet = _load_rgb(yogs_root / "assets/jar/jar_512_vs_4096.png")
    row_h, col_w = sheet.shape[0] // 4, sheet.shape[1] // 3
    # Row index 2 corresponds to frame_0003; strip thin caption strip at the top of the row.
    y0, y1 = 2 * row_h + 24, 3 * row_h
    p2 = sheet[y0:y1, 1 * col_w : 2 * col_w, :]
    p3 = sheet[y0:y1, 2 * col_w : 3 * col_w, :]

    p4_full = _load_rgb(yogs_root / "assets/redcan_ablations/camera_coverage_109deg.png")
    # Crop left Map-0 3D direction sphere so labels are legible at panel scale.
    p4 = p4_full[55:, : p4_full.shape[1] // 2]

    p5_full = _load_rgb(yogs_root / "assets/redcan_ablations/reserved_3dgs_vs_2dgs.png")
    p5 = _tight_tiles_2x2(
        p5_full,
        total_cols=5,
        pick_cols=(0, 1, 2, 4),
        labels=("Target", "3DGS (23.65 dB)", "2DGS (24.54 dB)", "Leakage >YOLO+8px"),
    )

    p6_full = _load_rgb(yogs_root / "assets/redcan_ablations/reserved_depth_normals.png")
    p6 = _tight_tiles_2x2(
        p6_full,
        total_cols=4,
        pick_cols=(0, 1, 2, 3),
        labels=("2DGS Depth", "+Depth Prior Z", "2DGS Normals", "+Depth Normals"),
    )

    panels = [
        (p1, "1. Calibrated RGB + YOLO Tri-Mask\n(Green: Reliable FG | Yellow: +16px Unknown)"),
        (p2, "2. Object 3DGS Baseline (512 GS)\nTrain FG Mean: 21.18 dB | 0.03 MB"),
        (p3, "3. Object 3DGS Detailed (4,096 GS)\nTrain FG Mean: 24.83 dB (26/26 improved) | 0.27 MB"),
        (p4, "4. Decoupled SfM Map-0 Coverage\n189 Poses | 109.8 deg Spread (8 Train / 2 Reserved)"),
        (p5, "5. Reserved View: 3DGS vs. 2DGS Disks\nPSNR 23.65 -> 24.54 dB | L1 -5.9% | Leakage 18.35%"),
        (p6, "6. 2DGS + Aligned Depth Prior (Opt-In)\nExt. Opacity 18.35% -> 16.18% | IoU 0.726 -> 0.749"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(17.5, 10.2), dpi=160, facecolor="#0e1117")
    for ax, (img, title) in zip(axes.flat, panels):
        ax.set_facecolor("#0e1117")
        ax.imshow(img)
        ax.set_title(title, fontsize=10.5, fontweight="bold", color="#f0f6fc", pad=8)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")
            spine.set_linewidth(1.2)

    fig.suptitle(
        "YOGS: YOLO-Segmented Object-Centric 3DGS & 2DGS Reconstruction",
        fontsize=15,
        fontweight="bold",
        color="#ffffff",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.01, 1.0, 0.955), h_pad=1.8)
    out_path = yogs_root / "assets/hero_showcase.png"
    fig.savefig(out_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
