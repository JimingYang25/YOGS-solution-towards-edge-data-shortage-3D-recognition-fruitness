"""Render studio-grade 3DGS turntable GIF, multi-view card, and pipeline graphic from jar_4096.ssproj."""

from __future__ import annotations

import json
import math
import sys
import zipfile
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from segment_gaussian.model import GaussianCloud, quaternion_matrix  # noqa: E402
from segment_gaussian.tiled_renderer import render_cloud_tiled  # noqa: E402

SH_C0 = 0.28209479177387814


def _quat_mul_wxyz(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1.unbind(-1)
    w2, x2, y2, z2 = q2.unbind(-1)
    return torch.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dim=-1,
    )


def load_ssproj_cloud(ssproj_path: Path, device: torch.device) -> tuple[GaussianCloud, dict]:
    """Load PLY splats from a SuperSplat .ssproj archive and apply its upright world transform."""
    with zipfile.ZipFile(ssproj_path, "r") as zf:
        doc = json.loads(zf.read("document.json").decode("utf-8"))
        raw = zf.read("resource_0.ply")

    marker = b"end_header\n"
    idx = raw.find(marker)
    if idx < 0:
        raise ValueError(f"Missing end_header in {ssproj_path}")
    header_lines = raw[:idx].decode("ascii").splitlines()
    n_verts = next(int(l.split()[2]) for l in header_lines if l.startswith("element vertex "))
    props = [l.split()[-1] for l in header_lines if l.startswith("property ")]
    arr = np.frombuffer(raw[idx + len(marker) :], dtype="<f4").reshape(n_verts, len(props))
    col = {name: i for i, name in enumerate(props)}

    xyz = arr[:, [col["x"], col["y"], col["z"]]].copy()
    f_dc = arr[:, [col["f_dc_0"], col["f_dc_1"], col["f_dc_2"]]].copy()
    rgb = np.clip(0.5 + SH_C0 * f_dc, 1e-5, 1.0 - 1e-5).astype(np.float32)
    opacity_logits = arr[:, col["opacity"]].copy()
    log_scales = arr[:, [col["scale_0"], col["scale_1"], col["scale_2"]]].copy()
    quats = arr[:, [col["rot_0"], col["rot_1"], col["rot_2"], col["rot_3"]]].copy()

    splat = doc["splats"][0]
    pos = torch.tensor(splat["position"], dtype=torch.float32, device=device)
    scale_val = float(np.mean(splat["scale"]))
    qx, qy, qz, qw = splat["rotation"]  # PlayCanvas xyzw
    q_ss = torch.tensor([[qw, qx, qy, qz]], dtype=torch.float32, device=device)
    q_ss = torch.nn.functional.normalize(q_ss, dim=-1)
    R_ss = quaternion_matrix(q_ss)[0]

    cloud = GaussianCloud(xyz, rgb, device=device)
    with torch.no_grad():
        means_t = torch.from_numpy(xyz).to(device=device, dtype=torch.float32)
        quats_t = torch.nn.functional.normalize(
            torch.from_numpy(quats).to(device=device, dtype=torch.float32), dim=-1
        )
        cloud.means.copy_(scale_val * (means_t @ R_ss.T) + pos)
        cloud.log_scales.copy_(torch.from_numpy(log_scales).to(device=device) + math.log(scale_val))
        cloud.quats.copy_(torch.nn.functional.normalize(_quat_mul_wxyz(q_ss, quats_t), dim=-1))
        cloud.opacity_logits.copy_(torch.from_numpy(opacity_logits).to(device=device))

    return cloud, doc


def compute_core_bounds(cloud: GaussianCloud) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute core object center and robust bounding box using high-opacity Gaussians."""
    with torch.no_grad():
        pts = cloud.means.detach().cpu().numpy()
        alpha = cloud.opacity_logits.sigmoid().detach().cpu().numpy()
        rgb = cloud.color_logits.sigmoid().detach().cpu().numpy()
    keep = alpha > 0.25
    core = pts[keep] if np.sum(keep) >= 64 else pts
    bmin = np.percentile(core, 3, axis=0)
    bmax = np.percentile(core, 97, axis=0)
    center = 0.5 * (bmin + bmax)

    # Sanity log: white lid splats should sit above green body splats in Y-up space.
    bright = rgb.min(axis=1) > 0.65
    if np.any(bright) and np.any(~bright):
        print(
            f"[Orientation check] Bright-lid mean Y={pts[bright, 1].mean():.3f}, "
            f"body mean Y={pts[~bright, 1].mean():.3f} (Y-up expected: lid > body)",
            flush=True,
        )
    return center.astype(np.float32), bmin.astype(np.float32), bmax.astype(np.float32)


def make_lookat_w2c(cam_pos: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Right-handed OpenCV world_to_camera from Y-up world coordinates."""
    forward = target - cam_pos
    forward /= np.linalg.norm(forward) + 1e-8
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(forward, world_up)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    R = np.stack([right, down, forward], axis=0)
    t = -R @ cam_pos
    w2c = np.eye(4, dtype=np.float32)
    w2c[:3, :3] = R
    w2c[:3, 3] = t
    return w2c


def _project_points(pts: np.ndarray, w2c: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cam = pts @ w2c[:3, :3].T + w2c[:3, 3]
    z = cam[:, 2]
    uv = np.zeros((len(pts), 2), dtype=np.float32)
    valid = z > 0.05
    uv[valid, 0] = K[0, 0] * cam[valid, 0] / z[valid] + K[0, 2]
    uv[valid, 1] = K[1, 1] * cam[valid, 1] / z[valid] + K[1, 2]
    return uv, valid


def _draw_viewport_backdrop(
    w: int,
    h: int,
    w2c: np.ndarray,
    K: np.ndarray,
    y_floor: float,
    center: np.ndarray,
    radius_grid: float = 0.9,
) -> np.ndarray:
    """Dark SuperSplat-style gradient backdrop with projected XZ floor grid."""
    top_col = np.array([13, 17, 23], dtype=np.float32)
    bot_col = np.array([26, 33, 45], dtype=np.float32)
    t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    bg = np.clip((1.0 - t) * top_col + t * bot_col, 0, 255).astype(np.uint8)
    bg = np.broadcast_to(bg, (h, w, 3)).copy()

    cx, cz = float(center[0]), float(center[2])
    vals = np.linspace(-radius_grid, radius_grid, 13, dtype=np.float32)
    for v in vals:
        is_major = abs(float(v)) < 1e-4
        col_x = (130, 62, 62) if is_major else (42, 52, 66)
        col_z = (56, 120, 86) if is_major else (42, 52, 66)
        thick = 2 if is_major else 1

        seg_z = np.array([[cx - radius_grid, y_floor, cz + v], [cx + radius_grid, y_floor, cz + v]], dtype=np.float32)
        uv, ok = _project_points(seg_z, w2c, K)
        if ok.all():
            cv2.line(bg, tuple(np.round(uv[0]).astype(int)), tuple(np.round(uv[1]).astype(int)), col_x, thick, cv2.LINE_AA)

        seg_x = np.array([[cx + v, y_floor, cz - radius_grid], [cx + v, y_floor, cz + radius_grid]], dtype=np.float32)
        uv, ok = _project_points(seg_x, w2c, K)
        if ok.all():
            cv2.line(bg, tuple(np.round(uv[0]).astype(int)), tuple(np.round(uv[1]).astype(int)), col_z, thick, cv2.LINE_AA)
    return bg


def _draw_wireframe_bbox(img: np.ndarray, bmin: np.ndarray, bmax: np.ndarray, w2c: np.ndarray, K: np.ndarray) -> None:
    corners = np.array(
        [
            [bmin[0], bmin[1], bmin[2]],
            [bmax[0], bmin[1], bmin[2]],
            [bmax[0], bmax[1], bmin[2]],
            [bmin[0], bmax[1], bmin[2]],
            [bmin[0], bmin[1], bmax[2]],
            [bmax[0], bmin[1], bmax[2]],
            [bmax[0], bmax[1], bmax[2]],
            [bmin[0], bmax[1], bmax[2]],
        ],
        dtype=np.float32,
    )
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    uv, ok = _project_points(corners, w2c, K)
    for i, j in edges:
        if ok[i] and ok[j]:
            cv2.line(
                img,
                tuple(np.round(uv[i]).astype(int)),
                tuple(np.round(uv[j]).astype(int)),
                (76, 175, 255),
                1,
                cv2.LINE_AA,
            )


@torch.no_grad()
def render_viewport_frame(
    cloud: GaussianCloud,
    center: np.ndarray,
    bmin: np.ndarray,
    bmax: np.ndarray,
    azim_deg: float,
    elev_deg: float,
    dist: float,
    w: int,
    h: int,
    fov_deg: float = 44.0,
    draw_bbox: bool = False,
) -> np.ndarray:
    """Render upright 3DGS model composited on dark SuperSplat-style grid viewport (RGB uint8)."""
    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    offset = dist * np.array(
        [math.cos(el) * math.sin(az), math.sin(el), math.cos(el) * math.cos(az)],
        dtype=np.float32,
    )
    cam_pos = center + offset
    w2c_np = make_lookat_w2c(cam_pos, center)
    f = 0.5 * w / math.tan(0.5 * math.radians(fov_deg))
    K_np = np.array([[f, 0.0, w * 0.5], [0.0, f, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)

    device = cloud.means.device
    w2c_t = torch.from_numpy(w2c_np).to(device)
    K_t = torch.from_numpy(K_np).to(device)

    rgb_t, alpha_t, _ = render_cloud_tiled(cloud, w2c_t, K_t, w, h)
    rgb_fg = rgb_t.clamp(0.0, 1.0).cpu().numpy()
    alpha = alpha_t.clamp(0.0, 1.0).cpu().numpy()

    y_floor = float(bmin[1]) - 0.015
    bg = _draw_viewport_backdrop(w, h, w2c_np, K_np, y_floor=y_floor, center=center).astype(np.float32) / 255.0
    comp = np.clip(rgb_fg + (1.0 - alpha) * bg, 0.0, 1.0)
    out = (comp * 255.0 + 0.5).astype(np.uint8)
    if draw_bbox:
        _draw_wireframe_bbox(out, bmin, bmax, w2c_np, K_np)
    return out


def render_splat_centers_panel(cloud: GaussianCloud, center: np.ndarray, bmin: np.ndarray, bmax: np.ndarray) -> np.ndarray:
    """Render an isometric 3D matplotlib view of the 4,096 Gaussian centers + bounds."""
    with torch.no_grad():
        pts = cloud.means.detach().cpu().numpy()
        rgb = cloud.color_logits.sigmoid().detach().cpu().numpy()
        alpha = cloud.opacity_logits.sigmoid().detach().cpu().numpy()

    in_box = np.all((pts >= bmin - 0.12) & (pts <= bmax + 0.12), axis=1)
    pts_sub = pts[in_box]
    rgb_sub = rgb[in_box]
    alpha_sub = np.clip(alpha[in_box], 0.12, 0.95)

    fig = plt.figure(figsize=(5.6, 4.2), dpi=130, facecolor="#0d1117")
    ax = fig.add_subplot(111, projection="3d", facecolor="#0d1117")
    rgba = np.concatenate([rgb_sub, alpha_sub[:, None]], axis=1)
    # Map PlayCanvas (X, Z, Y) -> matplotlib (X, Z, Y_up) so vertical axis stays upright.
    ax.scatter(pts_sub[:, 0], pts_sub[:, 2], pts_sub[:, 1], c=rgba, s=5.5, depthshade=False)

    span = float(np.max(bmax - bmin)) * 0.72
    ax.set_xlim(center[0] - span, center[0] + span)
    ax.set_ylim(center[2] - span, center[2] + span)
    ax.set_zlim(center[1] - span, center[1] + span)
    ax.view_init(elev=24, azim=-55)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_facecolor((0.08, 0.11, 0.16, 0.9))
        pane.set_edgecolor("#28303d")
    ax.set_xlabel("X", color="#8b949e", fontsize=8, labelpad=-8)
    ax.set_ylabel("Z", color="#8b949e", fontsize=8, labelpad=-8)
    ax.set_zlabel("Y (up)", color="#8b949e", fontsize=8, labelpad=-8)

    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return buf


def build_pipeline_graphic(cloud: GaussianCloud, center: np.ndarray, bmin: np.ndarray, bmax: np.ndarray, dist: float) -> Path:
    """Create 4-step horizontal visual pipeline banner."""
    raw_bgr = cv2.imread(str(ROOT / "data/jar_frames/frame_0003.png"), cv2.IMREAD_COLOR)
    raw_rgb = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB)
    mask = cv2.imread(str(ROOT / "data/segmentation/jar/masks/frame_0003.png"), cv2.IMREAD_GRAYSCALE)
    fg = (mask > 127).astype(np.uint8)
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))
    rel_fg = cv2.erode(fg, k_erode)
    outer = cv2.dilate(fg, k_dil)

    # Darken background & highlight tri-region YOLO mask for instant visual pop.
    seg_vis = (raw_rgb.astype(np.float32) * 0.22).astype(np.uint8)
    seg_vis[rel_fg > 0] = raw_rgb[rel_fg > 0]
    unk = (outer > 0) & (rel_fg == 0)
    seg_vis[unk] = np.clip(0.55 * raw_rgb[unk] + 0.45 * np.array([255, 205, 30]), 0, 255).astype(np.uint8)
    c1, _ = cv2.findContours(rel_fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c2, _ = cv2.findContours(outer, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(seg_vis, c1, -1, (0, 255, 110), 2)
    cv2.drawContours(seg_vis, c2, -1, (255, 210, 40), 2)

    splat_cloud_img = render_splat_centers_panel(cloud, center, bmin, bmax)
    novel_view = render_viewport_frame(
        cloud, center, bmin, bmax, azim_deg=165.0, elev_deg=20.0, dist=dist, w=480, h=360, draw_bbox=True
    )

    steps = [
        (raw_rgb, "1. Calibrated USB RGB", "640x480 | RMS 0.274 px | Full-RGB SfM"),
        (seg_vis, "2. YOLO11n-seg Tri-Mask", "Green: Reliable FG | Yellow: +16px Unknown"),
        (splat_cloud_img, "3. Masked 3D Gaussians", "4,096 Primitives | 0.27 MB .PLY"),
        (novel_view, "4. Novel-View 3DGS Render", "24.83 dB Mean FG PSNR | Unlimited Poses"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(19.2, 4.6), dpi=150, facecolor="#0d1117")
    for i, (ax, (img, title, sub)) in enumerate(zip(axes, steps)):
        ax.set_facecolor("#0d1117")
        ax.imshow(cv2.resize(img, (480, 360), interpolation=cv2.INTER_AREA))
        ax.set_title(title, fontsize=11.5, fontweight="bold", color="#f0f6fc", pad=8)
        ax.set_xlabel(sub, fontsize=9.2, color="#8b949e", labelpad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#38bdf8" if i >= 2 else "#30363d")
            spine.set_linewidth(1.5)

    fig.subplots_adjust(left=0.02, right=0.98, top=0.84, bottom=0.14, wspace=0.16)
    for i in range(3):
        p0 = axes[i].get_position()
        p1 = axes[i + 1].get_position()
        xm = 0.5 * (p0.x1 + p1.x0)
        ym = 0.5 * (p0.y0 + p0.y1)
        fig.text(xm, ym, "->", fontsize=18, fontweight="bold", color="#58a6ff", ha="center", va="center")

    fig.suptitle(
        "YOGS Pipeline: Edge Monocular Capture -> Clean Object 3D Gaussian Asset",
        fontsize=14,
        fontweight="bold",
        color="#ffffff",
        y=0.96,
    )
    out = ROOT / "assets/jar_segmentation_pipeline.png"
    fig.savefig(out, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}", flush=True)
    return out


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[YOGS Visuals] Using device={device}", flush=True)
    cloud, _ = load_ssproj_cloud(ROOT / "assets/3d_projects/jar_4096.ssproj", device=device)
    center, bmin, bmax = compute_core_bounds(cloud)
    diag = float(np.linalg.norm(bmax - bmin))
    dist = max(1.15, diag * 2.05)
    print(f"[YOGS Visuals] Core bounds min={np.round(bmin,3)} max={np.round(bmax,3)} dist={dist:.3f}", flush=True)

    # 1. Smooth 360-degree turntable GIF (40 frames @ 448x336) starting from front BRAIN view
    frames_pil: list[Image.Image] = []
    n_frames = 40
    for i in range(n_frames):
        rel_azim = i * (360.0 / n_frames)
        azim = 165.0 + rel_azim
        img = render_viewport_frame(
            cloud, center, bmin, bmax, azim_deg=azim, elev_deg=20.0, dist=dist, w=448, h=336, draw_bbox=True
        )
        cv2.putText(
            img,
            f"YOGS Jar 4,096 GS | {rel_azim:3.0f} deg",
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            (225, 240, 255),
            1,
            cv2.LINE_AA,
        )
        frames_pil.append(Image.fromarray(img).quantize(colors=192, method=Image.Quantize.MEDIANCUT))

    gif_path = ROOT / "assets/jar_3d_turntable.gif"
    frames_pil[0].save(
        gif_path,
        save_all=True,
        append_images=frames_pil[1:],
        duration=75,
        loop=0,
        optimize=True,
    )
    print(f"Saved {gif_path} ({gif_path.stat().st_size / (1024*1024):.2f} MB)", flush=True)

    # 2. Multi-view 3D card (2x3: 4 orbit angles starting from front + top-3/4 + 3D Gaussian center cloud)
    card_views = [
        (render_viewport_frame(cloud, center, bmin, bmax, 165.0, 20.0, dist, 480, 360, draw_bbox=True), "Front Label View (0 deg)"),
        (render_viewport_frame(cloud, center, bmin, bmax, 255.0, 20.0, dist, 480, 360, draw_bbox=True), "Side View (+90 deg)"),
        (render_viewport_frame(cloud, center, bmin, bmax, 345.0, 20.0, dist, 480, 360, draw_bbox=True), "Back View (+180 deg)"),
        (render_viewport_frame(cloud, center, bmin, bmax, 75.0, 20.0, dist, 480, 360, draw_bbox=True), "Left View (+270 deg)"),
        (render_viewport_frame(cloud, center, bmin, bmax, 195.0, 48.0, dist * 1.05, 480, 360, draw_bbox=True), "Top-3/4 Elevation (48 deg)"),
        (render_splat_centers_panel(cloud, center, bmin, bmax), "4,096 Gaussian Centers (XYZ + DC RGB)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.6), dpi=150, facecolor="#0d1117")
    for ax, (img, lbl) in zip(axes.flat, card_views):
        ax.set_facecolor("#0d1117")
        ax.imshow(img)
        ax.set_title(lbl, fontsize=11, fontweight="bold", color="#f0f6fc", pad=8)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")
            spine.set_linewidth(1.2)
    fig.suptitle(
        "How the Jar 3DGS Model Looks in 3D (jar_4096.ssproj | 4,096 Gaussians | 0.27 MB)",
        fontsize=14,
        fontweight="bold",
        color="#ffffff",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.01, 1.0, 0.955), h_pad=1.8)
    card_path = ROOT / "assets/jar_3d_multiview_card.png"
    fig.savefig(card_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {card_path}", flush=True)

    # 3. 4-step pipeline banner
    build_pipeline_graphic(cloud, center, bmin, bmax, dist)


if __name__ == "__main__":
    main()
