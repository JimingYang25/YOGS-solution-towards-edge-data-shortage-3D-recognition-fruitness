"""One-command verification and interview benchmark demo for YOGS."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from segment_gaussian.model import GaussianCloud  # noqa: E402
from segment_gaussian.surfel_renderer import render_surfels  # noqa: E402
from segment_gaussian.tiled_renderer import render_cloud_tiled  # noqa: E402


def inspect_ply(path: Path) -> dict:
    """Validate binary little-endian 3DGS PLY header, vertex count, and finiteness."""
    raw = path.read_bytes()
    marker = b"end_header\n"
    idx = raw.find(marker)
    if idx < 0:
        raise ValueError(f"Missing end_header in {path}")
    header_lines = raw[:idx].decode("ascii").splitlines()
    fmt = next((l.split()[1] for l in header_lines if l.startswith("format ")), "unknown")
    n_verts = next(int(l.split()[2]) for l in header_lines if l.startswith("element vertex "))
    props = [l.split()[-1] for l in header_lines if l.startswith("property ")]
    payload = raw[idx + len(marker) :]
    arr = np.frombuffer(payload, dtype="<f4")
    expected_floats = n_verts * len(props)
    if arr.size != expected_floats:
        raise ValueError(f"{path}: expected {expected_floats} floats, got {arr.size}")
    finite = bool(np.isfinite(arr).all())
    if not finite:
        raise ValueError(f"{path}: contains non-finite values")
    return {
        "name": path.relative_to(ROOT).as_posix(),
        "format": fmt,
        "vertices": n_verts,
        "properties": len(props),
        "mb": round(path.stat().st_size / (1024.0 * 1024.0), 3),
        "finite": finite,
    }


def benchmark_renderers() -> None:
    """Run live forward+backward pass for pure-PyTorch 3DGS and 2DGS renderers."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(42)
    xyz = rng.uniform(-0.3, 0.3, size=(512, 3)).astype(np.float32)
    xyz[:, 2] += 1.5
    rgb = rng.uniform(0.1, 0.9, size=(512, 3)).astype(np.float32)

    T = torch.eye(4, dtype=torch.float32, device=device)
    K = torch.tensor(
        [[180.0, 0.0, 80.0], [0.0, 180.0, 60.0], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
        device=device,
    )
    width, height = 160, 120

    print(f"\n[Live PyTorch Renderer Smoke Benchmark] device={device}, N=512 primitives, {width}x{height}")
    for label, fn in (("3DGS tiled_renderer", render_cloud_tiled), ("2DGS surfel_renderer", render_surfels)):
        cloud = GaussianCloud(xyz, rgb, device=device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        rgb_out, alpha_out, extras = fn(cloud, T, K, width, height)
        loss = rgb_out.mean() + 0.1 * alpha_out.mean()
        if "distortion" in extras:
            loss = loss + 0.01 * extras["distortion"].mean()
        loss.backward()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        else:
            peak_mb = 0.0
        dt_ms = (time.perf_counter() - t0) * 1000.0
        grads_finite = all(
            p.grad is not None and torch.isfinite(p.grad).all().item() for p in cloud.parameters()
        )
        assert grads_finite, f"{label} produced non-finite gradients"
        print(
            f"  - {label:<22}: fwd+bwd={dt_ms:6.2f} ms | peak_vram={peak_mb:5.2f} MB | "
            f"rgb={tuple(rgb_out.shape)} | grads_finite={grads_finite}"
        )


def main() -> None:
    print("=== YOGS Portfolio Verification & Summary ===")
    ply_paths = sorted((ROOT / "assets").rglob("*.ply"))
    print(f"\n[1/3] Validating {len(ply_paths)} Exported Gaussian PLY Assets:")
    for p in ply_paths:
        info = inspect_ply(p)
        print(
            f"  - {info['name']:<42} | N={info['vertices']:>5} | props={info['properties']} | "
            f"{info['mb']:.3f} MB | finite={info['finite']}"
        )

    jar_cmp = json.loads((ROOT / "assets/jar/jar_comparison.json").read_text(encoding="utf-8"))
    abl = json.loads((ROOT / "assets/redcan_ablations/ablation_summary.json").read_text(encoding="utf-8"))

    print("\n[2/3] Curated Quantitative Results:")
    print(
        f"  Jar Segmented (26 views, train-view metric, held_out={jar_cmp['held_out_test']}):\n"
        f"    * 512 GS  -> FG PSNR={jar_cmp['baseline_fg_psnr_db']:.2f} dB, FG L1={jar_cmp['baseline_fg_l1']:.4f}, "
        f"BG alpha={jar_cmp['baseline_bg_alpha']:.4f}\n"
        f"    * 4096 GS -> FG PSNR={jar_cmp['candidate_fg_psnr_db']:.2f} dB, FG L1={jar_cmp['candidate_fg_l1']:.4f}, "
        f"BG alpha={jar_cmp['candidate_bg_alpha']:.4f} ({jar_cmp['views_with_lower_fg_l1']}/{jar_cmp['frames']} views improved)"
    )

    v3 = abl["variants"]["3dgs_tiled_4096"]["reserved"]
    v2 = abl["variants"]["2dgs_surfels_4096"]["reserved"]
    vd = abl["variants"]["2dgs_depth_prior_4096"]["reserved"]
    print(
        "  Red-Can Controlled Ablations (8 train / 2 reserved, 109.81 deg spread, 4096 primitives, 2600 steps):\n"
        f"    * 3DGS Tiled       -> Res PSNR={v3['fg_psnr_db']:.2f} dB | L1={v3['fg_l1']:.4f} | "
        f"ExtOpacity={v3['exterior_opacity_mass']*100:.2f}% | AlphaIoU={v3['alpha_iou_05']:.3f}\n"
        f"    * 2DGS Surfels     -> Res PSNR={v2['fg_psnr_db']:.2f} dB | L1={v2['fg_l1']:.4f} | "
        f"ExtOpacity={v2['exterior_opacity_mass']*100:.2f}% | AlphaIoU={v2['alpha_iou_05']:.3f}\n"
        f"    * 2DGS+Depth Prior -> Res PSNR={vd['fg_psnr_db']:.2f} dB | L1={vd['fg_l1']:.4f} | "
        f"ExtOpacity={vd['exterior_opacity_mass']*100:.2f}% | AlphaIoU={vd['alpha_iou_05']:.3f}"
    )

    print("\n[3/3] Pure-PyTorch Differentiable 3DGS / 2DGS Live Check:")
    benchmark_renderers()
    print("\nALL_YOGS_CHECKS_OK")


if __name__ == "__main__":
    main()
