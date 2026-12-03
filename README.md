<div align="center">

# YOGS — YOLO-Segmented Object-Centric 3D & 2D Gaussian Splatting

**Solving Edge Data Shortage for 3D Recognition via Calibrated Monocular Capture, Semantic Tri-Masks & Pure-PyTorch Gaussian Splatting**

[![PyTorch](https://img.shields.io/badge/PyTorch-2.7%20CUDA-ee4c2c?logo=pytorch&logoColor=white)](#architecture--engineering-highlights)
[![Renderers](https://img.shields.io/badge/Renderers-3DGS%20%2B%202DGS%20(Pure%20Torch)-2ea44f)](#quantitative-benchmarks)
[![Segmentation](https://img.shields.io/badge/Segmentation-YOLO11n--seg%20Tri--Mask-0969da)](#from-cluttered-monocular-rgb-to-027-mb-3d-gaussian-asset)
[![Model Size](https://img.shields.io/badge/Object%20PLY-0.27%20MB%20(4%2C096%20GS)-8957e5)](#interactive-3d-supersplat--multi-view-inspection)
[![Tests](https://img.shields.io/badge/Tests-307%20Passing-2ea44f)](#quickstart--reproducibility)

*Turn 26 low-cost `640×480` USB frames into a **`0.27 MB`** relightable/novel-view 3D Gaussian object asset — while benchmarking 3DGS vs. perspective 2DGS surface disks & monocular depth priors under frozen poses.*

</div>

---

## From Cluttered Monocular RGB to `0.27 MB` 3D Gaussian Asset

![YOGS Segmentation-to-3DGS Pipeline](assets/jar_segmentation_pipeline.png)

### Why YOGS for Edge Data Shortage & 3D Recognition?
- **No heavy scanning rig required:** Reconstructs isolated 3D object models directly from a single calibrated consumer USB webcam (`640×480`, `RMS 0.274 px`).
- **Decoupled tracking + clean object extraction:** Full-RGB SfM / ORB-SLAM3 keeps background structure to stabilize camera poses, while **YOLO11n-seg tri-masks** isolate the object cleanly (`0.27 MB` vs. `1.06 MB` full scene).
- **Unlimited synthetic viewpoints from `~26` captures:** Render novel camera viewpoints (`24.83 dB` mean FG PSNR at `4,096` GS) to augment downstream 3D recognition, pose estimation, or manipulation datasets.

---

## 3D Model Showcase (Live Animated Previews)

| 360° 3DGS Viewport Turntable (`jar_4096.ssproj`) | Segmented Object Orbit (`4,096 GS`, `0.27 MB`) | Unsegmented Full Scene (`16,384 GS`, `1.06 MB`) |
| :---: | :---: | :---: |
| ![Jar 3D Turntable](assets/jar_3d_turntable.gif) | ![Jar 4096 Orbit](assets/jar/jar_4096_orbit.gif) | ![Full Scene Orbit](assets/jar/full_scene_orbit.gif) |

| Novel-View Interpolation (`jar_4096`) | 512 GS vs. 4,096 GS Visual Sharpness |
| :---: | :---: |
| ![Jar 4096 Interp](assets/jar/jar_4096_interp.gif) | ![Jar 512 vs 4096](assets/jar/jar_512_vs_4096.png) |

---

## Interactive 3D SuperSplat & Multi-View Inspection

Below is the actual trained `jar_4096` 3DGS model rendered upright in SuperSplat's world frame alongside its `4,096` Gaussian centers `(XYZ + DC RGB)`:

![Jar 3D Multi-View Card](assets/jar_3d_multiview_card.png)

**Inspect the 3D Gaussians interactively in your browser:**
1. Open [**SuperSplat Editor**](https://superspl.at/editor).
2. Drag and drop any `.ssproj` or `.ply` file below straight into the viewport:

| Interactive Asset | Primitives | Size | Notes |
|---|---:|---:|---|
| [`assets/3d_projects/jar_4096.ssproj`](assets/3d_projects/jar_4096.ssproj) | `4,096` | `0.30 MB` | **Recommended** upright SuperSplat scene + grid & camera pose |
| [`assets/3d_projects/jar_dssim.ssproj`](assets/3d_projects/jar_dssim.ssproj) | `4,096` | `0.30 MB` | Structural SSIM-regularized jar variant |
| [`assets/3d_projects/jar.ssproj`](assets/3d_projects/jar.ssproj) | `512` | `0.04 MB` | Lightweight 512-Gaussian reference baseline |
| [`assets/jar/jar_4096.ply`](assets/jar/jar_4096.ply) | `4,096` | `0.27 MB` | Standard degree-0 3DGS `.ply` (`x,y,z,f_dc,opacity,scale,rot`) |
| [`assets/redcan_ablations/redcan_2dgs_depth.ply`](assets/redcan_ablations/redcan_2dgs_depth.ply) | `4,096` | `0.27 MB` | 2DGS + Depth Anything V2 prior viewer `.ply` |

---

## Controlled Ablations & Visual Evidence

![YOGS Hero Ablation Showcase](assets/hero_showcase.png)

### 1. Segmented Object Capacity (`Jar`, `26` Calibrated Views, Identical Poses & Masks)

| Run | Primitives | Renderer | FG PSNR (↑) | FG L1 (↓) | BG Alpha (↓) | Asset Size | Note |
|---|---:|---|---:|---:|---:|---:|---|
| Object Baseline (`jar_512`) | `512` | `torch_reference` | `21.18 dB` | `0.0579` | `0.0064` | `0.034 MB` | Coarse label silhouette |
| **Object Detailed (`jar_4096`)** | **`4,096`** | **`torch_tiled`** | **`24.83 dB`** | **`0.0347`** | **`0.0032`** | **`0.266 MB`** | **26/26 views improved** (`102 MB` peak VRAM) |
| Full Scene (`full_scene_16384`) | `16,384` | `torch_tiled` | — | — | — | `1.063 MB` | Target + tabletop + room |

*(Jar numbers are training-view measurements on calibrated sequences; see [`assets/jar/jar_comparison.json`](assets/jar/jar_comparison.json).)*

### 2. Representation & Geometry Prior (`Red-Can`, `109.81°` Coverage, `8` Train / `2` Reserved Views)

All three variants share identical frozen Map-0 poses (`189` poses, `1.245 px` median reproj), intrinsics, `131` training-only colored seeds, and YOLO masks over `2,600` updates ([`ablation_summary.json`](assets/redcan_ablations/ablation_summary.json)):

| Variant | Reserved PSNR (↑) | Reserved L1 (↓) | Exterior Opacity `>YOLO+8px` (↓) | Alpha IoU `@0.5` (↑) | `.PLY` |
|---|---:|---:|---:|---:|---|
| **3DGS (`tiled_renderer.py`)** | `23.65 dB` | `0.0378` | `19.88%` | `0.715` | [`redcan_3dgs.ply`](assets/redcan_ablations/redcan_3dgs.ply) |
| **2DGS (`surfel_renderer.py`)** | **`24.54 dB`** | **`0.0356` (`-5.90%`)** | `18.35%` | `0.726` | [`redcan_2dgs_disks.ply`](assets/redcan_ablations/redcan_2dgs_disks.ply) |
| **2DGS + Depth Anything V2 Prior** | **`24.54 dB`** | `0.0359` | **`16.18%`** | **`0.749`** | [`redcan_2dgs_depth.ply`](assets/redcan_ablations/redcan_2dgs_depth.ply) |

---

## Architecture & Engineering Highlights

```mermaid
flowchart LR
    A["Calibrated USB RGB (640x480, RMS 0.274 px)"] --> B["Full-RGB Pose Track (COLMAP SfM / ORB-SLAM3)"]
    A --> C["YOLO11n-seg Tri-Region Mask (FG / +16px Unknown / BG)"]
    B --> D["Mask-Consistent Object Seed Filtering"]
    C --> D
    D --> E{"Pure-PyTorch Differentiable Renderer"}
    E --> F["Tiled 3DGS (32x32 Ellipse Culling + Recompute Backward)"]
    E --> G["Perspective 2DGS Surfels (Ray-Disk Homography + Distortion)"]
    G -.-> H["Opt-In Aligned Depth Anything V2 Prior"]
    F --> I["Degree-0 3DGS .PLY + SHA-256 Reproducibility Gate"]
    G --> I
```

<details>
<summary><b>Click to expand: Custom Pure-PyTorch Renderers, SLAM Guidance & Solved Bugs</b></summary>

1. **Bounded-Memory Pure-PyTorch 3DGS ([`tiled_renderer.py`](src/segment_gaussian/tiled_renderer.py)):**
   - Analytic EWA Jacobian $J R \Sigma R^\top J^\top$, conservative $q \le 2\ln(255\alpha)$ tile culling on `32×32` tiles, and custom `_RecomputeTiles` autograd keeping `4,096`-Gaussian optimization at **`~102 MB`** peak GPU memory (`106,883,584 B`).
2. **Perspective 2DGS Surface Disks ([`surfel_renderer.py`](src/segment_gaussian/surfel_renderer.py)):**
   - Exact ray–disk homography intersection (`hu × hv`), local training-seed PCA normal initialization, and **translation-invariant depth-distortion moments** (`m - m[..., :1]`) preventing FP32 cancellation.
3. **Real-Time ORB-SLAM3 Capture Guidance ([`native_tracking.py`](src/segment_gaussian/native_tracking.py), [`capture_guidance.py`](src/segment_gaussian/capture_guidance.py)):**
   - Asynchronous headless ORB-SLAM3 WSL worker (`7.38–7.66 ms` median native call; `9.38–10.34 ms` arrival-to-result) + coordinate-generation reset tracking + `109.81°` farthest-point view selection.
4. **Hard Engineering Bugs Solved:**
   - Resolved cross-TU `-march=native` Eigen ABI layout mismatch corrupting ORB-SLAM3 map-generation counters.
   - Eliminated COLMAP SQLite WAL sidecar hash drift breaking `--resume` SHA-256 verification via `mode=ro&immutable=1`.
   - Fixed LK-tracked ORB `KeyPoint(angle=-1)` orientation loss using a shared discrete radius-15 centroid orientation helper (`3/100 → 100/100` exact octave-0 descriptor matches).

</details>

<details>
<summary><b>Click to expand: Honest Acceptance Gate & Known Limitations</b></summary>

- `clean_object_accepted` and `fused_surface_accepted` remain **`false`** by design: specular reflections on metallic lids (Red-Can) induce floaters under **degree-0 view-independent RGB**, `109.8°` single-side coverage leaves rear/grazing angles under-constrained, and exported surface patches (`17,514` vertices / `18,351` faces) are per-view depth meshes rather than a fused watertight mesh.
- Reserved views in Red-Can were included in upstream all-RGB SfM, making reserved scores a controlled rendering benchmark rather than an unseen-SfM capture benchmark.

</details>

---

## Quickstart & Reproducibility

<details open>
<summary><b>1-Command Live Verification & Benchmark Demo (~15s)</b></summary>

```powershell
cd D:/Desktop/projects/YOGS
$env:PYTHONPATH = "D:/Desktop/projects/YOGS/src;D:/Desktop/projects/segment_gaussian/.runtime/gsplat153_wheels"
F:/conda/envs/slam_gau/python.exe scripts/demo_summary.py
```

Validates all `6` exported `.ply` assets (`17` float32 properties, finite weights), prints Jar & Red-Can benchmark tables, and executes a live pure-PyTorch CUDA forward+backward check for both `tiled_renderer` (3DGS) and `surfel_renderer` (2DGS).

</details>

<details>
<summary><b>CLI, Full 307-Test Suite & Training From Scratch</b></summary>

```powershell
# Inspect CLI
F:/conda/envs/slam_gau/python.exe -m segment_gaussian --help

# Run full regression suite (Expected: 307 passed, 2 warnings)
New-Item -ItemType Directory -Force -Path .test_work | Out-Null
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
$env:PYTHONPATH = "D:/Desktop/projects/YOGS/src;D:/Desktop/projects/segment_gaussian/.runtime/test_tools;D:/Desktop/projects/segment_gaussian/.runtime/gsplat153_wheels"
F:/conda/envs/slam_gau/python.exe -m pytest --basetemp=.test_work/run -q

# Re-run Jar 4,096-Gaussian pipeline from calibrated 26 frames + YOLO tri-masks
$env:PYTHONPATH = "D:/Desktop/projects/YOGS/src;D:/Desktop/projects/segment_gaussian/.runtime/gsplat153_wheels"
F:/conda/envs/slam_gau/python.exe -m segment_gaussian pipeline --config configs/jar_object_4096.json
```

*(In a fresh environment installed via `pip install -e .[test]`, omit `.runtime/...` paths and use `$env:PYTHONPATH = "$pwd/src"`.)*

</details>

<details>
<summary><b>Repository Layout</b></summary>

```text
YOGS/
├── assets/
│   ├── jar_segmentation_pipeline.png # 4-step monocular capture -> 3DGS banner
│   ├── jar_3d_turntable.gif          # 360-degree 3D viewport orbit of upright jar_4096
│   ├── jar_3d_multiview_card.png     # 4 angles + top-3/4 + 4,096 Gaussian centers (XYZ+RGB)
│   ├── hero_showcase.png             # Jar + Red-can controlled ablations summary board
│   ├── 3d_projects/                  # Interactive SuperSplat archives (.ssproj)
│   ├── jar/                          # 512 / 4,096 / 16,384 PLYs, orbit GIFs, comparison JSON
│   └── redcan_ablations/             # 3DGS / 2DGS / Depth PLYs, coverage plot, ablation JSON
├── configs/                          # jar_object_512.json, jar_object_4096.json, jar_full_scene.json
├── data/                             # 26 calibrated Jar frames (640x480) + YOLO11n-seg tri-masks
├── docs/                             # PIPELINE.md, CALIBRATION.md, YOLO_FEATURES.md
├── metadata/                         # Calibrated USB intrinsics & distortion (RMS 0.274 px)
├── models/                           # yolo11n-seg.pt
├── scripts/                          # demo_summary.py, build_hero_figure.py, render_readme_visuals.py
├── src/segment_gaussian/             # Core reconstruction, 3DGS/2DGS renderers, SfM, tracking, tools
├── tests/                            # 307 unit & regression tests
├── INTERVIEW_PITCH.md                # Interview script, equations, resume bullets & Q&A prep
└── pyproject.toml
```

</details>
