# YOGS Interview Preparation Sheet

Use this guide before and during tomorrow's interview to present `YOGS` smoothly in **30 seconds**, **3 minutes**, or a **15-minute technical deep dive**.

---

## 1. 30-Second Elevator Pitch

> "I built **YOGS**, an end-to-end calibrated monocular **object-centric 3D & 2D Gaussian Splatting** system (`PyTorch`, `OpenCV`, `COLMAP`, `ORB-SLAM3`, `YOLO11n-seg`). Rather than calling `gsplat` as a black box, I decoupled **full-RGB camera pose tracking** from **tri-region semantic supervision**, implemented both **bounded-memory tiled 3DGS (`~102 MB` peak VRAM at 4,096 Gaussians)** and **perspective 2DGS surface disks** from scratch in pure PyTorch, and ran strict frozen-pose ablations showing 2DGS + an aligned Depth Anything V2 prior lifts reserved PSNR (`23.65 → 24.54 dB`) and cuts contour opacity leakage (`19.88% → 16.18%`)."

---

## 2. 3-Minute Structured Walkthrough

1. **Problem Statement (30s):** Naive segmented 3DGS fails in robotics for two reasons: (a) masking out backgrounds breaks SfM/SLAM feature tracking, and (b) binary masks cause edge floaters when boundaries have parallax/motion blur.
2. **System Architecture (60s):** Show [`assets/hero_showcase.png`](assets/hero_showcase.png). Explain full-RGB COLMAP/ORB-SLAM3 (`0.274 px` calibration RMS, `9.4–10.3 ms` ORB-SLAM3 worker guidance) + YOLO tri-mask (`8 px` eroded FG / `+16 px` ignored unknown band / BG) + separated dense-tracking vs. `109.8°` farthest-point view sampling.
3. **Custom Differentiable Renderers (60s):** Walk through [`tiled_renderer.py`](src/segment_gaussian/tiled_renderer.py) (recomputed backward saving `~102 MB` peak VRAM) and [`surfel_renderer.py`](src/segment_gaussian/surfel_renderer.py) (ray–disk homography + depth distortion).
4. **Ablations & Engineering Rigor (30s):** Walk through the controlled Jar (`21.18 → 24.83 dB`) and Red-Can (`3DGS → 2DGS → +Depth`) tables, honestly stating why degree-0 specular lid floaters kept `clean_object_accepted = false`.

---

## 3. Whiteboard Equations (Keep Unsimplified)

### A. 3DGS Screen-Space Projection & Conservative Tile Bound (`tiled_renderer.py`)
Given world-to-camera pose $(R, t)$, Gaussian mean $\mu_w \in \mathbb{R}^3$, quaternion-derived rotation $R_g \in SO(3)$, scale vector $s = \exp(\text{log\_scales})$, and camera intrinsics $K$:
$$\mu_c = R\mu_w + t, \qquad \Sigma_{2\text{D}} = J \left( R \, (R_g \operatorname{diag}(s^2) R_g^\top) \, R^\top \right) J^\top + 0.3 I_2$$
- $\mu_c = (x_c, y_c, z_c)^\top$: camera-frame Gaussian center ($z_c$ clamped $\ge 0.01$).
- $J \in \mathbb{R}^{2 \times 3}$: first-order Jacobian of pinhole projection $(f_x x_c / z_c + c_x,\; f_y y_c / z_c + c_y)^\top$ wrt $\mu_c$.
- $\Sigma_{2\text{D}}$: regularized $2\times 2$ screen-space covariance (`0.3 I_2` low-pass prevents subpixel aliasing).
- **Why exact cutoff works:** alpha falls below $1/255$ beyond Mahalanobis radius $q \le 2\ln(255 \alpha_i)$, bounding each primitive's exact AABB across `32×32` screen tiles.

### B. 2DGS Ray–Disk Homography & Distortion (`surfel_renderer.py`)
For disk tangent vectors $T_u, T_v \in \mathbb{R}^3$, local coordinates $(u, v)$ satisfy camera ray intersection via homogeneous $3\times 3$ transform $H = [K T_u,\; K T_v,\; K \mu_c]$:
$$h_u = x h_3^\top - h_1^\top, \qquad h_v = y h_3^\top - h_2^\top, \qquad c = h_u \times h_v, \qquad (u, v) = \left(\frac{c_1}{c_3},\; \frac{c_2}{c_3}\right)$$
And depth-distortion loss uses **shifted normalized inverse-depth** $m_i = \frac{z_{\text{far}}}{z_{\text{far}}-z_{\text{near}}}\!\left(1 - \frac{z_{\text{near}}}{z_i}\right) - m_0$:
$$\mathcal{L}_{\text{dist}} = 2 \sum_{i} w_i \left( m_i^2 P(w)_i + P(w m^2)_i - 2 m_i P(w m)_i \right), \quad P(a)_i = \sum_{j < i} a_j$$
- Subtracting $m_0$ makes $\mathcal{L}_{\text{dist}}$ **translation-invariant** so `float32` prefix sums don't lose precision when all disks sit near $m \approx 1$.

---

## 4. High-Frequency Interview Q&A

1. **Q: Why implement custom PyTorch 3DGS/2DGS renderers instead of calling `gsplat` CUDA directly?**
   - *A:* Two reasons: full gradient transparency (inspecting every Jacobian/distortion term) and Windows portability without live CUDA JIT fragility. By recomputing forward passes inside `_RecomputeTiles` (`32×32` tiles) and `checkpoint(_batch)`, 4,096-Gaussian training uses only `~102 MB` (3DGS) / `~354 MB` (2DGS) peak VRAM. Once validated, swapping the inner loop to CUDA/Triton drops runtime `>10×`.
2. **Q: Why use YOLO11n-seg instead of SAM / Grounded-SAM?**
   - *A:* Real-time robotics perception budget. Online capture guidance already runs ORB-SLAM3 (`~10 ms`); pairing it with a `5.9 MB` YOLO11n-seg model keeps online perception practical. Plus, to protect geometry from imperfect YOLO boundaries, I added an eroded `8 px` FG + `+16 px` unknown contour margin rather than hard-supervising noisy pixels.
3. **Q: What were the hardest real bugs you debugged?**
   - **(1) Cross-TU Eigen `-march=native` ABI mismatch (`orbslam3_baseline`):** Compiling ORB-SLAM3 core with `-march=native` while building our C++ driver without it silently shifted Eigen alignment and corrupted reading `Map` generation counters (`739/488` invalid runs). Matching flags eliminated it cleanly.
   - **(2) COLMAP SQLite WAL Hash Drift (`sfm.py`):** Normal read-only SQLite access touched WAL sidecar files after pipeline exit and broke `--resume` SHA-256 checks. Fixed via `mode=ro&immutable=1` + `contextlib.closing`.
   - **(3) ORB Descriptor Orientation Bug (`frontend_geometry.py`):** OpenCV LK-tracked points passed `KeyPoint(angle=-1)` to ORB compute, collapsing descriptor matches to `3/100` within Hamming-50. Recomputing shared discrete radius-15 centroid orientation restored **`100/100`** exact native octave-0 matches.
4. **Q: Why did `clean_object_accepted` remain `false` even after 2DGS + Depth Anything V2?**
   - *A:* Three physical bottlenecks we explicitly measured: (a) degree-0 RGB cannot model specular highlights on the metal Red-Can lid, so optimizer creates bright floaters; (b) `109.8°` single-side capture lacks back/top overlap; (c) unknown contour ring leaves exterior opacity under-constrained (`16.18%` outside `YOLO+8px`). Next clean ablation is SH degree 1–2 + explicit exterior-opacity supervision.
5. **Q: Notice your `jar` baseline didn't have held-out evaluation—why?**
   - *A:* `jar` established our calibrated pipeline (`26` views, `21.18 → 24.83 dB`, `26/26` views improved), and I intentionally did **not** overclaim generalization from training views. That is exactly why I built the `redcan` benchmark (`189` Map-0 poses → `8` train / `2` reserved views) and disclosed that all-RGB SfM makes reserved evaluation conditional.
6. **Q: What happens when foreground segmentation removes background features needed for pose tracking?**
   - *A:* We decoupled them: SfM/ORB-SLAM3 always runs on **full unmasked RGB** so tabletop/room landmarks lock camera extrinsics (`1.245 px` median reproj), while YOLO masks only filter 3D object seed points and photometric/alpha losses.
7. **Q: What does SHA-256 pipeline verification buy you in a production setting?**
   - *A:* Prevents silent metric invalidation (`--resume` verifies input RGB, calibration `K/D`, SQLite DB, and checkpoint digests before trusting cached stages).
8. **Q: How does this connect to your robotics / tactile research?**
   - *A:* It forms the object-centric visual reconstruction & pose-guidance backbone: calibrated capture + real-time semantic masking + compact `.ply` Gaussian assets (`0.27 MB` per object) suitable for robotic manipulation and visual-tactile SLAM.

---

## 5. Resume Bullets (Copy-Ready)

### English
> **YOGS — Calibrated Object-Centric 3D/2D Gaussian Reconstruction (`PyTorch`, `OpenCV`, `COLMAP`, `ORB-SLAM3`)**
> - Built a modular monocular object reconstruction pipeline decoupling full-RGB pose tracking (USB calibration `0.274 px` RMS; headless ORB-SLAM3 WSL worker at `9.4–10.3 ms` median latency) from YOLO11n-seg tri-region (`FG / +16px Unknown / BG`) supervision, isolating clean `4,096`-Gaussian `.ply` assets (`0.27 MB`, `21.18 → 24.83 dB` training FG PSNR across 26/26 views).
> - Implemented bounded-memory tiled 3DGS (`32×32` ellipse culling + recomputed backward, `~102 MB` peak VRAM) and perspective 2DGS surfels (ray–disk homography, PCA initialization, translation-invariant distortion moments) from scratch in pure PyTorch.
> - Conducted frozen-pose/seed ablations (`109.8°` farthest-point view sampling, `8` train / `2` reserved views): 2DGS improved reserved PSNR over 3DGS (`23.65 → 24.54 dB`, `-5.9%` L1), and an aligned Depth Anything V2 prior cut exterior opacity leakage (`19.88% → 16.18%`) and raised Alpha-IoU (`0.715 → 0.749`).
> - Enforced SHA-256 stage verification and `307` automated tests; diagnosed cross-TU Eigen `-march=native` ABI misalignment, SQLite WAL hash mutation, and ORB centroid-orientation descriptor bugs (`3/100 → 100/100` matches).

### 中文
> **YOGS —— 面向标定单目相机与目标分割的 3D/2D 高斯重建系统（PyTorch / OpenCV / COLMAP / ORB-SLAM3）**
> - 设计端到端物体级单目重建流水线：将全图 RGB 位姿追踪（单目标定 RMS `0.274 px`；无头 ORB-SLAM3 WSL 异步引导中位延迟 `9.4–10.3 ms`）与 YOLO11n-seg 三区掩膜监督（前景 / `+16px` 未知带 / 背景）解耦，26 视角 Jar 目标 PSNR 由 `21.18 dB` 提升至 `24.83 dB`（仅 `0.27 MB`）。
> - 基于纯 PyTorch 从零实现内存受控分块 3DGS（`32×32` 椭圆裁剪 + 反向重计算，4,096 高斯显存峰值仅 `~102 MB`）及透视 2DGS 面元光栅化器（射线-圆盘单应求交、局部 PCA 法向初始化、平移不变深度畸变正则）。
> - 在冻结位姿与最远点 `109.8°` 视角下完成受控消融：2DGS 留出视角 PSNR 较 3DGS 提升 `23.65 → 24.54 dB`（L1 `-5.9%`）；结合对齐的 Depth Anything V2 相对深度先验后，轮廓外透明度泄漏由 `19.88%` 降至 `16.18%`，Alpha-IoU 提升至 `0.749`。
> - 通过 SHA-256 阶段校验与 `307` 项自动化测试保障可复现性，独立定位并修复 ORB-SLAM3 `-march=native` ABI 对齐异常、SQLite WAL 哈希漂移与 ORB 关键点方向角失配（匹配率 `3/100 → 100/100`）。

---

## 6. Live Demo Checklist for Tomorrow

1. Open [`assets/hero_showcase.png`](assets/hero_showcase.png) + the 3 GIFs in [`assets/jar/`](assets/jar) side by side.
2. Run in terminal (~15s):
   ```powershell
   cd D:/Desktop/projects/YOGS
   $env:PYTHONPATH = "D:/Desktop/projects/YOGS/src;D:/Desktop/projects/segment_gaussian/.runtime/gsplat153_wheels"
   F:/conda/envs/slam_gau/python.exe scripts/demo_summary.py
   ```
3. Point interviewers directly to the readable pure-PyTorch kernels:
   - 3DGS tiled forward/recomputed backward: [`src/segment_gaussian/tiled_renderer.py`](src/segment_gaussian/tiled_renderer.py)
   - 2DGS ray-disk homography + distortion: [`src/segment_gaussian/surfel_renderer.py`](src/segment_gaussian/surfel_renderer.py)
   - Tracked descriptor orientation fix: [`src/segment_gaussian/frontend_geometry.py`](src/segment_gaussian/frontend_geometry.py)
