# Reusable pipeline

Run commands from the project root after the PowerShell setup in [README](../README.md). All implementation lives in `src/segment_gaussian`; dataset-specific scripts are unnecessary.

## Configuration and stages

`configs/object.json` selects calibrated RGB, a YOLO selection manifest, preparation policies, SfM settings, a renderer and a training configuration. `configs/full_scene.json` selects `reconstruction_mode: full_scene`, with no segmentation manifest. Paths resolve relative to the configuration file.

For a new dataset, copy the appropriate configuration and change `images`, `calibration`, `output` and, for object mode, `mask_manifest`. Always choose a fresh output directory. Then run:

```powershell
& $python -m segment_gaussian pipeline --config ./configs/my_scene.json --through sfm
# Inspect OUTPUT/sfm/seed_diagnostics/seed_projection_sheet.png and sfm_report.json.
& $python -m segment_gaussian pipeline --config ./configs/my_scene.json --resume
```

The stages are `prepare`, `sfm`, `train`, `inspect`, `validate`. Output layout is `dataset/prepared`, `sfm`, `training`, `inspection`, `validation.json` and `pipeline_state.json`. Input and completed-stage hashes are checked on resume. Completed stages are skipped. Incomplete optimization cannot resume optimizer state.

Preparation undistorts original RGB and masks consistently and uses geometric principal points shifted by +0.5 pixels. Keep calibration JSON in OpenCV coordinates. SfM uses full RGB with fixed intrinsics. Its optional registration retry fixes existing cameras, aligns COLMAP's coordinate normalization back, and checks that existing poses remain unchanged. Registration and target-seed checks reject unsupported fragments before training.

## Train on existing geometry

The detailed object result reuses `outputs/jar/sfm/scene.json`; keep the baseline folder with it.

```powershell
& $python -m segment_gaussian train --scene ./outputs/jar/sfm/scene.json --config ./configs/training/tiled_4096.json --renderer torch_tiled --output ./outputs/my_new_run/training
& $python -m segment_gaussian inspect --scene ./outputs/jar/sfm/scene.json --checkpoint ./outputs/my_new_run/training/final.pt --renderer torch_tiled --output ./outputs/my_new_run/inspection
& $python -m segment_gaussian validate --scene ./outputs/jar/sfm/scene.json --training ./outputs/my_new_run/training --inspection ./outputs/my_new_run/inspection --output ./outputs/my_new_run/validation.json
& $python -m segment_gaussian compare --scene ./outputs/jar/sfm/scene.json --baseline ./outputs/jar/inspection --candidate ./outputs/my_new_run/inspection --output ./outputs/my_new_run/comparison
```

Inspection renders every registered camera and reports RGB/alpha metrics. Comparison requires the identical scene and pixel supervision. Validation checks finite parameters, PLY/checkpoint agreement, camera coverage and provenance. Full-scene background-alpha metrics are null because every valid pixel is supervised as scene content.

Training configurations can opt into `dssim_weight` in [0, 1]; the default 0 retains L1-only RGB supervision. RGB loss is `(1-w)*L1 + w*DSSIM`, with unchanged opacity and scale penalties. DSSIM is `(1-SSIM)/2` for RGB in [0, 1], using 11×11 Gaussian windows (sigma 1.5) entirely inside reliable foreground, without image padding. Windows touching unknown/background pixels are excluded; no complete window contributes zero DSSIM. New training logs include `rgb_dssim`, and checkpoints/reports record the objective and loss-code SHA. This is experimental supervision, not a demonstrated quality improvement.

## Renderer choices

- `torch_reference`: dense differentiable PyTorch implementation, limited to 512 Gaussians; retained as the mathematical reference.
- `torch_tiled`: same projection and depth compositing, 32×32 tiles and recomputed backward batches. Supports up to 16,384 Gaussians with substantially lower memory. First-order derivatives only; overlap affects cost.
- `gsplat`: optional compiled backend. Its CUDA extension has not passed this machine's build test. Do not substitute it silently or repeat stalled installation/build loops.

The saved PLYs use ordinary Gaussian fields and can be opened in a Gaussian splat viewer. They are not meshes. Scale remains arbitrary. View-independent RGB does not physically model jar reflections or refraction. Captured-camera and interpolated animations are not held-out tests or complete 360-degree coverage.

## General camera and YOLO utilities

Each utility is a package command with explicit dataset and destination arguments:

```powershell
& $python -m segment_gaussian.tools.capture --output ./data/usb_captures
& $python -m segment_gaussian.tools.calibrate --session ./data/usb_captures/SESSION --output ./metadata/new_calibration_review --columns 9 --rows 6
& $python -m segment_gaussian.tools.segment --images ./data/MY_SESSION/frames --output ./data/segmentation/MY_SESSION/candidates --model ./models/yolo11n-seg.pt --class-name cup
& $python -m segment_gaussian.tools.yolo_features cache --images ./data/MY_SESSION/frames --model ./models/yolo11n-seg.pt --output ./data/segmentation/MY_SESSION/cache
& $python -m segment_gaussian.tools.yolo_features associate --cache ./data/segmentation/MY_SESSION/cache --anchor frame_0001.png:0 --output ./data/segmentation/MY_SESSION/association
& $python -m segment_gaussian.tools.yolo_diagnostics --help
```

For a short guided scan with the measured USB calibration:

```powershell
& $python -m segment_gaussian.tools.capture --camera 0 --width 640 --height 480 --calibration ./metadata/calibration_usb_20261122_181008.json --model ./models/yolo11n-seg.pt --output ./data/usb_captures
```

Keep the object and textured background stationary, clear hands/people from its outline, and use steady bright lighting. Press **V before moving**, then move slowly through a small arc for about10–15seconds. Press **V** to stop recording and **Q/ESC** to close. Space/S saves a still. Without `--calibration`, the original raw recorder operates without guidance.

For the mesh-covered camera, add `--lock` to every capture, white-card calibration sessions included. After a 60-frame warm-up it freezes exposure, gain, white balance and focus, and turns backlight compensation off, so the mesh keeps the same darkness and blur from frame to frame. `--exposure`, `--gain`, `--wb-temperature` and `--focus` override the values the auto controls settled on. The settled, requested and read-back values are saved under `camera_controls` in `session.json`. If the driver ignores a setting, a warning names it; `--camera-dialog` opens the DirectShow settings dialog so you can set it by hand. Then remove the mesh with `segment_gaussian.tools.mesh_flatfield calibrate`/`correct`.

Calibrated guidance now defaults to ORB-SLAM3 in the existing private Ubuntu-24.04 WSL build. `--guidance-backend custom` selects the earlier frontend with YOLO person exclusion. Native tracking uses full distorted BGR with original OpenCV K/D; it does not use target segmentation or add0.5 to the principal point. One frame is active and at most one pending frame is retained; newer submissions replace pending work. The binary pipe preserves capture-frame IDs and host nanoseconds. Current full-image sharpness/clipping produces immediate lighting/motion advice; delayed geometry reports initialization, lost tracking or a candidate pose. Source frame, result age, native map ID/reset generation and map revision are shown. Results older than1second cannot produce a green cue; coordinate changes produce an amber separate-map cue. Native map and loop revision counters are notifications, not a coherent corrected historical pose graph: pose_history_valid and mapping_approved remain false. These thresholds and candidate poses do not establish identity, stationarity, overlap or accuracy.

Saved photos/video remain native raw BGR without preview text, resizing or undistortion. `session.json` records calibration, target-checkpoint, backend and source hashes. `guidance.jsonl` records processed capture-frame IDs, original host receipt times, current replay arrivals, completion times, processing costs, map/reset/revision metadata and candidate results. Join video by capture_frame_index, not AVI FPS. All raw video frames are saved independently of guidance sampling. `guidance_summary.json` accounts for submitted/processed/replaced/discarded work. Worker failures disable feedback while raw recording continues and are reported at shutdown. Startup, requests and native close have watchdog deadlines of60/5/7seconds; forced cleanup targets only the recorded native process group. The guidance thread discards pending work on close, joins for8seconds, then aborts native work and joins for5seconds if necessary. Physical acquisition contention and actual arrival-to-display latency still require a camera run; saved-stream result latency excludes that display path.

Object mode requires a schema-1 selection manifest with `backend: yolo`, checkpoint SHA, and exactly one source-name/source-SHA/mask-path/mask-SHA record per image. The current selection is under `data/segmentation/jar/manifest.json`; its selected and raw candidate masks are input data, independent of reconstruction outputs. Identity review does not imply production-quality boundaries. Frame 13's current mask misses the lid; its larger unknown region is intentional. Frame 16's pose/boundary consistency remains weaker.

## Keyframe admission

`segment_gaussian.keyframes` provides the stateful gate independently of the unfinished streaming frontend. It changes no offline training, masks, poses or retained results. `GateConfig` contains provisional camera-dependent defaults; decisions use protocol `keyframe_hard_gates_v1`.

Create one `KeyframeGate(reference_id, model_sha256, object_center_world=...)` per session/map coordinate system, using the frozen target profile ID and the SHA256 of the existing YOLO checkpoint. Call `consider(frame_id, timestamp_s, native_bgr, pose=PoseEvidence(...), target=YoloEvidence(...), pending_keyframes=...)` once per frame. Use increasing host-receipt seconds from the recording CSV, never nominal AVI FPS. Invalid inputs raise; missing evidence produces a rejection decision.

The checks are ordered hard requirements:

1. Full-image Laplacian variance at least 80 and clipped grayscale fraction at most 0.6 (gray <=5 or >=250). Both are provisional native-resolution thresholds, not verified exposure/blur classifiers.
2. No pending map correction; a verified static-scene pose with at least 30 PnP inliers, ratio at least 0.3, and reprojection p95 at most 3px. Bootstrap instead needs at least 50 inliers, 2 degrees of triangulation parallax and third-view verification. `static_scene_verified` must come from the geometric frontend's dynamic-outlier checks; high ORB/flow counts alone do not establish it.
3. At least 0.5 seconds since the last admitted tracking keyframe. Subsequent views need camera-center displacement / current median positive landmark depth >=0.03 plus either rotation-compensated triangulation parallax >=2 degrees or new-landmark fraction >=0.25. These novelty statistics must refer to the **last admitted tracking keyframe**, not the preceding video frame. A verified relocalization event can bypass novelty, but cannot bypass quality, pose, rate or queue checks. Pure roll cannot count as coverage.
4. Fewer than two pending keyframes. Queue rejection leaves the last admitted camera/time unchanged.
5. Object admission additionally requires current-frame YOLO evidence for the frozen reference and checkpoint, a mask SHA, unambiguous verified identity, verified multi-view target geometry, an unclipped target and at least 121 reliable pixels. Use `image_quality(native_bgr, reliable_yolo_mask)` to populate target sharpness/clipping: it excludes the mask boundary before computing Laplacian variance. This prevents a sharp background or mask edge from hiding a blurred target. The same provisional quality thresholds apply.
6. A supported stationary object center in the same map is required. After the first admitted object view, the camera-center-to-object ray must change by at least 5 degrees relative to the **last admitted object keyframe**. Center/depth values share arbitrary SfM units; scale cancels in the ratios and angles.

`Decision` contains separate `tracking_keyframe` / `object_keyframe` flags, reasons and measurements; `to_dict()` is JSON-serializable. An object rejection can retain a valid tracking keyframe. A tracking rejection admits neither. Object acceptance is observation eligibility, not production mask approval or permission to seed unsupported Gaussians.

The frontend/coordinator owns the evidence: obtain PnP statistics from real 2D–3D correspondences, verify static support and target geometry, hash the actual current mask/checkpoint, and retain exact RGB/pose/mask provenance. The gate validates evidence fields and identities, but does not recompute those upstream claims or read files to authenticate a supplied hash. The red-can clip has candidate geometric poses but no stationarity-verified mapping poses or target geometry; `review_video --flow` remains a 2D diagnostic and cannot populate trusted pose evidence.

The gate updates its admitted state immediately. Its single caller must reserve queue capacity and atomically enqueue the exact accepted frame; it is not a concurrent queue implementation. Record `dataclasses.asdict(gate.config)` once per session and each decision with its evidence/provenance. After global coordinate changes, construct a new gate from corrected map/object coordinates rather than mixing old centers with new poses. Recovering the same map coordinates does not require a reset. The user now authorizes autonomous tests and recorded-stream experiments. Recording replays remain diagnostic; no static-scene or object-mapping admission has been established.

## Diagnostic camera-pose frontend

`segment_gaussian.tools.replay_frontend` uses the saved native video and its host timestamp CSV. The existing YOLO checkpoint excludes person masks (confidence0.15, dilation radius10px); it does not select or approve the target. Full calibrated RGB supplies features. Undistort with original OpenCV K; geometric coordinates and principal point receive+0.5. Invalid remap borders are excluded.

`frontend.py` keeps one bounded ORB/LK/PnP map. Initialization requires an essential pair with at least50 supported points,2degree triangulation parallax,6/12 occupied cells and axis spans>=0.35. Dominant homographies are rejected. A third distinct frame must localize at least50 points; pending-second-view LK is tried before descriptor fallback, and the retained subset must still support both anchors. Initialization does not inherit the continuous-area tracking criterion. Before a pair is pending, an anchor with fewer than50features is replaced immediately: it cannot provide the required50correspondences. Usable anchors and pending third-view confirmation retain their original behavior.

After initialization, fixed-map PnP requires at least30 inliers, ratio>=0.3, p95 reprojection<=3px, axis spans>=0.35 and convex-hull area>=0.10 of image area. Cell count remains diagnostic. This explicit spatial-policy experiment avoids discontinuities at grid boundaries while rejecting narrow/collinear support; it is not a pose-accuracy guarantee. Low-quality frames still attempt tracking but cannot insert geometric keyframes.

Tracked descriptors use ORB's exact discrete radius15 centroid orientation at measured UV-0.5. `class_id` preserves measurement indices if ORB reorders or rejects keypoints. Current-image descriptors are measured at tracked pixels; nearby detector coordinates do not replace those observations. Exact equality against real native octave0 ORB descriptors is regression-tested.

Projection-guided matching uses an accepted or spatially rejected provisional transform,12px radius, Hamming<=50 and ratio0.75, then repeats complete PnP checks. Only reprojection-supported tracks reserve IDs/neighborhoods. Failed searches preserve original tentative tracks. After adjacent-frame failure, up to8 supported sharp reference images and retained-keyframe descriptors attempt recovery. A spatially rejected reference/descriptor proposal is also expanded using its actual measured UV/landmark pairs, then must pass complete PnP checks; bootstrap and calls without current-frame support retain their original behavior. Tentative 2D tracks cannot publish a pose or enter mapping. Visibility means frustum/exclusion support, not occlusion or stationarity proof; no disconnected map is silently joined.

Geometric keyframes require image-quality support,0.5s spacing, measured landmark support and capacity. Default insertion also requires baseline/depth>=0.03. Experimental `--allow-low-baseline-keyframes` removes only this observation-insertion baseline gate, allowing local BA before new triangulation is possible. Independent triangulation searches retained keyframes for baseline/depth>=0.03 and median parallax>=2degrees, then requires per-point positive depth,<=3px reprojection and>=2degree parallax. A keyframe may add zero new points and still invoke BA; a nearer reference with no valid triangulations does not block older references. A tested all-reference growth ablation increased map size without improving continuity and reduced accepted BA; it was reverted.

BA uses soft_l1 at1px, analytic camera/point derivatives, bounded accurate LSMR and at most30 evaluations. Default first2poses stay fixed; at most the last3 cameras and multiview points are optimized. Commit requires finite positive-depth results, nonincreasing original SSE, every observation<=3px and supported observations in every camera. In default fixed-anchor mode, a finite full step that violates these checks is halved at most8times, down to1/256; the selected step must pass the same checks. Reports record step_scale. No valid shortened step means rollback. Rejected corrections leave the independently verified keyframe/triangulation intact. Optional `--refine-second-anchor` releases camera1 while fixing camera0 and normalizing all poses/points to the initial baseline norm; replays08and17 showed no continuity benefit. Defaults remain fixed-anchor BA. The4000-point cap stops triangulation; the24-keyframe cap stops insertion and its BA. Redundancy culling and loop closure are not implemented.

Every frame calls the admission gate, but **static_scene_verified stays false**. Geometric consensus and person exclusion do not prove stationarity. Internal geometric keyframes are not gate-approved mapping keyframes. This command admits no target masks/Gaussian seeds and has no incremental Gaussian mapper or live USB viewer.

The following optional reproduction runs the full suite and creates a timestamped fresh replay using the measured replay13 configuration. The assistant is authorized to execute these checks autonomously; completed replays are already preserved and need not be repeated without a new hypothesis.

```powershell
cd D:/Desktop/projects/segment_gaussian
& {
    $ErrorActionPreference = 'Stop'
    $python = 'F:/conda/envs/slam_gau/python.exe'
    $tag = Get-Date -Format yyyyMMdd_HHmmss
    New-Item -ItemType Directory -Force -Path ./.test_work | Out-Null
    $env:PYTHONPATH = "$pwd/.runtime/test_tools;$pwd/src;$pwd/.runtime/gsplat153_wheels"
    $env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
    & $python -m pytest tests -q --basetemp "./.test_work/frontend_$tag"
    if ($LASTEXITCODE -ne 0) { throw 'Frontend checks failed; replay skipped.' }
    $capture = './data/usb_captures/session_20261123_141635_584619/videos'
    & $python -m segment_gaussian.tools.replay_frontend --video "$capture/video_001.avi" --timestamps "$capture/video_001.timestamps.csv" --calibration ./metadata/calibration_usb_20261122_181008.json --model ./models/yolo11n-seg.pt --allow-low-baseline-keyframes --output "./sessions/quality_dev_02/frontend_$tag"
    if ($LASTEXITCODE -ne 0) { throw 'Replay failed; inspect failure.json.' }
}
```

Inspect the report, tracking CSV, contact sheet and native pose overlays before changing thresholds or training on poses. `frames.jsonl` stores tracking-time candidate poses/gate reasons; `keyframes.json` stores final BA-adjusted keyframes; `landmarks.npz` stores confirmed map points, including subsequently triangulated points. `trajectory.png` uses arbitrary units and does not connect lost intervals. Reports fingerprint inputs/model/code and record BA/recovery/spatial policy. Outputs refuse overwrites; failed runs retain partial records and `failure.json`.

Latest bottle capture review: `sessions/quality_dev_03/REVIEW.md` records938frames/46.064s/20.341recorded FPS, but only9candidate poses at15–23,98points/3initialization keyframes/no later BA. First loss24 retains42PnP inliers but falls below required image coverage before the0.5s keyframe interval expires. No scheduling change has yet been tested. Inputs/models are unchanged; no target masks or training poses were approved.

Red-can replay18 combines bounded BA backtracking and prompt replacement of unusable bootstrap anchors:85/572candidate poses,227points/12keyframes/7accepted BA, intervals195–276 and278–280. It does not improve continuity over replay14. Median/p95 processing196.01/301.23ms, amortized5.60FPS. Its contact sheet and trajectory are byte-identical to the inspected replay16 outputs; input hashes and current code fingerprints match. Replay17 retested second-anchor refinement after the descriptor correction:86poses/203points/12keyframes/6accepted BA, without continuity improvement. Independent late-start diagnostics preserve all gates:222/272late frames fail image quality; correcting a zero-feature anchor still yields no initialized map, with at most43matches per attempted pair versus50required. These independent diagnostics cannot be concatenated into a common trajectory. Replay15 tested multi-reference triangulation:86candidate poses/445points/12keyframes/1accepted BA. It was rejected and reverted; its exact source and tests remain under source_snapshot. Retained baseline replay14:86/572candidate poses,259points/12keyframes/5accepted BA, the same segments195–276 and278–281 as replay13. Reference/descriptor proposal expansion added too few reliable matches to restore continuity. Replay13 median/p95 processing180.10/296.72ms, amortized5.81FPS versus recorded8.74FPS. These include CPU YOLO/BA, not live arrival-to-display latency. No ground-truth pose accuracy or complete-recording continuity is established. The target_candidates_01 diagnostic has three inspected can references but admits no additional sampled masks. Bounded same-model transforms in target_recovery_01 produce can-shaped final-view masks; native review identified boundary/fragment uncertainty, and no masks were admitted. See docs/PLAN.md for the experiment table and unmet product targets.

## Native ORB-SLAM3 baseline

`segment_gaussian.tools.orbslam3_baseline prepare` exports every decoded native BGR frame to lossless PNG, verifies original inputs and strictly increasing host timestamp CSV rows, and creates original-OpenCV-K/distortion settings. This backend performs its own undistortion: do not pass renderer geometric +0.5 coordinates or pre-undistorted RGB. `analyze --sequence ... --run ...` verifies prepared hashes, native completion, frame counts, timestamp alignment, native OK counts and rigid OK-state poses. It separates native map IDs and reset generations; it never fills failed states or silently joins maps. Fresh output directories are mandatory.

The real CPU monocular executable and private WSL build are documented in [the baseline review](../sessions/orbslam3_baseline_01/REVIEW.md). Corrected standalone bottle/red-can runs yield667/938and445/572native OK poses; matched full-RGB custom controls yield9/938and18/572. The [native worker integration](../sessions/native_stream_01/REVIEW.md) now processes both recordings through the actual capture worker at their host timing:938/938and572/572processed, no pending replacements, warm arrival-to-result p95 of14.47/12.86ms. New native OK counts755/436and4/3coordinate generations are separate asynchronous runs, not a controlled algorithm improvement. Capture now defaults to ORB-SLAM3. These timings exclude acquisition/display/YOLO/Gaussian work; tracking consensus is not pose ground truth. Corrected historical poses and mapping admission remain unavailable. Preserve core/driver Eigen compilation alignment and reset/revision provenance. The first standalone runs with incorrect generation metadata remain excluded.

## Experimental surface disks

`segment_gaussian.tools.train_surfels` trains perspective-oriented disks with two tangent scales, training-seed PCA orientation, depth distortion and normal consistency. It reuses the calibrated scene, original YOLO supervision, camera sampling and refinement budget. The current reference supports at most4,096disks. Geometry weights and activation timing are experimental; see the frozen [red-can comparison protocol](../sessions/redcan_2dgs_01/REVIEW.md). The existing 3DGS trainer remains the default pipeline.

`segment_gaussian.tools.inspect_surfels` renders training and reserved cameras without optimization against a fixed 3DGS checkpoint, reports foreground RGB and full-remap exterior opacity, and exports depth/normal diagnostics. Each depth patch requires every full-resolution pixel in a sampled source cell to pass mask, opacity and depth checks before either triangle is emitted. The patches are separate camera surfaces, without fusion or physical surface validation. The thin-disk Gaussian PLY is a viewer approximation. No relative-depth estimator is used in the original comparison.

For a fresh reproduction of the frozen conditional comparison:

```powershell
$env:PYTHONPATH = "$pwd/src;$pwd/.runtime/gsplat153_wheels"
$python = 'F:/conda/envs/slam_gau/python.exe'
$surfelRun = "./sessions/surfels_$(Get-Date -Format yyyyMMdd_HHmmss)"
& $python -m segment_gaussian.tools.train_surfels --scene ./sessions/redcan_wide_gs_01/train/sfm/scene.json --config ./configs/training/tiled_4096.json --output "$surfelRun/training"
if ($LASTEXITCODE -ne 0) { throw 'Surfel training failed; inspection skipped.' }
& $python -m segment_gaussian.tools.inspect_surfels --train-scene ./sessions/redcan_wide_gs_01/train/sfm/scene.json --evaluation-scene ./sessions/redcan_wide_gs_01/evaluation/scene.json --checkpoint "$surfelRun/training/final.pt" --baseline-checkpoint ./sessions/redcan_wide_gs_01/training/final.pt --calibration ./metadata/calibration_usb_20261122_181008.json --output "$surfelRun/inspection"
if ($LASTEXITCODE -ne 0) { throw 'Surfel inspection failed.' }
```

The frozen camera geometry uses all-RGB SfM, including reserved RGB, and the views were inspected during development. Reserved renders therefore measure conditional rendering quality, not an independent-SfM benchmark. Completed trials should be inspected before any new optimization.

Optional aligned relative depth is an isolated extension. `segment_gaussian.tools.prepare_depth_prior --scene <training-scene> --sparse <source-COLMAP-model> --source <pinned-Depth-Anything-V2-source> --weights <Small-weights> --output <fresh-directory>` infers full training RGB only and fits positive affine inverse depth against actual observed training seed tracks. Inspect its images and gates before use. No estimator output changes segmentation. `train_surfels --depth-prior <that-directory> --depth-weight .05` adds a confidence-weighted relative-Z SmoothL1 term after the distortion warmup; omitting the option preserves the baseline objective. Weights outside known foreground and on rejected maps must be zero. Glare, flip disagreement and distance are experimental uncertainty heuristics. See the [depth-prior protocol](../sessions/redcan_depth_prior_01/REVIEW.md) for pinned sources, frozen thresholds and current status. The inspector's fixed 3DGS reference is unchanged: compare `surfel` report rows against the earlier no-prior surfel report for the controlled depth ablation. No relative depth is metric truth or an independent surface validation.

## Tests

```powershell
$env:PYTHONPATH = "$pwd/.runtime/test_tools;$pwd/src;$pwd/.runtime/gsplat153_wheels"
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
& $python -m pytest tests -q --basetemp ./.test_work/tests
```

Latest full regression (2026-11-24): **307 passed in41.89s** under slam_gau. Optional depth checks cover robust inverse-depth alignment, invalid/reversed fits, supported-only gradients, scene binding, rejected maps and real trainer integration. New surface checks cover perspective intersections, analytic compositing, finite-difference/CUDA gradients, recomputed rendering, PCA initialization, depth normals, exterior opacity and full-resolution mesh-gap rejection. Two warnings come from the deliberate infinity rejection fixture. Coverage includes strict native protocol frame/time/types/rigid transforms, reused-map reset generations, revisions, bounded replacement/copying, timeout/cleanup reporting, native decoded-pixel and raw recorder preservation, host timing/calibration, SfM, pipeline provenance/resume, YOLO association, geometry/BA, frontend recovery and renderer gradients. Both complete native worker replays exited0, preserved every submitted frame, matched original CSV identities/hashes and left no native stream processes. These checks establish the tested integration contracts; physical USB/display latency, ground-truth accuracy, target approval and complete scanner behavior remain unverified. See `metadata/layout_migration.json` for retained PLY integrity evidence.
