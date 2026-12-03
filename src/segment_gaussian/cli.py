"""Stage-by-stage commands. No training or image downloads happen on import."""
from __future__ import annotations

import argparse
from pathlib import Path


def build_parser():
    parser = argparse.ArgumentParser(description="Offline segmented-object Gaussian reconstruction")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Align full RGB and object/validity masks on a pinhole grid")
    prepare.add_argument("--images", type=Path, required=True)
    prepare.add_argument("--masks", type=Path, required=True)
    prepare.add_argument("--calibration", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--validity", type=Path, help="Optional 0/255 masks: occluders/unknown pixels = 0")
    prepare.add_argument("--boundary", type=int, default=2, help="Uncertain segmentation boundary width in pixels")
    sfm = commands.add_parser("sfm", help="Full-image CPU COLMAP poses and mask-consistent object seeds")
    sfm.add_argument("--prepared", type=Path, required=True)
    sfm.add_argument("--output", type=Path, required=True)
    sfm.add_argument("--min-registered-fraction", type=float, default=0.7)
    sfm.add_argument("--min-object-seeds", type=int, default=32)
    sfm.add_argument("--threads", type=int, default=8)
    train = commands.add_parser("train", help="Optimize object Gaussians using fixed offline SfM poses")
    train.add_argument("--scene", type=Path, required=True)
    train.add_argument("--config", type=Path)
    train.add_argument("--iterations", type=int, help="Optional short trial override")
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--renderer", choices=("gsplat", "torch_reference", "torch_tiled"), default="gsplat")
    inspect = commands.add_parser("inspect", help="Render every training camera and compare checkpoint to initial seeds")
    inspect.add_argument("--scene", type=Path, required=True)
    inspect.add_argument("--checkpoint", type=Path, required=True)
    inspect.add_argument("--output", type=Path, required=True)
    inspect.add_argument("--renderer", choices=("gsplat", "torch_reference", "torch_tiled"), default="torch_reference")
    inspect.add_argument("--interpolation-frames", type=int, default=16)
    pipeline = commands.add_parser("pipeline", help="Run a reusable JSON-configured reconstruction")
    pipeline.add_argument("--config", type=Path, required=True)
    pipeline.add_argument("--through", choices=("prepare", "sfm", "train", "inspect", "validate"), default="validate")
    pipeline.add_argument("--resume", action="store_true", help="Verify and skip completed stages; never resume partial optimization")
    render = commands.add_parser("render", help="Render a checkpoint at a registered or supplied camera pose")
    render.add_argument("--checkpoint", type=Path, required=True)
    render.add_argument("--scene", type=Path, required=True)
    render.add_argument("--output", type=Path, required=True)
    render.add_argument("--camera-index", type=int, default=0)
    render.add_argument("--renderer", choices=("gsplat", "torch_reference", "torch_tiled"), default="gsplat")
    render.add_argument("--pose", type=Path, help="JSON world_to_camera, normalized coordinates; use selected camera's K")
    compare = commands.add_parser("compare", help="Compare all-view inspection results on an identical scene")
    compare.add_argument("--scene", type=Path, required=True)
    compare.add_argument("--baseline", type=Path, required=True)
    compare.add_argument("--candidate", type=Path, required=True)
    compare.add_argument("--output", type=Path, required=True)
    validate = commands.add_parser("validate", help="Verify a scene, trained checkpoint, PLY and all-view inspection")
    validate.add_argument("--scene", type=Path, required=True)
    validate.add_argument("--training", type=Path, required=True)
    validate.add_argument("--inspection", type=Path, required=True)
    validate.add_argument("--output", type=Path, required=True)
    validate.add_argument("--source-images", type=Path)
    validate.add_argument("--source-masks", type=Path)
    validate.add_argument("--source-validity", type=Path)
    doctor = commands.add_parser("doctor", help="Verify pinned APIs and run a tiny CUDA forward/backward test")
    doctor.add_argument("--cpu-only", action="store_true", help="Check imports/APIs only, NOT the CUDA renderer")
    return parser


def doctor(cpu_only=False):
    import importlib.metadata
    import shutil
    import sys
    import pycolmap
    import torch

    for name in ("torch", "pycolmap", "gsplat", "opencv-python"):
        print(f"{name}: {importlib.metadata.version(name)}")
    if pycolmap.__version__ != "3.12.6" or importlib.metadata.version("gsplat") != "1.5.3":
        raise RuntimeError("Use the pinned pycolmap/gsplat versions from pyproject.toml")
    options = pycolmap.IncrementalPipelineOptions()
    options.mapper.abs_pose_refine_focal_length = False
    options.ba_refine_principal_point = False
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"nvcc: {shutil.which('nvcc')}; cl: {shutil.which('cl')}; ninja: {shutil.which('ninja')}")
    if cpu_only:
        print("PASS: CPU API/import checks only. CUDA compilation and reconstruction remain UNTESTED.")
        return
    if sys.platform == "win32" and any(not shutil.which(tool) for tool in ("nvcc", "cl", "ninja")):
        raise RuntimeError("Open Developer PowerShell for VS 2022 with C++ tools and CUDA 12.8; "
                           "add this environment's Scripts directory to PATH so ninja.exe is visible")
    from .renderer import cuda_smoke_test
    cuda_smoke_test()


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            from .dataset import prepare
            prepare(args.images, args.masks, args.calibration, args.output, args.boundary, args.validity)
        elif args.command == "sfm":
            from .sfm import run_sfm
            run_sfm(args.prepared, args.output, args.min_registered_fraction, args.min_object_seeds, args.threads)
        elif args.command == "train":
            from .config import TrainConfig
            from .training import train
            config = TrainConfig.load(args.config)
            if args.iterations is not None:
                config.iterations = args.iterations
            from .renderer import get_renderer
            train(args.scene, args.output, config.validate(), renderer=get_renderer(args.renderer))
        elif args.command == "pipeline":
            from .pipeline import run_pipeline
            run_pipeline(args.config, args.through, args.resume)
        elif args.command == "inspect":
            from .inspection import inspect_scene
            inspect_scene(args.scene, args.checkpoint, args.output, args.interpolation_frames, args.renderer)
        elif args.command == "render":
            from .training import render_saved
            if args.camera_index < 0:
                raise ValueError("camera-index must be nonnegative")
            from .renderer import get_renderer
            render_saved(args.checkpoint, args.scene, args.output, args.camera_index, args.pose,
                         renderer=get_renderer(args.renderer))
        elif args.command == "compare":
            from .comparison import compare_reconstructions
            compare_reconstructions(args.scene, args.baseline, args.candidate, args.output)
        elif args.command == "validate":
            from .validation import validate_reconstruction
            from .io import write_json, sha256
            if args.output.exists():
                raise ValueError(f"Validation output already exists: {args.output}")
            result = validate_reconstruction(args.scene, args.training, args.inspection,
                args.source_images, args.source_masks, args.source_validity)
            result.update({"scene_sha256": sha256(args.scene),
                "checkpoint_sha256": sha256(args.training / "final.pt"),
                "package_code_sha256": {path.name: sha256(path) for path in Path(__file__).parent.glob("*.py")}})
            write_json(args.output, result)
            print(f"Validated reconstruction: {args.output}")
        elif args.command == "doctor":
            doctor(args.cpu_only)
    except (OSError, ValueError, RuntimeError, ImportError, IndexError, KeyError) as error:
        parser.exit(2, f"\nERROR: {error}\nNo fallback model was fabricated. Fix the issue and use a new output folder if needed.\n")
