"""Configurable offline reconstruction with immutable inputs and completed-stage resume."""
from __future__ import annotations

import json
from pathlib import Path

from .config import TrainConfig
from .io import new_output, read_json, sha256, write_json
from .pipeline_data import image_paths, load_mask_manifest, prepare_dataset, resolve

STAGES = ("prepare", "sfm", "train", "inspect", "validate")


def load_pipeline_config(path):
    path = Path(path).resolve()
    config = read_json(path)
    allowed = {"schema_version", "reconstruction_mode", "images", "mask_manifest", "calibration", "output", "preparation", "sfm", "training", "inspection"}
    if set(config) - allowed or config.get("schema_version") != 1:
        raise ValueError("Unknown pipeline keys or unsupported schema_version")
    mode = config.get("reconstruction_mode", "object")
    if mode not in ("object", "full_scene"):
        raise ValueError("reconstruction_mode must be object or full_scene")
    if mode == "full_scene" and ("mask_manifest" in config or config.get("preparation")):
        raise ValueError("full_scene accepts no mask_manifest or object preparation policies")
    keys = ("images", "calibration", "output") + (("mask_manifest",) if mode == "object" else ())
    for key in keys:
        config[key] = str(resolve(path.parent, config[key]))
    training = config["training"]
    if set(training) != {"renderer", "config"}:
        raise ValueError("training requires renderer and config")
    from .renderer import get_renderer
    backend = get_renderer(training["renderer"])
    training["config"] = str(resolve(path.parent, training["config"]))
    train_config = TrainConfig.load(training["config"])
    maximum = getattr(backend, "max_gaussians", None)
    if maximum is not None and train_config.max_gaussians > maximum:
        raise ValueError(f"{training['renderer']} supports at most{maximum} Gaussians")
    allowed_sections = {
        "preparation": {"boundary_px", "unknown_policy", "policy_overrides"},
        "sfm": {"min_registered_fraction", "min_object_seeds", "threads", "settings", "registration_retry"},
        "inspection": {"interpolation_frames"}}
    for section, keys in allowed_sections.items():
        if set(config.get(section, {})) - keys:
            raise ValueError(f"Unknown {section} settings")
    count = len(image_paths(config["images"]))
    if count < 3 or train_config.iterations < count:
        raise ValueError("Need at least3 images and enough iterations to train every view")
    if mode == "object":
        load_mask_manifest(config["mask_manifest"], config["images"])
    return config


def input_snapshot(config, config_path):
    paths = [Path(config_path).resolve(), Path(config["calibration"]), Path(config["training"]["config"])]
    paths += image_paths(config["images"])
    if config.get("reconstruction_mode", "object") == "object":
        selection_path = Path(config["mask_manifest"])
        selection = read_json(selection_path)
        paths += [selection_path, resolve(selection_path.parent, selection["checkpoint"])]
        paths += [resolve(selection_path.parent, frame["mask"]) for frame in selection["frames"]]
    return {str(path): sha256(path) for path in sorted(set(paths))}


def artifact_snapshot(path):
    path = Path(path)
    files = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    return {str(p.relative_to(path) if path.is_dir() else p.name): sha256(p) for p in files}


def run_pipeline(config_path, through="validate", resume=False):
    """Resume completed immutable stages only; partial optimizer state is never resumed."""
    if through not in STAGES:
        raise ValueError(f"Unknown stage: {through}")
    config_path = Path(config_path).resolve()
    config = load_pipeline_config(config_path)
    output = Path(config["output"])
    inputs = input_snapshot(config, config_path)
    if any(Path(path).is_relative_to(output) for path in inputs):
        raise ValueError("Inputs must not be stored inside the new run directory")
    state_path = output / "pipeline_state.json"
    if resume:
        state = read_json(state_path)
        if state["inputs"] != inputs or state["resolved_config"] != config:
            raise ValueError("Pipeline inputs/configuration changed; use a new output directory")
    else:
        new_output(output)
        state = {"schema_version": 1, "config_source": str(config_path), "resolved_config": config,
                 "inputs": inputs, "stages": {}, "completed": False}
        write_json(state_path, state)
    targets = {"prepare": output / "dataset", "sfm": output / "sfm", "train": output / "training",
               "inspect": output / "inspection", "validate": output / "validation.json"}
    for stage in STAGES[:STAGES.index(through)+1]:
        target = targets[stage]
        if stage in state["stages"]:
            if state["stages"][stage]["sha256"] != artifact_snapshot(target):
                raise ValueError(f"Completed {stage} artifacts changed; refusing stale resume")
            print(f"Verified completed stage: {stage}", flush=True)
            continue
        if target.exists():
            raise ValueError(f"Incomplete {stage} output exists; preserve it and choose a new run directory")
        print(f"Starting pipeline stage: {stage}", flush=True)
        if stage == "prepare":
            if config.get("reconstruction_mode", "object") == "full_scene":
                from .pipeline_data import prepare_full_scene
                prepare_full_scene(config["images"], config["calibration"], target)
            else:
                prepare_dataset(config["images"], config["mask_manifest"], config["calibration"], target,
                                **config.get("preparation", {}))
        elif stage == "sfm":
            from .sfm import run_sfm
            sfm = config.get("sfm", {}).copy()
            minimum = sfm.pop("min_object_seeds", 32)
            scene_path = run_sfm(output / "dataset/prepared", target, min_seeds=minimum, **sfm)
            scene = read_json(scene_path)
            manifest = read_json(output / "dataset/prepared/manifest.json")
            scene.update({key: manifest[key] for key in ("experimental_only", "approved_for_reconstruction", "segmentation_backend")})
            scene["source_calibration_sha256"] = manifest["source_calibration_sha256"]
            if "reconstruction_mode" in manifest:
                scene["reconstruction_mode"] = manifest["reconstruction_mode"]
            write_json(scene_path, scene)
            from .validation import inspect_seed_projections
            inspect_seed_projections(scene_path, target / "seed_diagnostics")
        elif stage == "train":
            from .renderer import get_renderer
            from .training import train
            train(output / "sfm/scene.json", target, TrainConfig.load(config["training"]["config"]),
                  renderer=get_renderer(config["training"]["renderer"]))
        elif stage == "inspect":
            from .inspection import inspect_scene
            inspect_scene(output / "sfm/scene.json", output / "training/final.pt", target,
                          renderer=config["training"]["renderer"], **config.get("inspection", {}))
        else:
            from .validation import validate_reconstruction
            report = validate_reconstruction(output / "sfm/scene.json", output / "training",
                                             output / "inspection", source_directory=config["images"],
                                             mask_directory=output / "dataset/selected_masks",
                                             validity_directory=output / "dataset/validity")
            report["pipeline_inputs"] = inputs
            report["package_sha256"] = {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
            write_json(target, report)
        # Verify immutable sources again after potentially long-running work.
        if input_snapshot(config, config_path) != inputs:
            raise ValueError("Input changed during reconstruction; no stage completion recorded")
        state["stages"][stage] = {"output": str(target), "sha256": artifact_snapshot(target)}
        state["completed"] = stage == "validate"
        write_json(state_path, state)
    print(f"Pipeline reached {through}: {output}", flush=True)
    return state
