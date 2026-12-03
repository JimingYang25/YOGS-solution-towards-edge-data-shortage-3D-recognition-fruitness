"""Score a frozen checkpoint on localized development-evaluation cameras."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .inspection import color_image, title
from .io import local_path, new_output, read_json, sha256, write_image, write_json
from .model import GaussianCloud
from .pipeline import artifact_snapshot
from .renderer import get_renderer
from .training import load_training_views
from .validation import require


def partition_status(split, training, evaluation, localization):
    train_names = set(split["partitions"]["train"]["names"])
    evaluation_names = set(split["partitions"]["evaluation"]["names"])
    require(
        train_names and evaluation_names
        and train_names.isdisjoint(evaluation_names),
        "Training/evaluation partitions overlap or are empty",
    )

    training_names = [camera["name"] for camera in training["cameras"]]
    require(
        len(training_names) == len(train_names)
        and set(training_names) == train_names,
        "Training cameras differ from the declared partition",
    )

    results = localization["results"]
    require(
        len(results) == len(evaluation_names)
        and {row["name"] for row in results} == evaluation_names,
        "Localization must report every evaluation frame exactly once",
    )
    require(
        all(row["status"] in {"localized", "failed"} for row in results),
        "Unknown localization status",
    )
    accepted = {
        row["name"] for row in results if row["status"] == "localized"
    }
    camera_names = [camera["name"] for camera in evaluation["cameras"]]
    require(
        len(camera_names) == len(accepted)
        and set(camera_names) == accepted,
        "Evaluation cameras disagree with accepted localization results",
    )
    require(
        training["normalization"] == evaluation["normalization"],
        "Evaluation normalization differs from the frozen training map",
    )
    require(
        training["source_calibration_sha256"]
        == evaluation["source_calibration_sha256"],
        "Training/evaluation calibration differs",
    )
    return sorted(accepted), sorted(evaluation_names - accepted)


def image_metrics(rgb, alpha, target, foreground, background):
    require(rgb.shape == target.shape, "Render/target shape mismatch")
    require(
        alpha.shape == rgb.shape[:2] + (1,),
        "Unexpected rendered opacity shape",
    )
    require(
        torch.isfinite(rgb).all() and torch.isfinite(alpha).all(),
        "Nonfinite render",
    )
    require(
        foreground.any() and not (foreground & background).any(),
        "Invalid evaluation supervision",
    )

    difference = rgb[foreground] - target[foreground]
    mse = difference.square().mean().clamp_min(1e-12)
    opacity = alpha.squeeze(-1)
    return {
        "foreground_pixels": int(foreground.sum()),
        "fg_l1": float(difference.abs().mean()),
        "fg_psnr_db": float(-10 * mse.log10()),
        "bg_alpha_mean": (
            float(opacity[background].mean()) if background.any() else None
        ),
    }


@torch.no_grad()
def evaluate(split_path, train_run, localization_directory, checkpoint, output):
    split_path = Path(split_path).resolve()
    train_run = Path(train_run).resolve()
    localization_directory = Path(localization_directory).resolve()
    checkpoint = Path(checkpoint).resolve()
    output = Path(output).resolve()

    for root in (train_run, localization_directory, split_path.parent):
        require(
            not output.is_relative_to(root)
            and not root.is_relative_to(output),
            "Evaluation output must be separate from its input directories",
        )

    scene_path = train_run / "sfm" / "scene.json"
    evaluation_path = localization_directory / "scene.json"
    localization_path = localization_directory / "localization_report.json"
    state_path = train_run / "pipeline_state.json"

    split = read_json(split_path)
    state = read_json(state_path)
    training = read_json(scene_path)
    evaluation = read_json(evaluation_path)
    localization = read_json(localization_path)
    scene_hash = sha256(scene_path)

    require(evaluation.get("evaluation_only"), "Not an evaluation scene")
    require(
        evaluation["training_scene_sha256"] == scene_hash
        and localization["training_scene_sha256"] == scene_hash
        and localization["training_map_unchanged"],
        "Localization does not reference the frozen training scene",
    )
    accepted, missing = partition_status(
        split, training, evaluation, localization
    )
    require(accepted, "No accepted evaluation cameras to score")

    frozen = {}

    def remember(path, expected=None):
        path = Path(path).resolve()
        digest = sha256(path)
        require(
            expected is None or digest == expected,
            f"Input changed: {path}",
        )
        frozen[str(path)] = digest

    for catalog in (split["source_inputs_sha256"], state["inputs"]):
        for name, digest in catalog.items():
            remember(name, digest)
    for name, digest in split["generated_sha256"].items():
        remember(split_path.parent / name, digest)

    for name in ("prepare", "sfm"):
        stage = state["stages"][name]
        root = Path(stage["output"])
        require(
            artifact_snapshot(root) == stage["sha256"],
            f"Stage artifacts changed: {name}",
        )
        for relative, digest in stage["sha256"].items():
            remember(root / relative, digest)

    for path in (
        split_path, state_path, scene_path, evaluation_path,
        localization_path, checkpoint, Path(__file__),
    ):
        remember(path)

    train_seeds = local_path(scene_path.parent, training["seeds"])
    evaluation_seeds = local_path(evaluation_path.parent, evaluation["seeds"])
    remember(evaluation_seeds, sha256(train_seeds))

    manifest_path = (
        evaluation_path.parent / evaluation["prepared_manifest"]
    ).resolve()
    manifest = read_json(manifest_path)
    require(
        {frame["name"] for frame in manifest["frames"]}
        == set(split["partitions"]["evaluation"]["names"]),
        "Prepared evaluation frames differ from the declared partition",
    )

    evaluation_data = {}
    for path in [manifest_path] + [
        local_path(manifest_path.parent, frame[key])
        for frame in manifest["frames"]
        for key in ("image", "foreground", "background", "valid")
    ]:
        remember(path)
        evaluation_data[str(path)] = frozen[str(path)]

    model, metadata = GaussianCloud.load(checkpoint)
    require(
        metadata["scene_sha256"] == scene_hash,
        "Checkpoint does not match the training scene",
    )
    for name, parameter in model.named_parameters():
        require(torch.isfinite(parameter).all(), f"Nonfinite parameter: {name}")

    _, views = load_training_views(
        evaluation_path, "cuda", minimum_views=1
    )
    renderer_name = "torch_tiled"
    render = get_renderer(renderer_name)
    new_output(output)

    scores, comparisons = [], []
    for view in sorted(views, key=lambda item: item["name"]):
        rgb, alpha, _ = render(
            model, view["T"], view["intrinsics"],
            view["width"], view["height"],
        )
        target = view["target"].to(rgb.device)
        foreground = view["foreground"].to(rgb.device)
        background = view["background"].to(rgb.device)

        metrics = image_metrics(
            rgb, alpha, target, foreground, background
        )
        scores.append({"name": view["name"], "status": "scored", **metrics})
        print(scores[-1], flush=True)

        stem = Path(view["name"]).stem
        write_image(output / f"{stem}_rgb.png", color_image(rgb))
        opacity_rgb = alpha.expand(-1, -1, 3)
        comparisons.append(np.hstack([
            title(
                color_image(target * foreground[..., None]),
                view["name"] + " reliable FG target",
            ),
            title(color_image(rgb), "Frozen model; EVALUATION camera"),
            title(color_image(opacity_rgb), "Rendered opacity"),
        ]))

    for name in ("prepare", "sfm"):
        stage = state["stages"][name]
        require(
            artifact_snapshot(Path(stage["output"])) == stage["sha256"],
            f"Frozen stage changed during evaluation: {name}",
        )
    for name, digest in frozen.items():
        require(sha256(Path(name)) == digest, f"Frozen input changed: {name}")

    failures = [
        {
            **row,
            "status": "localization_failed",
            "localization_status": row["status"],
        }
        for row in localization["results"] if row["name"] in missing
    ]
    report = {
        "schema_version": 1,
        "protocol": "Frozen checkpoint; localized development-evaluation views",
        "development_evaluation_only": True,
        "training_views_only": False,
        "optimization_performed": False,
        "renderer": renderer_name,
        "gaussian_count": len(model),
        "training_scene_sha256": scene_hash,
        "checkpoint_sha256": sha256(checkpoint),
        "evaluation_scene_sha256": sha256(evaluation_path),
        "localization_report_sha256": sha256(localization_path),
        "evaluation_code_sha256": sha256(Path(__file__)),
        "evaluation_data_sha256": evaluation_data,
        "localization_protocol": localization["protocol"],
        "planned_evaluation_count": len(accepted) + len(missing),
        "scored_count": len(scores),
        "localization_failed_count": len(missing),
        "coverage_complete": not missing,
        "quality_gate_assessed": False,
        "mean_fg_l1_on_scored_views": float(
            np.mean([row["fg_l1"] for row in scores])
        ),
        "mean_fg_psnr_db_on_scored_views": float(
            np.mean([row["fg_psnr_db"] for row in scores])
        ),
        "results": sorted(scores + failures, key=lambda row: row["name"]),
        "frozen_inputs_unchanged": True,
        "input_sha256": frozen,
        "limitations": [
            "Means include scored cameras only; localization failures are retained.",
            "Images are previously inspected development data, not a final test.",
            "Pose and mask errors can affect image metrics.",
        ],
    }
    write_image(output / "evaluation_comparison.png", np.vstack(comparisons))
    write_json(output / "evaluation_report.json", report)
    print(f"Scored: {len(scores)}/{len(accepted) + len(missing)}", flush=True)
    print("Mean evaluation FG L1:", report["mean_fg_l1_on_scored_views"])
    print("Frozen inputs and checkpoint: unchanged")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--train-run", type=Path, required=True)
    parser.add_argument("--localization", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluate(
        args.split, args.train_run, args.localization,
        args.checkpoint, args.output,
    )


if __name__ == "__main__":
    main()