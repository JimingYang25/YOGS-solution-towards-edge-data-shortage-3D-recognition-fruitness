"""Partition raw inputs before SfM; never reuse an all-view reconstruction."""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
from shutil import copyfile

from .io import new_output, read_json, sha256, write_json
from .pipeline import input_snapshot, load_pipeline_config
from .pipeline_data import image_paths, load_mask_manifest, resolve


def create_split(config_path, output, evaluation_names):
    config_path = Path(config_path).resolve()
    config = load_pipeline_config(config_path)
    if config.get("reconstruction_mode", "object") != "object":
        raise ValueError("This split command currently requires object mode")

    paths = image_paths(config["images"])
    names = {path.name for path in paths}
    requested = list(evaluation_names)
    evaluation = set(requested)
    if not evaluation or len(evaluation) != len(requested):
        raise ValueError("Evaluation names must be nonempty and unique")
    if evaluation - names:
        raise ValueError(f"Unknown evaluation images: {sorted(evaluation - names)}")
    if len(names - evaluation) < 3:
        raise ValueError("At least three training images must remain")

    output = Path(output).resolve()
    original_inputs = input_snapshot(config, config_path)
    if any(Path(path).is_relative_to(output) for path in original_inputs):
        raise ValueError("Split output must not contain existing source inputs")

    selection_path = Path(config["mask_manifest"])
    selection = load_mask_manifest(selection_path, config["images"])
    checkpoint = resolve(selection_path.parent, selection["checkpoint"])
    rows = {row["source_name"]: row for row in selection["frames"]}

    output = new_output(output)
    partitions = {}
    for label, selected_names in (
        ("train", names - evaluation),
        ("evaluation", evaluation),
    ):
        directory = output / label
        images = directory / "images"
        images.mkdir(parents=True)
        subset = deepcopy(selection)
        subset["checkpoint"] = str(checkpoint)
        subset["frames"] = []

        for name in sorted(selected_names):
            source = Path(config["images"]) / name
            destination = images / name
            copyfile(source, destination)
            if sha256(destination) != original_inputs[str(source)]:
                raise ValueError(f"Copied RGB hash mismatch: {name}")

            row = deepcopy(rows[name])
            row["mask"] = str(resolve(selection_path.parent, row["mask"]))
            provenance = row.get("provenance", {})
            if "raw_mask" in provenance:
                provenance["raw_mask"] = str(
                    resolve(selection_path.parent, provenance["raw_mask"])
                )
            subset["frames"].append(row)

        manifest = directory / "masks.json"
        write_json(manifest, subset)
        load_mask_manifest(manifest, images)
        partitions[label] = {
            "names": sorted(selected_names),
            "images": str(images),
            "mask_manifest": str(manifest),
        }

    training = deepcopy(config)
    training["images"] = partitions["train"]["images"]
    training["mask_manifest"] = partitions["train"]["mask_manifest"]
    training["output"] = str(output.parent / "train_run")
    preparation = training.get("preparation", {})
    if "policy_overrides" in preparation:
        preparation["policy_overrides"] = {
            name: policy
            for name, policy in preparation["policy_overrides"].items()
            if name not in evaluation
        }

    training_config = output / "train.json"
    write_json(training_config, training)
    load_pipeline_config(training_config)

    if input_snapshot(config, config_path) != original_inputs:
        raise ValueError("Source inputs changed while creating the split")

    generated_paths = sorted(path for path in output.rglob("*") if path.is_file())
    report = {
        "schema_version": 1,
        "purpose": "Development partition; not an untouched final test",
        "protocol": (
            "Build SfM, seeds, colors and normalization from training images only. "
            "Localize evaluation images against the frozen training map later. "
            "Do not run evaluation SfM or add evaluation tracks to training."
        ),
        "source_config": str(config_path),
        "source_inputs_sha256": original_inputs,
        "partitions": partitions,
        "training_config": str(training_config),
        "generated_sha256": {
            str(path.relative_to(output)): sha256(path)
            for path in generated_paths
        },
    }
    write_json(output / "split.json", report)
    print(f"Training images: {len(partitions['train']['names'])}")
    print(f"Evaluation images: {len(partitions['evaluation']['names'])}")
    print(f"Split saved: {output / 'split.json'}")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evaluation", nargs="+", required=True)
    args = parser.parse_args()
    create_split(args.config, args.output, args.evaluation)


if __name__ == "__main__":
    main()