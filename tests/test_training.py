"""Training-loop test renderer is CPU-only and is NOT the production rasterizer."""
import csv

import numpy as np
import pytest
import torch

from segment_gaussian.config import TrainConfig
from segment_gaussian.io import read_json, write_json
from segment_gaussian.model import GaussianCloud
from segment_gaussian.training import train


def differentiable_test_renderer(model, world_to_camera, K, width, height):
    # Small 2D Gaussian mixture solely for testing orchestration and gradients.
    means2d = (model.means[:, :2] * model.means.new_tensor([width, height]) / 2
               + model.means.new_tensor([width / 2, height / 2]))[None]
    if torch.is_grad_enabled():
        means2d.retain_grad()
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    pixels = torch.stack((x + 0.5, y + 0.5), -1).to(model.means)
    delta = pixels[None] - means2d[0, :, None, None]
    sigma = model.log_scales.exp().mean(-1) * width
    weights = torch.exp(-0.5 * (delta.square().sum(-1) / sigma[:, None, None].square()))
    weights = weights * model.opacity_logits.sigmoid()[:, None, None]
    density = weights.sum(0)
    alpha = 1 - torch.exp(-density)
    color = torch.einsum("nhw,nc->hwc", weights, model.color_logits.sigmoid())
    rgb = color / density.clamp_min(1e-8)[..., None] * alpha[..., None]
    return rgb, alpha[..., None], {"means2d": means2d}


@pytest.mark.parametrize("dssim_weight", [0.0, 0.2])
def test_three_iteration_training_writes_reloadable_artifacts(prepared_dataset, tmp_path, dssim_weight):
    from segment_gaussian.io import write_image

    sfm = tmp_path / "scene"
    sfm.mkdir()
    prepared = read_json(prepared_dataset)
    if dssim_weight:
        foreground = np.zeros((32, 40), dtype=np.uint8)
        foreground[2:-2, 2:-2] = 255
        for frame in prepared["frames"]:
            write_image(prepared_dataset.parent / frame["foreground"], foreground)
            write_image(prepared_dataset.parent / frame["background"], 255 - foreground)
    K = prepared["K"]
    cameras = [{"name": frame["name"], "width": 40, "height": 32,
                "world_to_camera": np.eye(4).tolist(), "K": K} for frame in prepared["frames"]]
    rng = np.random.default_rng(2)
    xyz = rng.uniform(-0.3, 0.3, (6, 3)).astype(np.float32)
    xyz[:, 2] += 2
    np.savez_compressed(sfm / "seeds.npz", xyz=xyz, rgb=np.full((6, 3), 0.6, np.float32))
    write_json(sfm / "scene.json", {"schema_version": 1,
               "prepared_manifest": "../prepared/manifest.json", "seeds": "seeds.npz",
               "normalization": {"center_in_colmap_world": [0, 0, 0], "scale_in_colmap_world": 1},
               "cameras": cameras})
    config = TrainConfig(iterations=3, initial_max_gaussians=6, max_gaussians=10,
                         refine_start=2, refine_stop=2, refine_every=2,
                         gradient_threshold=0, max_splits_per_refinement=2,
                         log_every=1, save_every=2, dssim_weight=dssim_weight)
    output = tmp_path / "train"
    report = train(sfm / "scene.json", output, config, device="cpu", renderer=differentiable_test_renderer)
    assert report["iterations"] == 3
    assert report["final_gaussians"] <= 10
    assert report["device"] == "cpu" and not report["online_slam"]
    for name in ("final.pt", "step_000002.pt", "object.ply", "preview_final.png",
                 "preview_final_alpha.png", "run_report.json", "training_view_metrics.json"):
        assert (output / name).is_file()
    model, metadata = GaussianCloud.load(output / "final.pt", device="cpu")
    assert len(model) == report["final_gaussians"] and metadata["iteration"] == 3
    metrics = read_json(output / "training_view_metrics.json")
    assert "not held-out" in metrics["protocol"]
    with (output / "training.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3
    assert report["objective"] == metadata["objective"]
    assert report["objective"]["dssim_weight"] == dssim_weight
    assert metadata["config"]["dssim_weight"] == dssim_weight
    assert all(np.isfinite(float(row["rgb_dssim"])) for row in rows)
    if dssim_weight:
        assert any(float(row["rgb_dssim"]) > 0 for row in rows)
    else:
        assert all(float(row["rgb_dssim"]) == 0 for row in rows)

def test_camera_order_is_independent_of_initial_gaussian_count(prepared_dataset, tmp_path):
    scene_dir = tmp_path / "sampling_scene"
    scene_dir.mkdir()
    prepared = read_json(prepared_dataset)
    cameras = [
        {
            "name": frame["name"],
            "width": 40,
            "height": 32,
            "world_to_camera": np.eye(4).tolist(),
            "K": prepared["K"],
        }
        for frame in prepared["frames"]
    ]

    xyz = np.random.default_rng(2).uniform(-0.3, 0.3, (6, 3)).astype(np.float32)
    xyz[:, 2] += 2
    np.savez_compressed(
        scene_dir / "seeds.npz",
        xyz=xyz,
        rgb=np.full((6, 3), 0.6, np.float32),
    )
    scene_path = scene_dir / "scene.json"
    write_json(
        scene_path,
        {
            "schema_version": 1,
            "prepared_manifest": "../prepared/manifest.json",
            "seeds": "seeds.npz",
            "normalization": {
                "center_in_colmap_world": [0, 0, 0],
                "scale_in_colmap_world": 1,
            },
            "cameras": cameras,
        },
    )

    camera_rng = np.random.default_rng(np.random.SeedSequence([42, 1]))
    expected_order = []
    for _ in range(3):
        indices = camera_rng.permutation(len(cameras)).tolist()
        expected_order.extend(cameras[i]["name"] for i in reversed(indices))

    schedules = []
    for run_index, initial_count in enumerate((3, 6, 3)):
        initial_positions = []

        def recording_renderer(model, world_to_camera, K, width, height):
            if torch.is_grad_enabled() and not initial_positions:
                initial_positions.append(model.means.detach().cpu().clone())
            return differentiable_test_renderer(
                model, world_to_camera, K, width, height
            )

        config = TrainConfig(
            iterations=9,
            seed=42,
            initial_max_gaussians=initial_count,
            max_gaussians=6,
            refine_start=100,
            refine_stop=100,
            log_every=1,
            save_every=100,
        )
        output = tmp_path / f"sampling_run_{run_index}"
        report = train(
            scene_path,
            output,
            config,
            device="cpu",
            renderer=recording_renderer,
        )

        with (output / "training.csv").open(newline="", encoding="utf-8") as stream:
            schedule = [row["view"] for row in csv.DictReader(stream)]
        schedules.append(schedule)
        assert schedule == expected_order
        assert report["training_steps_per_view"] == {
            camera["name"]: 3 for camera in cameras
        }

        expected_xyz = xyz
        if initial_count < len(xyz):
            indices = np.random.default_rng(42).choice(
                len(xyz), initial_count, replace=False
            )
            expected_xyz = xyz[indices]
        np.testing.assert_array_equal(initial_positions[0].numpy(), expected_xyz)

        _, metadata = GaussianCloud.load(output / "final.pt", device="cpu")
        assert metadata["sampling"] == report["sampling"]
        assert metadata["sampling"]["protocol"] == "independent_seed_and_camera_rng_v1"
        assert metadata["sampling"]["camera_order_entropy"] == [42, 1]

    assert schedules[0] == schedules[1] == schedules[2]


def test_evaluation_view_counts_preserve_training_default(
    prepared_dataset, tmp_path
):
    import pytest
    from segment_gaussian.training import load_training_views

    prepared = read_json(prepared_dataset)
    cameras = [
        {
            "name": frame["name"],
            "width": 40,
            "height": 32,
            "world_to_camera": np.eye(4).tolist(),
            "K": prepared["K"],
        }
        for frame in prepared["frames"]
    ]
    scene_path = tmp_path / "evaluation_scene.json"

    for count in (1, 2):
        write_json(
            scene_path,
            {
                "prepared_manifest": str(prepared_dataset.resolve()),
                "cameras": cameras[:count],
            },
        )

        # Training still rejects fewer than three cameras.
        with pytest.raises(ValueError, match="At least 3"):
            load_training_views(scene_path, "cpu")

        # Evaluation explicitly permits a smaller set.
        _, views = load_training_views(
            scene_path, "cpu", minimum_views=1
        )
        assert [view["name"] for view in views] == [
            camera["name"] for camera in cameras[:count]
        ]
        assert views[0]["target"].shape == (32, 40, 3)

    write_json(
        scene_path,
        {
            "prepared_manifest": str(prepared_dataset.resolve()),
            "cameras": [],
        },
    )
    with pytest.raises(ValueError, match="At least 1"):
        load_training_views(scene_path, "cpu", minimum_views=1)