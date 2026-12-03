"""Exercise the real pinned PyCOLMAP scene API with a synthetic tracked model."""
import numpy as np
import pytest

from segment_gaussian.geometry import project
from segment_gaussian.io import read_json, write_image
from segment_gaussian.sfm import export_scene, run_sfm


def make_colmap_model(manifest_path, folder):
    import pycolmap

    manifest = read_json(manifest_path)
    root = manifest_path.parent
    K = np.asarray(manifest["K"])
    # Reliable object observations occupy most of a toy image. Right strip = background.
    fg = np.full((32, 40), 255, np.uint8)
    fg[:, 32:] = 0
    for frame in manifest["frames"]:
        write_image(root / frame["foreground"], fg)
        write_image(root / frame["background"], 255 - fg)
    rng = np.random.default_rng(123)
    xyz = rng.uniform(-0.4, 0.4, (42, 3))
    xyz[:, 2] += 4
    xyz[-2] = [1.6, 0, 4]  # Consistent known background; must not initialize object Gaussians.
    folder.mkdir()
    (folder / "cameras.txt").write_text(
        f"1 PINHOLE 40 32 {K[0, 0]} {K[1, 1]} {K[0, 2]} {K[1, 2]}\n", encoding="utf-8")
    lines = []
    for index, frame in enumerate(manifest["frames"], start=1):
        T = np.eye(4)
        T[0, 3] = (index - 2) * 0.1
        pixels, _ = project(xyz, T, K)
        lines.append(f"{index} 1 0 0 0 {T[0, 3]} 0 0 1 {frame['name']}")
        lines.append(" ".join(f"{xy[0]} {xy[1]} {j}" for j, xy in enumerate(pixels, start=1)))
    (folder / "images.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    points = []
    for i, point in enumerate(xyz, start=1):
        error = 10 if i == len(xyz) else 0.1  # One high-error point must also be rejected.
        track = " ".join(f"{image_id} {i - 1}" for image_id in (1, 2, 3))
        points.append(f"{i} {point[0]} {point[1]} {point[2]} 120 140 160 {error} {track}")
    (folder / "points3D.txt").write_text("\n".join(points) + "\n", encoding="utf-8")
    return pycolmap.Reconstruction(str(folder))


def test_real_pycolmap_pose_track_export_and_seed_rejection(prepared_dataset, tmp_path):
    reconstruction = make_colmap_model(prepared_dataset, tmp_path / "colmap_text")
    output = tmp_path / "exported"
    output.mkdir()
    scene_path = export_scene(reconstruction, prepared_dataset, output, min_seeds=32)
    scene = read_json(scene_path)
    assert scene["registered_count"] == 3 and scene["seed_count"] == 40
    with np.load(output / "seeds.npz", allow_pickle=False) as seeds:
        assert seeds["xyz"].shape == (40, 3)
        assert seeds["rgb"].dtype == np.float32
    assert all(np.array(c["world_to_camera"]).shape == (4, 4) for c in scene["cameras"])


def test_sfm_cpu_feature_matching_and_failure_are_explicit(toy_inputs, tmp_path):
    # Textureless images cannot yield poses. This executes actual extraction,
    # matching and mapping bindings, and checks that no fake scene is exported.
    from segment_gaussian.dataset import prepare
    images, masks, _, calibration = toy_inputs
    for path in images.iterdir():
        write_image(path, np.zeros((32, 40, 3), np.uint8))
    manifest = prepare(images, masks, calibration, tmp_path / "blank_prepared", boundary=0)
    output = tmp_path / "blank_sfm"
    with pytest.raises((RuntimeError, ValueError)):
        run_sfm(manifest.parent, output, min_seeds=2, threads=2)
    assert (output / "database.db").exists()
    assert not (output / "scene.json").exists()


def test_sfm_database_artifacts_stable_after_connection_collection(prepared_dataset, tmp_path, monkeypatch):
    import gc
    import sqlite3
    from contextlib import closing
    import pycolmap
    from segment_gaussian.pipeline import artifact_snapshot

    reconstruction = make_colmap_model(prepared_dataset, tmp_path / "tracked_model")

    def extract(*, database_path, **kwargs):
        with closing(sqlite3.connect(database_path)) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("CREATE TABLE keypoints (rows INTEGER)")
            connection.executemany("INSERT INTO keypoints VALUES (?)", [(12,), (12,)])
            connection.commit()

    def match(*, database_path, **kwargs):
        # A retained preflight reader delays checkpointing this later writer.
        with closing(sqlite3.connect(database_path)) as connection:
            connection.execute("CREATE TABLE matched_pairs (count INTEGER)")
            connection.execute("INSERT INTO matched_pairs VALUES (1)")
            connection.commit()

    monkeypatch.setattr(pycolmap, "extract_features", extract)
    monkeypatch.setattr(pycolmap, "match_exhaustive", match)
    monkeypatch.setattr(pycolmap, "incremental_mapping", lambda **kwargs: {0: reconstruction})
    output = tmp_path / "stable_sfm"
    enabled = gc.isenabled()
    gc.disable()
    try:
        run_sfm(prepared_dataset.parent, output, min_seeds=32, threads=2)
        before = artifact_snapshot(output)
        gc.collect()
        assert artifact_snapshot(output) == before
        assert not (output / "database.db-wal").exists()
        assert not (output / "database.db-shm").exists()
        with closing(sqlite3.connect((output / "database.db").as_uri() + "?mode=ro&immutable=1", uri=True)) as connection:
            assert connection.execute("SELECT count FROM matched_pairs").fetchone() == (1,)
    finally:
        if enabled:
            gc.enable()
