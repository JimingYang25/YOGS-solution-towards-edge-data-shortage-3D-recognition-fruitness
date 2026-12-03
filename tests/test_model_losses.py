import math

import numpy as np
import pytest
import torch

from segment_gaussian.config import TrainConfig
from segment_gaussian.export import export_ply
from segment_gaussian.losses import masked_mean, object_loss
from segment_gaussian.model import GaussianCloud, PARAMETERS, quaternion_matrix


def make_cloud(count=8):
    rng = np.random.default_rng(1)
    return GaussianCloud(rng.uniform(-0.4, 0.4, (count, 3)).astype(np.float32),
                         rng.uniform(0.1, 0.9, (count, 3)).astype(np.float32), device="cpu")


def test_unknown_pixels_have_zero_loss_gradients():
    rgb = torch.full((2, 2, 3), 0.4, requires_grad=True)
    alpha = torch.full((2, 2, 1), 0.3, requires_grad=True)
    fg = torch.tensor([[True, False], [False, False]])
    bg = torch.tensor([[False, False], [False, True]])
    loss, _ = object_loss(rgb, alpha, torch.ones_like(rgb), fg, bg)
    loss.backward()
    assert rgb.grad[0, 0].abs().sum() > 0
    assert rgb.grad[0, 1].abs().sum() == 0
    assert rgb.grad[1, 0].abs().sum() == 0
    assert alpha.grad[0, 0].abs().sum() == 0  # Not forcing transparent foreground opaque.
    assert alpha.grad[0, 1].abs().sum() == 0
    assert alpha.grad[1, 1].abs().sum() > 0


def test_masked_mean_normalizes_channels_and_empty_sets():
    values = torch.ones((3, 4, 3), requires_grad=True)
    assert masked_mean(values, torch.ones((3, 4), dtype=torch.bool)).item() == 1
    empty = masked_mean(values, torch.zeros((3, 4), dtype=torch.bool))
    empty.backward()
    assert empty.item() == 0 and values.grad.abs().sum() == 0


def test_split_prune_preserves_unchanged_adam_moments():
    model = make_cloud()
    optimizer = model.optimizer(TrainConfig().learning_rates)
    sum(parameter.square().mean() for parameter in model.parameters()).backward()
    optimizer.step()
    model.constrain()
    old_means = model.means.detach().clone()
    old_moment = optimizer.state[model.means]["exp_avg"].clone()
    with torch.no_grad():
        model.opacity_logits[1] = -20
    scores = torch.zeros(8)
    scores[0] = 1
    stats = model.refine(optimizer, scores, threshold=0.1, max_gaussians=10,
                         max_splits=1, min_survivors=2)
    assert stats == {"split_parents": 1, "pruned": 1, "gaussians": 8}
    np.testing.assert_allclose(model.means.detach().numpy()[:6], old_means.numpy()[2:])
    state = optimizer.state[model.means]
    torch.testing.assert_close(state["exp_avg"][:6], old_moment[2:])
    assert state["exp_avg"][6:].abs().sum() == 0
    torch.testing.assert_close(model.means[6:].mean(dim=0), old_means[0])
    # An optimizer step after topology changes must have no stale tensor shapes.
    optimizer.zero_grad(set_to_none=True)
    sum(parameter.square().mean() for parameter in model.parameters()).backward()
    optimizer.step()
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_minimum_survivors_never_resurrect_invalid_geometry():
    model = make_cloud(4)
    with torch.no_grad():
        model.means[0] = 20
        model.log_scales[1] = math.log(0.8)
        model.opacity_logits[:2] = 10
        model.opacity_logits[2:] = -20
    optimizer = model.optimizer(TrainConfig().learning_rates)
    model.refine(optimizer, torch.zeros(4), 1, 10, min_survivors=32)
    assert len(model) == 2
    assert (model.means.norm(dim=1) < 4).all()
    assert (model.log_scales.exp() <= 0.5).all()


def test_diverged_map_is_rejected():
    model = make_cloud()
    with torch.no_grad():
        model.means.fill_(20)
    with pytest.raises(RuntimeError, match="diverged"):
        model.refine(model.optimizer(TrainConfig().learning_rates), torch.zeros(8), 1, 10)


def test_gaussian_budget_is_respected():
    model = make_cloud()
    result = model.refine(model.optimizer(TrainConfig().learning_rates), torch.ones(8),
                          0.1, max_gaussians=9, max_splits=100)
    assert result["split_parents"] == 1 and len(model) == 9


def test_checkpoint_is_tensor_only_reloadable(tmp_path):
    model = make_cloud()
    path = tmp_path / "model.pt"
    model.save(path, {"iteration": 5, "normalization": {"scale": 1.0}})
    restored, metadata = GaussianCloud.load(path, device="cpu")
    for name in PARAMETERS:
        torch.testing.assert_close(getattr(model, name), getattr(restored, name))
    assert metadata["iteration"] == 5


def test_ply_stores_gaussians_not_only_points(tmp_path):
    model = make_cloud()
    path = tmp_path / "object.ply"
    export_ply(model, path)
    raw = path.read_bytes()
    header, binary = raw.split(b"end_header\n", 1)
    properties = [line.split()[-1].decode() for line in header.splitlines() if line.startswith(b"property")]
    points = np.frombuffer(binary, dtype=[(name, "<f4") for name in properties])
    assert len(points) == len(model)
    np.testing.assert_allclose(points["opacity"], model.opacity_logits.detach().numpy())
    np.testing.assert_allclose(points["scale_0"], model.log_scales.detach().numpy()[:, 0])
    expected = (model.color_logits.sigmoid().detach().numpy()[:, 0] - 0.5) / 0.28209479177387814
    np.testing.assert_allclose(points["f_dc_0"], expected)
    assert {"rot_0", "rot_1", "rot_2", "rot_3"}.issubset(properties)


def test_quaternion_wxyz_identity():
    actual = quaternion_matrix(torch.tensor([[1., 0, 0, 0]]))
    torch.testing.assert_close(actual[0], torch.eye(3))


@pytest.mark.parametrize("setting,value", [("iterations", 0), ("gradient_threshold", float("nan")),
                                           ("background_alpha_weight", -1)])
def test_invalid_configs_rejected(setting, value):
    config = TrainConfig()
    setattr(config, setting, value)
    with pytest.raises(ValueError):
        config.validate()
