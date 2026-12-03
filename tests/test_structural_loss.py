"""Structural supervision uses complete reliable windows, never unknown pixels."""
import pytest
import torch

from segment_gaussian.config import TrainConfig
from segment_gaussian.losses import masked_dssim, object_loss


def test_identical_images_have_zero_dssim():
    rgb = torch.rand((17, 19, 3), generator=torch.Generator().manual_seed(7), dtype=torch.float64)
    loss = masked_dssim(rgb, rgb, torch.ones((17, 19), dtype=torch.bool))
    assert abs(loss.item()) < 1e-12


def test_constant_images_match_analytic_dssim():
    rgb = torch.zeros((11, 11, 3), dtype=torch.float64)
    expected = 0.5 * (1 - 0.01 ** 2 / (1 + 0.01 ** 2))
    loss = masked_dssim(rgb, torch.ones_like(rgb), torch.ones((11, 11), dtype=torch.bool))
    assert loss.item() == pytest.approx(expected, abs=1e-10)


def test_unknown_pixels_do_not_change_loss_or_receive_gradients():
    rgb = torch.full((25, 25, 3), 0.4, dtype=torch.float64, requires_grad=True)
    target = torch.full_like(rgb, 0.6)
    foreground = torch.zeros((25, 25), dtype=torch.bool)
    foreground[3:22, 3:22] = True
    loss = masked_dssim(rgb, target, foreground)
    altered_rgb, altered_target = rgb.detach().clone(), target.clone()
    altered_rgb[~foreground] = float("nan")
    altered_target[~foreground] = float("nan")
    torch.testing.assert_close(loss, masked_dssim(altered_rgb, altered_target, foreground))
    loss.backward()
    assert torch.isfinite(rgb.grad).all()
    assert rgb.grad[~foreground].abs().sum().item() == 0
    assert rgb.grad[foreground].abs().sum().item() > 0


@pytest.mark.parametrize("size,region", [(9, "small"), (21, "small"), (21, "empty")])
def test_no_complete_window_returns_differentiable_zero(size, region):
    rgb = torch.full((size, size, 3), 0.4, dtype=torch.float64, requires_grad=True)
    foreground = torch.zeros((size, size), dtype=torch.bool)
    if region == "small":
        foreground[2:7, 2:7] = True
    loss = masked_dssim(rgb, torch.ones_like(rgb), foreground)
    loss.backward()
    assert loss.item() == 0
    assert rgb.grad.abs().sum().item() == 0


def test_dssim_gradient_matches_finite_difference():
    generator = torch.Generator().manual_seed(8)
    rgb = torch.rand((15, 15, 3), generator=generator, dtype=torch.float64, requires_grad=True)
    target = torch.rand((15, 15, 3), generator=generator, dtype=torch.float64)
    foreground = torch.ones((15, 15), dtype=torch.bool)
    masked_dssim(rgb, target, foreground).backward()
    plus, minus = rgb.detach().clone(), rgb.detach().clone()
    plus[7, 7, 0] += 1e-6
    minus[7, 7, 0] -= 1e-6
    numerical = (masked_dssim(plus, target, foreground)
                 - masked_dssim(minus, target, foreground)) / 2e-6
    torch.testing.assert_close(rgb.grad[7, 7, 0], numerical, atol=1e-7, rtol=1e-5)


def test_structural_blend_keeps_background_penalty():
    rgb = torch.full((25, 25, 3), 0.4, requires_grad=True)
    target = torch.full_like(rgb, 0.6)
    alpha = torch.full((25, 25, 1), 0.3, requires_grad=True)
    foreground = torch.zeros((25, 25), dtype=torch.bool)
    foreground[:20] = True
    background = ~foreground
    loss, parts = object_loss(rgb, alpha, target, foreground, background,
                              background_weight=0.5, dssim_weight=0.2)
    expected = (0.8 * (rgb[foreground] - target[foreground]).abs().mean()
                + 0.2 * masked_dssim(rgb, target, foreground)
                + 0.5 * alpha[background].mean())
    torch.testing.assert_close(loss, expected)
    assert parts["rgb_dssim"].item() > 0
    loss.backward()
    assert rgb.grad[background].abs().sum().item() == 0
    assert alpha.grad[foreground].abs().sum().item() == 0
    assert alpha.grad[background].abs().sum().item() > 0


def test_disabled_weight_preserves_legacy_objective(monkeypatch):
    def unexpected(*args):
        raise AssertionError("Disabled DSSIM must not execute")
    monkeypatch.setattr("segment_gaussian.losses.masked_dssim", unexpected)
    rgb = torch.full((2, 2, 3), 0.4)
    target = torch.ones_like(rgb)
    alpha = torch.full((2, 2, 1), 0.3)
    foreground = torch.tensor([[True, False], [False, False]])
    background = torch.tensor([[False, False], [False, True]])
    loss, parts = object_loss(rgb, alpha, target, foreground, background, 0.5, 0.1)
    expected = (parts["rgb_l1"] + 0.5 * parts["background_alpha"]
                + 0.1 * parts["foreground_alpha_error"])
    assert torch.equal(loss, expected)
    assert parts["rgb_dssim"].item() == 0


@pytest.mark.parametrize("weight", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_structural_weight_rejected(weight):
    with pytest.raises(ValueError, match="dssim_weight"):
        TrainConfig(dssim_weight=weight).validate()


def test_nonfinite_reliable_pixels_are_rejected():
    rgb = torch.zeros((11, 11, 3))
    rgb[5, 5, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        masked_dssim(rgb, torch.zeros_like(rgb), torch.ones((11, 11), dtype=torch.bool))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_structural_backward():
    rgb = torch.full((17, 19, 3), 0.4, device="cuda", requires_grad=True)
    loss = masked_dssim(rgb, torch.full_like(rgb, 0.6),
                       torch.ones((17, 19), dtype=torch.bool, device="cuda"))
    loss.backward()
    assert torch.isfinite(loss) and loss > 0
    assert torch.isfinite(rgb.grad).all() and rgb.grad.abs().sum() > 0
