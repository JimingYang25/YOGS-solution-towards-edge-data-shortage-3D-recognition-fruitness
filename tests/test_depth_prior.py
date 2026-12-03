import numpy as np
import pytest
from segment_gaussian.tools.prepare_depth_prior import fit_inverse_depth, alignment_metrics


def test_affine_inverse_alignment_with_outliers_and_cross_validation():
    x = np.linspace(1, 8, 80)
    z = 1 / (.3 * x + .8)
    contaminated = z.copy(); contaminated[::8] *= 2
    a, b, inliers = fit_inverse_depth(x, contaminated)
    np.testing.assert_allclose([a, b], [.3, .8], atol=1e-10)
    assert inliers.sum() == 70
    _, _, metrics = alignment_metrics(x, contaminated)
    assert metrics['cv_relative_z_median'] < 1e-10
    assert metrics['inverse_depth_spearman'] > .5


@pytest.mark.parametrize('x,z', [(np.ones(12), np.ones(12)), (np.arange(5), np.ones(5)), (np.arange(12), np.zeros(12)), (np.arange(12), np.full(12, np.nan))])
def test_invalid_alignment_rejected(x, z):
    with pytest.raises(ValueError):
        fit_inverse_depth(x, z)


def test_reversed_prediction_cannot_be_accepted():
    x = np.linspace(1, 8, 40); z = 1 / (4 - .3 * x)
    try:
        _, _, metrics = alignment_metrics(x, z)
        assert not metrics['accepted']
    except ValueError:
        pass


def test_soft_loss_has_only_supported_depth_gradients():
    import torch
    from segment_gaussian.depth_prior import soft_depth_loss
    depth = torch.tensor([[[2.1], [4.]], [[9.], [8.]]], dtype=torch.double, requires_grad=True)
    alpha = torch.ones(2, 2, 1, dtype=torch.double, requires_grad=True)
    prior = torch.full((2, 2), 2., dtype=torch.double)
    weights = torch.tensor([[1., .5], [0., 0.]], dtype=torch.double)
    foreground = torch.tensor([[True, False], [True, False]])
    loss = soft_depth_loss(depth, alpha, prior, weights, foreground)
    torch.testing.assert_close(loss, torch.tensor(.025, dtype=torch.double))
    loss.backward()
    assert depth.grad[0, 0, 0] > 0 and torch.count_nonzero(depth.grad) == 1
    assert alpha.grad is None
    empty = soft_depth_loss(depth, alpha, prior, weights * 0, foreground)
    assert empty == 0 and empty.requires_grad


def test_prior_loader_and_optional_trainer(tmp_path, monkeypatch):
    import csv
    import torch
    import segment_gaussian.tools.train_surfels as module
    from segment_gaussian.config import TrainConfig
    from segment_gaussian.depth_prior import load_depth_priors
    from segment_gaussian.io import write_json, sha256

    scene_path = tmp_path / 'scene.json'; write_json(scene_path, {})
    x, y = np.meshgrid(np.linspace(-.06, .06, 4), np.linspace(-.06, .06, 4))
    xyz = np.stack((x.ravel(), y.ravel(), np.full(16, 2.)), 1).astype(np.float32)
    np.savez(tmp_path / 'seeds.npz', xyz=xyz, rgb=np.full_like(xyz, .5))
    shape = (16, 16)
    view = {'name': 'a.png', 'height': 16, 'width': 16, 'T': torch.eye(4),
            'intrinsics': torch.tensor([[80., 0, 8], [0, 80., 8], [0, 0, 1.]]),
            'target': torch.full((16, 16, 3), .5), 'foreground': torch.ones(shape, dtype=torch.bool),
            'background': torch.zeros(shape, dtype=torch.bool)}
    scene = {'seeds': 'seeds.npz', 'normalization': {}}
    monkeypatch.setattr(module, 'load_training_views', lambda *args: (scene, [view]))
    directory = tmp_path / 'prior'; directory.mkdir()
    report = {'scene_sha256': sha256(scene_path), 'reserved_images_inferred': False,
              'rows': [{'name': 'a.png', 'accepted': True}]}
    write_json(directory / 'report.json', report)
    np.savez(directory / 'a.npz', depth=np.full(shape, 1.5, np.float32), confidence=np.ones(shape, np.float32))
    config = TrainConfig(iterations=2, initial_max_gaussians=16, max_gaussians=32,
                         refine_start=10, refine_stop=10, log_every=1, save_every=2)
    baseline = module.train_surfels(scene_path, tmp_path / 'baseline', config, device='cpu', normal_weight=0)
    enabled = module.train_surfels(scene_path, tmp_path / 'enabled', config, device='cpu', normal_weight=0, depth_prior=directory)
    assert 'depth_prior' not in baseline and enabled['depth_prior']['weight'] == .05
    rows = list(csv.DictReader((tmp_path / 'enabled/training.csv').open()))
    assert all(float(r['depth_prior']) > 0 for r in rows)
    report['scene_sha256'] = 'wrong'; write_json(directory / 'report.json', report)
    with pytest.raises(ValueError, match='training scene'):
        load_depth_priors(directory, scene_path, [view], 'cpu')
    report['scene_sha256'] = sha256(scene_path); report['rows'][0]['accepted'] = False
    write_json(directory / 'report.json', report)
    with pytest.raises(ValueError, match='Rejected'):
        load_depth_priors(directory, scene_path, [view], 'cpu')
