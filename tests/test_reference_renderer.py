"""Independent analytic and finite-difference checks for the small torch renderer."""
import math
import unittest
import numpy as np
import torch
from segment_gaussian.model import GaussianCloud
from segment_gaussian.reference_renderer import render_cloud_torch


class ReferenceRendererTests(unittest.TestCase):
    def scene(self, device='cpu'):
        model = GaussianCloud(np.array([[0, 0, 3], [0, 0, 5]], np.float32),
                              np.array([[1, 0, 0], [0, 0, 1]], np.float32), device=device).double()
        with torch.no_grad():
            model.log_scales.fill_(math.log(.1))
            model.opacity_logits.copy_(torch.logit(torch.tensor([.5, .25], device=device, dtype=torch.float64)))
        K = torch.tensor([[25, 0, 3.5], [0, 25, 3.5], [0, 0, 1]], device=device, dtype=torch.float64)
        return model, torch.eye(4, device=device, dtype=torch.float64), K

    def test_analytic_center_opacity_and_depth_compositing(self):
        model, T, K = self.scene()
        rgb, alpha, _ = render_cloud_torch(model, T, K, 7, 7)
        self.assertAlmostEqual(float(alpha[3, 3, 0]), .625, places=10)
        np.testing.assert_allclose(rgb[3, 3].detach().numpy(), [.5, 0, .125], atol=1e-5)
        rgb, _, _ = render_cloud_torch(model, T, K, 7, 7, background=torch.ones(3, dtype=torch.float64))
        np.testing.assert_allclose(rgb[3, 3].detach().numpy(), [.875, .375, .5], atol=1e-5)

    def test_position_gradient_matches_finite_difference(self):
        model, T, K = self.scene()
        with torch.no_grad():
            model.means[0, 0] = -.03
            model.log_scales[0] = torch.tensor([math.log(.1), math.log(.07), math.log(.04)])
        rgb, _, _ = render_cloud_torch(model, T, K, 7, 7)
        rgb[3, 4, 0].backward()
        actual = float(model.means.grad[0, 0])
        epsilon = 1e-5
        with torch.no_grad():
            original = float(model.means[0, 0])
            model.means[0, 0] = original + epsilon
            high = float(render_cloud_torch(model, T, K, 7, 7)[0][3, 4, 0])
            model.means[0, 0] = original - epsilon
            low = float(render_cloud_torch(model, T, K, 7, 7)[0][3, 4, 0])
            model.means[0, 0] = original
        self.assertGreater(abs(actual), .01)
        self.assertAlmostEqual(actual, (high - low) / (2 * epsilon), places=6)

    def test_behind_camera_has_zero_alpha_and_camera_translation_moves_projection(self):
        model, T, K = self.scene()
        with torch.no_grad():
            model.means[:, 2] *= -1
        _, alpha, _ = render_cloud_torch(model, T, K, 7, 7)
        self.assertEqual(float(alpha.max()), 0)
        with torch.no_grad():
            model.means[:, 2] *= -1
            T[0, 3] = .12
        _, _, info = render_cloud_torch(model, T, K, 7, 7)
        self.assertAlmostEqual(float(info['means2d'][0, 0, 0]), 4.5, places=8)

    def test_anisotropic_rotation_swaps_screen_axes_and_camera_rotation_agrees(self):
        model, T, K = self.scene()
        with torch.no_grad():
            model.means[1, 2] = -5
            model.log_scales[0] = torch.tensor([math.log(.2), math.log(.05), math.log(.1)], dtype=torch.float64)
        _, original, _ = render_cloud_torch(model, T, K, 7, 7)
        self.assertGreater(float(original[3, 4, 0]), float(original[4, 3, 0]))
        with torch.no_grad():
            model.quats[0] = torch.tensor([math.sqrt(.5), 0, 0, math.sqrt(.5)], dtype=torch.float64)
        _, rotated, _ = render_cloud_torch(model, T, K, 7, 7)
        np.testing.assert_allclose(rotated.detach().numpy(), original.transpose(0, 1).detach().numpy(), atol=1e-10)
        with torch.no_grad():
            model.quats[0] = torch.tensor([1, 0, 0, 0], dtype=torch.float64)
            T[:3, :3] = torch.tensor([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=torch.float64)
        _, camera_rotated, _ = render_cloud_torch(model, T, K, 7, 7)
        np.testing.assert_allclose(camera_rotated.detach().numpy(), rotated.detach().numpy(), atol=1e-10)

    def test_anisotropic_scale_and_quaternion_finite_difference(self):
        model, T, K = self.scene()
        with torch.no_grad():
            model.means[0, :2] = torch.tensor([.03, -.02], dtype=torch.float64)
            model.log_scales[0] = torch.tensor([math.log(.2), math.log(.05), math.log(.1)], dtype=torch.float64)
            model.quats[0] = torch.tensor([.9, .2, -.3, .1], dtype=torch.float64)
        render_cloud_torch(model, T, K, 7, 7)[0][2, 4, 0].backward()
        for name, index in [('log_scales', (0, 0)), ('quats', (0, 2))]:
            with self.subTest(parameter=name):
                parameter = getattr(model, name)
                actual = float(parameter.grad[index])
                epsilon = 1e-5
                with torch.no_grad():
                    original = float(parameter[index])
                    parameter[index] = original + epsilon
                    high = float(render_cloud_torch(model, T, K, 7, 7)[0][2, 4, 0])
                    parameter[index] = original - epsilon
                    low = float(render_cloud_torch(model, T, K, 7, 7)[0][2, 4, 0])
                    parameter[index] = original
                self.assertGreater(abs(actual), 1e-5)
                self.assertAlmostEqual(actual, (high - low) / (2 * epsilon), places=6)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_actual_cuda_forward_backward_and_projected_gradient(self):
        model, T, K = self.scene('cuda')
        rgb, alpha, info = render_cloud_torch(model, T, K, 7, 7)
        (rgb[..., 0].mean() + alpha.mean()).backward()
        torch.cuda.synchronize()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(bool(torch.isfinite(parameter.grad).all()), name)
        self.assertGreater(float(model.means.grad.abs().sum()), 0)
        self.assertIsNotNone(info['means2d'].grad)


if __name__ == '__main__':
    unittest.main()
