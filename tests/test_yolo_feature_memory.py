"""Focused regression checks for feature-memory geometry and abstention."""
from pathlib import Path
import unittest

import cv2
import numpy as np
from ultralytics.data.augment import LetterBox

from segment_gaussian.tools import yolo_features as memory


class FeatureMemoryTests(unittest.TestCase):
    def test_letterbox_matches_installed_preprocessing(self):
        for shape in ((480, 640), (401, 639), (640, 360), (307, 503)):
            for target in ((640, 640), (480, 640)):
                with self.subTest(shape=shape, target=target):
                    mask = np.zeros(shape, np.uint8)
                    mask[shape[0] // 4:shape[0] * 3 // 4, shape[1] // 3:shape[1] * 2 // 3] = 1
                    transform = LetterBox(new_shape=target, auto=False, interpolation=cv2.INTER_NEAREST,
                                          padding_value=0)
                    expected = transform(image=np.repeat(mask[:, :, None], 3, axis=2))[:, :, 0]
                    np.testing.assert_array_equal(memory.letterbox_mask(mask, target), expected)

    def test_mask_pooling_ignores_other_region(self):
        mask = np.zeros((32, 32), bool)
        mask[4:12, 4:12] = True
        feature = np.zeros((2, 32, 32), np.float32)
        feature[0] = mask
        feature[1] = ~mask
        descriptor = memory.appearance(mask, [feature], (32, 32))
        np.testing.assert_allclose(descriptor, [1, 0], atol=1e-6)

    def test_empty_descriptor_fails(self):
        with self.assertRaises(ValueError):
            memory.unit(np.zeros(8))

    def test_geometry_requires_mutual_unique_matches(self):
        rng = np.random.default_rng(42)
        descriptors = rng.integers(0, 256, (12, 32), dtype=np.uint8)
        xy = rng.uniform(10, 100, (12, 2)).astype(np.float32)
        evidence = memory.geometry(xy, descriptors, xy + [7, 12], descriptors)
        self.assertEqual(evidence['inliers'], 12)
        self.assertEqual(evidence['inlier_fraction'], 1)

    def test_perspective_correspondences(self):
        rng = np.random.default_rng(91)
        descriptors = rng.integers(0, 256, (20, 32), dtype=np.uint8)
        xy = rng.uniform(10, 180, (20, 2)).astype(np.float32)
        transform = np.array([[1.1, .15, 7], [.1, .9, 12], [.002, .001, 1]], np.float64)
        projected = cv2.perspectiveTransform(xy[None], transform)[0]
        evidence = memory.geometry(xy, descriptors, projected, descriptors)
        self.assertEqual(evidence['inliers'], 20)

    def test_four_inliers_cannot_corroborate_homography(self):
        candidate = {'index': 0, 'similarity': .99, 'inliers': 4, 'inlier_fraction': .5}
        selected, status, _, _ = memory.choose(
            [candidate], {0: np.ones((10, 10), bool)}, .85, .03, 6, .5)
        self.assertIsNone(selected)
        self.assertEqual(status, 'insufficient_local_evidence')

    def test_too_few_features_abstains(self):
        evidence = memory.geometry(np.zeros((3, 2)), np.zeros((3, 32), np.uint8),
                                   np.zeros((3, 2)), np.zeros((3, 32), np.uint8))
        self.assertEqual(evidence['inliers'], 0)

    def test_identity_margin_and_duplicates(self):
        a = np.zeros((20, 20), bool)
        a[:10, :10] = True
        other = ~a
        top = {'index': 0, 'similarity': .94, 'inliers': 6, 'inlier_fraction': .75}
        rival = {'index': 1, 'similarity': .93, 'inliers': 6, 'inlier_fraction': .75}
        selected, status, _, duplicate = memory.choose([top, rival], {0: a, 1: other}, .85, .03, 4, .5)
        self.assertIsNone(selected)
        self.assertEqual(status, 'ambiguous_identity')
        selected, _, _, duplicate = memory.choose([top, rival], {0: a, 1: a.copy()}, .85, .03, 4, .5)
        self.assertEqual(selected, 0)
        self.assertTrue(duplicate)

    def test_high_appearance_without_geometry_does_not_pass(self):
        candidate = {'index': 0, 'similarity': .99, 'inliers': 0, 'inlier_fraction': 0}
        selected, status, _, _ = memory.choose([candidate], {0: np.ones((10, 10), bool)}, .85, .03, 4, .5)
        self.assertIsNone(selected)
        self.assertEqual(status, 'insufficient_local_evidence')

    def test_additional_reference_cannot_override_joint_support(self):
        weak = {'similarity': .96, 'inliers': 0, 'inlier_fraction': 0}
        supported = {'similarity': .95, 'inliers': 20, 'inlier_fraction': .8}
        chosen = memory.select_reference_evidence([weak, supported], .85, 6, .5)
        self.assertIs(chosen, supported)

    def test_orb_descriptor_support_stays_inside_mask(self):
        rng = np.random.default_rng(5)
        image = rng.integers(0, 256, (240, 240, 3), dtype=np.uint8)
        mask = np.zeros((240, 240), bool)
        mask[45:195, 45:195] = True
        orb = cv2.ORB_create(nfeatures=800)
        xy, descriptors = memory.local_features(image, mask, orb)
        self.assertGreater(len(xy), 0)
        self.assertEqual(len(xy), len(descriptors))
        points, _ = orb.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
                                        memory.interior(mask).astype(np.uint8) * 255)
        support = {point.pt: point.size for point in points}
        for x, y in xy:
            # For this rectangular mask the distance to its exterior is analytic.
            radius = support[(float(x), float(y))] * np.sqrt(2) / 2 + 2
            distance = min(round(float(x)) - 44, 195 - round(float(x)),
                           round(float(y)) - 44, 195 - round(float(y)))
            self.assertGreater(distance, radius)

    def test_no_candidates_is_unresolved(self):
        self.assertEqual(memory.choose([], {}, .85, .03, 4, .5)[1], 'no_candidates')


if __name__ == '__main__':
    unittest.main()
