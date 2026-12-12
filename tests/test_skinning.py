import unittest

import cv2
import numpy as np

from core.articulation import _limb
from core.skinning import _raster, limb_mesh, skin_limb


class SkinningTests(unittest.TestCase):
    def setUp(self):
        self.widths = np.array([10.0, 8.0, 5.0])
        self.canvas = np.zeros((140, 150, 4), np.float32)
        y, x = np.indices((80, 49), dtype=np.float32)
        self.stripes = np.stack((x / 48, y / 79, 1 - y / 79), axis=2)
        self.joints = np.array([[15, 70], [75, 70], [75, 125]], np.float32)

    def test_shared_seam_and_monotonic_texture(self):
        mesh = limb_mesh(self.joints, self.widths, False)
        self.assertEqual(mesh.weight, 1)
        self.assertTrue(np.all(np.diff(mesh.uv[:, :, 1], axis=0) > 0))
        self.assertTrue(np.all(mesh.uv[len(mesh.uv) // 2, :, 1] == 0))
        y, x, uv = _raster(mesh.vertices, mesh.uv, self.canvas.shape[:2])
        field = np.full(self.canvas.shape[:2], np.nan)
        field[y, x] = uv[:, 1]
        path = np.r_[field[70, 15:70], field[70:126, 70]]
        self.assertTrue(np.isfinite(path).all())
        self.assertTrue((np.diff(path) >= -1e-5).all())
        self.assertLess(np.diff(path).max(), 0.08)

    def test_joint_connected_both_directions_and_no_holes(self):
        for angle in range(-120, 121, 15):
            rad = np.deg2rad(angle)
            self.joints[2] = self.joints[1] + 55 * np.array([np.cos(rad), np.sin(rad)])
            self.canvas.fill(0)
            mesh = limb_mesh(self.joints, self.widths, True)
            self.assertIsNotNone(mesh)
            self.assertTrue(
                skin_limb(self.canvas, mesh, self.widths, self.stripes, fade_root=False, calf=True)
            )
            alpha = self.canvas[:, :, 3]
            for x, y in np.rint(self.joints).astype(int):
                self.assertGreater(alpha[y, x], 0.9)
            contours, _ = cv2.findContours(np.uint8(alpha > 0.5), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            self.assertEqual(len(contours), 1, angle)
            self.assertTrue(np.all(self.canvas[:, :, :3] <= alpha[:, :, None] + 1e-6))

    def test_clipping_and_premultiplied_overlay(self):
        self.canvas[:] = [0, 0.1, 0.2, 0.25]
        self.joints[:, 0] -= 65
        _limb(self.canvas, self.joints, self.widths, self.stripes, fade_root=True)
        self.assertAlmostEqual(self.canvas[70, 0, 3], 1.0)
        self.assertAlmostEqual(self.canvas[70, -1, 3], 0.25)
        prev = self.canvas.copy()
        _limb(self.canvas, self.joints - 500, self.widths, self.stripes)
        np.testing.assert_array_equal(self.canvas, prev)

    def test_compression_fades_before_fallback(self):
        weights = []
        for length in range(26, 14, -1):
            self.joints[2, 1] = 70 + length
            mesh = limb_mesh(self.joints, self.widths, False)
            weights.append(mesh.weight if mesh else 0.0)
            self.canvas.fill(0)
            _limb(self.canvas, self.joints, self.widths, self.stripes)
            self.assertAlmostEqual(self.canvas[70, 75, 3], 1.0)
        self.assertEqual(weights[0], 1.0)
        self.assertEqual(weights[-1], 0.0)
        self.assertTrue(np.all(np.diff(weights) <= 0))
        self.assertLess(np.max(-np.diff(weights)), 0.5)

    def test_degenerate_and_tiny_projections(self):
        for end, width in [([75, 70], 8.0), ([15, 70], 8.0), ([75, 125], 3.0)]:
            self.joints[2] = end
            self.widths[1] = width
            self.assertIsNone(limb_mesh(self.joints, self.widths, False))
            self.canvas.fill(0)
            _limb(self.canvas, self.joints, self.widths, self.stripes)
            self.assertTrue(np.isfinite(self.canvas).all())
            self.assertAlmostEqual(self.canvas[70, 75, 3], 1.0)
