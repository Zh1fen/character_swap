import unittest

import numpy as np

from core.lighting import Light, LightMeter, ground_shadow, measure, shade


class LightingTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((96, 128, 3), 90, np.uint8)
        self.mask = np.zeros(self.frame.shape[:2], bool)

    def test_exclude_foreground_and_saturated_background_tint(self):
        self.mask[12:80, 40:80] = True
        self.frame[:] = (35, 180, 20)
        self.frame[self.mask] = (255, 250, 230)
        light = measure(self.frame, self.mask)
        self.frame[self.mask] = 0
        other = measure(self.frame, self.mask)
        np.testing.assert_allclose(light.gain, other.gain)
        np.testing.assert_allclose(light.gain, light.gain[0])
        self.assertAlmostEqual(light.lateral, 0)

    def test_side_light_ignores_vertical_gradient(self):
        self.frame[:, 64:] = 210
        self.assertGreater(measure(self.frame, self.mask).lateral, 0)
        self.assertLess(measure(self.frame[:, ::-1], self.mask).lateral, 0)
        self.frame[:48] = 220
        self.frame[48:] = 60
        self.assertAlmostEqual(measure(self.frame, self.mask).lateral, 0)

    def test_exposure_hold_and_smoothing(self):
        meter = LightMeter(25)
        covered = ~self.mask
        self.assertIsNone(meter.sample(self.frame, covered))
        first = meter.sample(self.frame, self.mask)
        self.frame[:] = 240
        self.assertIs(meter.sample(self.frame, covered), first)
        second = meter.sample(self.frame, self.mask)
        fresh = LightMeter(25).sample(self.frame, self.mask)
        self.assertTrue(np.all(first.gain < second.gain))
        self.assertTrue(np.all(second.gain < fresh.gain))

    def test_shading_preserves_alpha_and_highlight_detail(self):
        canvas = np.zeros((120, 120, 4), np.float32)
        canvas[10:110, 10:110] = [.99, .6, .4, 1.]
        canvas[10:13, 10:110] *= .3
        before = canvas.copy()
        shade(canvas, 90, Light(np.ones(3, np.float32) * 1.06, .9, 1.))
        np.testing.assert_array_equal(canvas[:, :, 3], before[:, :, 3])
        self.assertTrue(np.all(canvas[:, :, :3] <= canvas[:, :, 3:]))
        self.assertLess(canvas[:, :, 0].max(), 1.)
        self.assertGreater(canvas[60, 93, 1], canvas[60, 26, 1])

    def test_shadow_respects_contact_and_subject(self):
        canvas = np.zeros((120, 180, 4), np.float32)
        canvas[100, 100] = [.4, .2, .1, 1]
        original = canvas.copy()
        light = Light(np.ones(3), .85, 1.)
        ground_shadow(canvas, [((20, 121), 1.)], 60, light)
        np.testing.assert_array_equal(original, canvas)
        ground_shadow(canvas, [((100, 100), 1.), ((20, 55), 1.)], 60, light)
        np.testing.assert_array_equal(canvas[100, 100], original[100, 100])
        self.assertEqual(canvas[55, 20, 3], 0.)
        self.assertGreater(canvas[100, 85, 3], canvas[100, 115, 3])
        self.assertGreater(canvas[100, 99, 3], canvas[100, 85, 3])
