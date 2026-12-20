import unittest
from dataclasses import replace

import numpy as np

from core.softbody import Spring, advance, deform, simulate
from core.vision import Pose


def pose_at(x, y=0.0):
    points = {}
    for side, sign in (("left", 1), ("right", -1)):
        for name, dy in (("shoulder", 0), ("hip", 100)):
            points[f"{side}_{name}"] = np.array([x + sign * 32, y + dy])
    return Pose(points, {})


class SoftBodyTest(unittest.TestCase):
    def test_stop_and_settle(self):
        poses = [pose_at(x) for x in [0] * 4 + list(range(5, 55, 5)) + [50] * 50]
        history = list(simulate(poses, 30))
        lag = np.array([s.offset for s in history])
        self.assertLess(lag[6, 0], -0.02)
        self.assertGreater(lag[16, 0], 0.02)
        self.assertLess(lag[23, 0], 0.0)
        np.testing.assert_allclose(lag[-1], 0, atol=1e-5)
        np.testing.assert_allclose(lag[:, 1], 0)

    def test_overlap_and_cut(self):
        poses = [pose_at(i * i * 0.3) for i in range(40)]
        full = list(simulate(poses, 30))
        overlap = [replace(poses[i], spring=full[i]) for i in range(21, 24)]
        self.assertEqual(list(simulate(overlap + poses[24:], 30)), full[21:])
        self.assertEqual(advance(pose_at(900), full[-1], 30).offset, (0.0, 0.0))

    def test_frame_rates(self):
        def lag(fps):
            poses = [pose_at(34 * np.cos(2 * np.pi * i / fps)) for i in range(fps + 1)]
            return np.array([s.offset[0] for s in simulate(poses, fps)])

        np.testing.assert_allclose(lag(30)[10:], lag(60)[::2][10:], atol=0.012)

    def test_landing(self):
        v = np.array(
            [
                [0.7, 0.54, 0.0, 1, 0, 0],
                [-0.7, 0.54, 0.0, -1, 0, 0],
                [0.0, -0.6, 0.0, 0, 0, 1],
                [0.0, 1.65, 0.0, 0, 0, 1],
            ]
        )
        original = v.copy()
        deform(v, np.eye(3), Spring((0.0, 0.0), offset=(0.0, 0.2)))
        self.assertGreater(v[0, 0] - v[1, 0], 1.5)
        self.assertGreater(v[0, 1], original[0, 1])
        np.testing.assert_array_equal(v[2:], original[2:])
        np.testing.assert_allclose(np.linalg.norm(v[:, 3:6], axis=1), 1.0)
        deform(v, np.eye(3), Spring((0.0, 0.0), offset=(0.15, 0.1)), leg_columns=1)
        np.testing.assert_array_equal(v[2:], original[2:])
