import unittest

import numpy as np

from core import naiwa3d, sculpt
from core.vision import Pose


class SculptTest(unittest.TestCase):
    def test_bind_and_rotation(self):
        rest, f = sculpt.pose_skin(np.eye(3), [], np.eye(3), None)
        self.assertGreater(len(rest), 100000)
        self.assertTrue(f.min() >= 0 and f.max() < len(rest))
        self.assertTrue(np.isfinite(rest).all())
        rot = naiwa3d.yaw(0.83)
        posed, _ = sculpt.pose_skin(rot, [], np.eye(3), None)
        np.testing.assert_allclose(rest[:, :3] @ rot.T, posed[:, :3], atol=2e-6)

    def test_full_body(self):
        xy = {"nose": np.array([96.0, 26.0])}
        for side, sign in [("left", 1), ("right", -1)]:
            for name, x, y in [
                ("shoulder", 21, 55),
                ("elbow", 39, 72),
                ("wrist", 60, 33),
                ("hip", 14, 100),
                ("knee", 20, 125),
                ("ankle", 28, 160),
            ]:
                xy[side + "_" + name] = np.array([96.0 + x * sign, float(y)])
        pose = Pose(xy, {})
        v, f, *_ = naiwa3d._pose_mesh(pose, carved=True)
        self.assertTrue(np.isfinite(v).all())
        self.assertEqual(f.max(), len(v) - 1)
        image = naiwa3d.render((192, 192), pose, carved=True)
        self.assertGreater(np.count_nonzero(image[:, :, 3]), 4000)
        self.assertGreater(image[33, 156, 3], 0)
        new = naiwa3d.render((192, 192), pose, sculta=True)
        self.assertGreater(new[33, 156, 3], 0)
        self.assertFalse(np.array_equal(image, new))

    def test_sculta_skin(self):
        v, f = sculpt.pose_skin(np.eye(3), [], np.eye(3), None, sculta=True)
        self.assertGreater(len(v), 100000)
        self.assertTrue(f.min() >= 0 and f.max() < len(v))
        self.assertTrue(np.isfinite(v).all())
        np.testing.assert_allclose(np.linalg.norm(v[:, 3:6], axis=1), 1, atol=1e-5)
        for sign in (-1, 1):
            iris = (
                (v[:, 1] < -0.61)
                & (v[:, 2] > 0.40)
                & (v[:, 0] * sign > 0)
                & (v[:, 7] > v[:, 6] + 0.08)
            )
            self.assertGreater(iris.sum(), 100)
        edges = np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        self.assertTrue((counts == 2).all())
