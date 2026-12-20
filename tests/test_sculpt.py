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
