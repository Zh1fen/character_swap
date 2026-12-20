import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import trimesh

from core import naiwa3d
from core.video import _smooth_yaw
from core.vision import Pose


class Naiwa3DTest(unittest.TestCase):
    def test_turn(self):
        front = naiwa3d.render((240, 258))
        back = naiwa3d.render((240, 258), angle=np.pi)
        for view in (front, back):
            self.assertEqual(view.shape, (258, 240, 4))
            self.assertEqual(view[0, 0, 3], 0)
            self.assertEqual(view[128, 120, 3], 255)
        # 正面奶白色腹斑，背面为金黄色。
        self.assertGreater(int(front[128, 120, 2]), int(back[128, 120, 2]) + 60)

    def test_export(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "naiwa.glb"
            naiwa3d.export_glb(path)
            mesh = trimesh.load_mesh(path, process=False)
            vertices, faces, _, _ = naiwa3d.model()
            self.assertEqual(len(mesh.vertices), len(vertices))
            self.assertEqual(len(mesh.faces), len(faces))
            self.assertTrue(np.isfinite(mesh.vertices).all())
            self.assertGreater(np.ptp(mesh.vertices[:, 2]), 1.0)

    def test_turn_transition(self):
        xy = {"nose": np.array([0.0, -1.0])}
        for sign, side in [(1, "left"), (-1, "right")]:
            for name, y in [("shoulder", 0.0), ("hip", 1.0), ("wrist", 1.0)]:
                xy[side + "_" + name] = np.array([sign * 0.4, y])
        front = Pose(xy, {})
        rear = Pose(xy, {}, back_facing=True)
        angles = _smooth_yaw([front] * 6 + [rear] * 6)
        self.assertAlmostEqual(angles[0], 0.0)
        self.assertAlmostEqual(angles[-1], np.pi)
        self.assertLess(np.max(np.abs(np.diff(angles))), 1.0)

    def test_rotation_preserves_shape(self):
        v, _, _, _ = naiwa3d.model()
        turned, _, _, _ = naiwa3d.model(angle=0.71)
        np.testing.assert_allclose(
            v[:, :3] @ naiwa3d.yaw(0.71).T, turned[:, :3], atol=2e-5
        )
