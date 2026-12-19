import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import trimesh

from core import naiwa3d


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
