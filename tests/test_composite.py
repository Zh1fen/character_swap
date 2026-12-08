import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from core.characters import BUILTINS, character_preview, draw_character
from core.composite import render_swap
from core.materials import render_material
from core.vision import JOINTS, Pose


class CompositeTests(unittest.TestCase):
    def test_only_exposed_original_pixels_change(self):
        photo = np.full((44, 44, 3), 100, np.uint8)
        photo[10:34, 10:34] = [245, 30, 20]
        old = np.zeros((44, 44), bool)
        old[10:34, 10:34] = True
        role = np.zeros((44, 44, 4), np.uint8)
        role[8:36, 16:28] = [25, 55, 230, 255]
        result = render_swap(photo, old, role, margin=0)
        self.assertEqual(int(result.exposed.sum()), 24 * 12)
        np.testing.assert_array_equal(result.repaired[~result.exposed], result.direct[~result.exposed])
        self.assertLess(np.mean(result.repaired[result.exposed, 0]), 115)
        self.assertEqual(result.direct[14, 12, 0], 245)

    def test_complete_cover_has_no_exposed_gap(self):
        photo = np.full((20, 20, 3), 100, np.uint8)
        old = np.zeros((20, 20), bool)
        old[6:14, 6:14] = True
        role = np.full((20, 20, 4), 255, np.uint8)
        result = render_swap(photo, old, role)
        self.assertFalse(result.exposed.any())
        np.testing.assert_array_equal(result.repaired, result.direct)


class MaterialTests(unittest.TestCase):
    def test_builtin_previews_load(self):
        for role in BUILTINS:
            self.assertEqual(character_preview(role).size, (240, 258))

    def test_transparent_custom_role_with_sidecar(self):
        coordinates = [
            (93, 39), (110, 67), (76, 67), (123, 83), (63, 83),
            (142, 104), (44, 104), (107, 116), (79, 116), (111, 150),
            (75, 150), (116, 180), (70, 180),
        ]
        points = {name: np.array(xy, dtype=np.float32) for name, xy in zip(JOINTS, coordinates, strict=True)}
        pose = Pose(points, dict.fromkeys(JOINTS, 0.0))
        size = (200, 200)
        sprite = draw_character(pose, size, BUILTINS[0])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "local.png"
            Image.fromarray(sprite).save(path)
            path.with_suffix(".json").write_text(
                json.dumps({name: (xy / 199).tolist() for name, xy in points.items()}), encoding="utf-8"
            )
            result = render_material(path, pose, size, "cpu")
        self.assertEqual(result.shape, (200, 200, 4))
        self.assertGreater(np.count_nonzero(result[:, :, 3] > 220), 1000)
        self.assertEqual(result[0, 0, 3], 0)


if __name__ == "__main__":
    unittest.main()
