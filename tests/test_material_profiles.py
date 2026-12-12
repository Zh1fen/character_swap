import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

from core.articulation import _clean_plate, _strip_texture, render_rig
from core.materials import _paper_alpha, _rig_settings, load_material, load_rig
from core.vision import ROOT


class MaterialProfileTests(unittest.TestCase):
    def test_paper_removal_preserves_white_clothing(self):
        rgb = np.full((64, 48, 3), 255, np.uint8)
        rgb[10:50, 8:40] = [160, 112, 80]
        rgb[20:40, 18:30] = 255
        alpha = _paper_alpha(rgb)
        self.assertEqual(alpha[30, 24], 255)
        self.assertEqual(alpha[1, 20], 0)
        with self.assertRaises(ValueError):
            _paper_alpha(np.full_like(rgb, 255))

    def test_rig_works_without_private_png_and_rejects_name_collision(self):
        profile = json.loads((ROOT / "core/rig_profiles/genshen.json").read_text())
        with TemporaryDirectory() as folder:
            path = Path(folder) / "genshen.png"
            photo = Image.new("RGB", (216, 288), "white")
            photo.paste("#ad6726", (20, 10, 196, 280))
            photo.save(path)
            self.assertIsNone(_rig_settings(path))
            profile["sha256"] = sha256(path.read_bytes()).hexdigest()
            path.with_suffix(".rig.json").write_text(json.dumps(profile))
            with patch("core.materials.estimate_pose", side_effect=AssertionError):
                rgba, pose = load_material(path, "cpu")
                _, keep_pose = load_material(path, "cpu", need_pose=False)
            self.assertIsNone(keep_pose)
            self.assertTrue(pose.has_legs)
            rig = load_rig(path, rgba, pose)
            self.assertTrue(rig.fitted)
            self.assertGreater(rig.panels[:, :, 3].sum(), 0)
            self.assertEqual(len(rig.terminals), 4)
            layer = render_rig(rig, pose, photo.size)
            self.assertGreater(layer[:, :, 3].sum(), 0)
            self.assertEqual(layer[0, 0, 3], 0)

    def test_strip_uses_marked_endpoints_and_middle_section(self):
        pixels = np.zeros((32, 32, 4), np.uint8)
        pixels[14, 4:11] = [33, 55, 170, 255]
        rows = [[0, 1, 0, 11, 0], [1, 4, 14, 10, 14], [2, 9, 29, 19, 29]]
        tex = _strip_texture(pixels, rows, np.ones(2))
        np.testing.assert_allclose(tex[128, 40] * 255, [33, 55, 170])
        with self.assertRaises(ValueError):
            _strip_texture(pixels, rows[::-1], np.ones(2))

    def test_cleanup_excludes_other_layers_and_does_not_mutate_input(self):
        pixels = np.full((60, 60, 4), 255, np.uint8)
        mask = np.zeros((60, 60), np.uint8)
        mask[10:50, 10:50] = 255
        pixels[mask > 0, :3] = [30, 40, 50]
        pixels[20:36, 20:36, :3] = 190
        cloth = _clean_plate(pixels, np.ones(2), [[[18, 18], [38, 18], [38, 38], [18, 38]]], mask)
        np.testing.assert_array_equal(cloth[28, 28, :3], [30, 40, 50])
        np.testing.assert_array_equal(pixels[28, 28, :3], 190)
        np.testing.assert_array_equal(cloth[mask == 0], pixels[mask == 0])
