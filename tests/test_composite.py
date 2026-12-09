import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from core.articulation import _lock_sole
from core.characters import BUILTINS, character_preview, draw_character
from core.composite import render_swap, stack_roles
from core.materials import place_material, render_material
from core.people import _foot_contacts, _merge_pose, find_people
from core.vision import JOINTS, Pose


class CompositeTests(unittest.TestCase):
    def test_combine_people_repairs_both_masks_and_layers_nearer_on_top(self):
        photo = np.full((28, 28, 3), 100, np.uint8)
        far = np.zeros((28, 28, 4), np.uint8)
        near = np.zeros_like(far)
        far[8:15, 8:13] = [205, 30, 0, 255]
        near[12:18, 11:18] = [0, 60, 230, 255]
        old = np.zeros((28, 28), dtype=bool)
        old[7:15, 7:13] = True
        old[12:19, 11:19] = True
        role = stack_roles((far, near), old.shape)
        np.testing.assert_array_equal(role[12, 11], [0, 60, 230, 255])
        result = render_swap(photo, old, role, margin=0, repair=lambda rgb, mask: np.full_like(rgb, 150))
        self.assertEqual(int(result.repaired[7, 7, 0]), 150)
        self.assertEqual(int(result.repaired[18, 18, 0]), 150)
        self.assertEqual(int(result.repaired[5, 5, 0]), 100)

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

    def test_reference_background_is_only_used_inside_exposed_gap(self):
        photo = np.full((20, 20, 3), 100, np.uint8)
        old = np.zeros((20, 20), bool)
        old[6:14, 6:14] = True
        role = np.zeros((20, 20, 4), np.uint8)

        def restore(image, removal):
            np.testing.assert_array_equal(removal, old)
            return np.full_like(image, 210)

        result = render_swap(photo, old, role, margin=0, repair=restore)
        np.testing.assert_array_equal(result.repaired[old], 210)
        np.testing.assert_array_equal(result.repaired[~old], 100)


class MaterialTests(unittest.TestCase):
    def test_builtin_previews_load(self):
        for role in BUILTINS:
            self.assertEqual(character_preview(role).size, (240, 258))

    def test_static_mode_preserves_aspect_ratio_and_aligns_bottom(self):
        rgba = np.zeros((60, 80, 4), np.uint8)
        rgba[5:55, 20:60] = [80, 180, 220, 255]
        person = np.zeros((160, 200), dtype=bool)
        person[20:120, 70:145] = True
        xy = {"left_hip": np.array([110, 70]), "right_hip": np.array([100, 70])}
        layer = place_material(rgba, person, Pose(xy, {}))
        yy, xx = np.nonzero(layer[:, :, 3] > 128)
        self.assertLessEqual(abs(yy.max() - 119), 1)
        self.assertAlmostEqual((xx.max() - xx.min() + 1) / (yy.max() - yy.min() + 1), .8, delta=.02)

    def test_static_mode_accepts_an_occluded_person_with_no_pose(self):
        rgba = np.full((50, 35, 4), 255, np.uint8)
        person = np.zeros((100, 100), dtype=bool)
        person[35:75, 54:74] = True
        layer = place_material(rgba, person, None)
        yy, xx = np.nonzero(layer[:, :, 3] > 128)
        self.assertLessEqual(abs(np.median(xx) - 63.5), 1)
        self.assertLessEqual(abs(yy.max() - 74), 1)

    def test_transparent_custom_role_with_sidecar(self):
        coordinates = [
            (93, 39), (110, 67), (76, 67), (123, 83), (63, 83),
            (142, 104), (44, 104), (107, 116), (79, 116), (111, 150),
            (75, 150), (116, 180), (70, 180),
        ]
        points = {name: np.array(xy, dtype=np.float32) for name, xy in zip(JOINTS, coordinates, strict=True)}
        pose = Pose(points, dict.fromkeys(JOINTS, 0.0))
        target = Pose({
            **points,
            "left_elbow": np.array([146, 49]),
            "left_wrist": np.array([158, 25]),
            "right_elbow": np.array([54, 52]),
            "right_wrist": np.array([18, 54]),
        }, pose.z)
        size = (200, 200)
        sprite = draw_character(pose, size, BUILTINS[0])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "local.png"
            Image.fromarray(sprite).save(path)
            path.with_suffix(".json").write_text(
                json.dumps({name: (xy / 199).tolist() for name, xy in points.items()}), encoding="utf-8"
            )
            result = render_material(path, target, size, "cpu")
        self.assertEqual(result.shape, (200, 200, 4))
        self.assertGreater(np.count_nonzero(result[:, :, 3] > 220), 1000)
        self.assertEqual(result[0, 0, 3], 0)
        for joint in ("left_elbow", "left_wrist", "right_elbow", "right_wrist"):
            x, y = target.xy[joint]
            self.assertGreater(result[y, x, 3], 220, joint)
        x, y = np.int32(points["left_wrist"])
        self.assertEqual(result[y, x, 3], 0)


class PeopleTests(unittest.TestCase):
    def test_wholebody_recovers_rear_orientation_when_reference_swaps_sides(self):
        coordinates = [
            (50, 15), (30, 30), (70, 30), (25, 45), (75, 45), (22, 56), (78, 56),
            (40, 70), (60, 70), (38, 85), (62, 85), (37, 107), (64, 107),
        ]
        points = {key: np.array(xy) for key, xy in zip(JOINTS, coordinates, strict=True)}
        swapped = {
            name: points[name.replace("left_", "right_") if name.startswith("left_")
                         else name.replace("right_", "left_")]
            for name in JOINTS
        }
        depth = dict.fromkeys(JOINTS, 0.)
        depth["right_wrist"] = .2
        pose = _merge_pose(points, Pose(swapped, depth))
        self.assertEqual(pose.estimator, "rtmw-l")
        self.assertTrue(pose.back_facing)
        self.assertEqual(pose.z["left_wrist"], .2)

    def test_only_grounded_foot_gets_a_contact_and_sole_aligns(self):
        xy = {name: np.array([50., 20.]) for name in JOINTS}
        xy.update({name: np.array(value) for name, value in {
            "left_hip": (40, 65), "right_hip": (60, 65),
            "left_knee": (40, 90), "right_knee": (70, 105),
            "left_ankle": (40, 109), "right_ankle": (55, 86),
            "left_heel": (39, 111), "left_toe": (44, 113),
            "right_heel": (55, 87), "right_toe": (52, 88),
        }.items()})
        mask = np.zeros((128, 100), bool)
        mask[109:114, 37:47] = True
        contacts = _foot_contacts(Pose(xy, {}), mask).xy
        self.assertIn("left_contact", contacts)
        self.assertNotIn("right_contact", contacts)
        foot = np.zeros((128, 100, 4), np.float32)
        foot[103:109, 38:45, 3] = 1
        placed, _ = _lock_sole(foot, contacts["left_contact"], 45.)
        self.assertAlmostEqual(np.nonzero(placed[:, :, 3] > .45)[0].max(), 113, delta=1)

    def test_separate_masks_keep_people_without_complete_keypoints(self):
        image = np.zeros((70, 90, 3), np.uint8)
        near = np.zeros((70, 90), bool)
        far = np.zeros_like(near)
        near[15:58, 12:34] = True
        far[8:44, 56:72] = True
        boxes = [(12, 15, 34, 58), (56, 8, 72, 44), (12, 15, 34, 58)]
        with (
            patch("core.people.segmentation_backend", return_value="sam3"),
            patch("core.people._boxes", return_value=boxes),
            patch("core.people._mask_prompts", return_value=(near, far, near)),
            patch("core.people._local_pose", return_value=None),
        ):
            people, count = find_people(image, "cpu")
        self.assertEqual(count, 3)
        self.assertEqual(len(people), 2)
        self.assertTrue(all(person.pose is None for person in people))
        np.testing.assert_array_equal(people[0].mask, far)
        np.testing.assert_array_equal(people[1].mask, near)


if __name__ == "__main__":
    unittest.main()
