import json
import unittest
from dataclasses import replace

import cv2
import numpy as np

from core.articulation import Rig, _body_layer
from core.turning import build_turn_map
from core.vision import ROOT, Pose


class TurningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 用不对称的单眼纹理代替本地素材，以便在干净的检出目录中测试。
        cls.settings = json.loads((ROOT / "core/rig_profiles/dot-naiwa-0204.json").read_text())["turn"]
        xy = {
            "nose": (254, 100),
            "left_shoulder": (280, 200),
            "right_shoulder": (120, 200),
            "left_hip": (248, 442),
            "right_hip": (152, 442),
        }
        cls.pose = Pose({k: np.array(v, float) for k, v in xy.items()}, {})
        plate = np.zeros((530, 400, 4), np.float32)
        cv2.rectangle(plate, (148, 28), (290, 246), (1, 0.8, 0.1, 1), -1)
        cv2.ellipse(plate, (200, 338), (144, 151), 0, 0, 360, (1, 0.8, 0.1, 1), -1)
        cv2.circle(plate, (216, 66), 11, (0, 0, 0, 1), -1)
        turn = build_turn_map(plate, cls.pose, cls.settings, 1.0)
        cls.rig = Rig(plate, cls.pose, {}, {}, {}, 1, rear_torso=plate.copy(), turn=turn)

    def test_frontal_map_is_symmetric_and_does_not_mutate(self):
        yy, xx = np.mgrid[-150:-120, -60:61].astype(np.float32)
        front = self.rig.turn.project(xx, yy, 0.0)
        np.testing.assert_allclose(front, front[:, ::-1], atol=1e-4)
        angled = self.rig.turn.project(xx, yy, 0.9)
        self.assertGreater(np.abs(angled - front).mean(), 1)
        np.testing.assert_array_equal(front, self.rig.turn.project(xx, yy, 0.0))

    def test_two_pupils_turn_without_mirror_jump_or_stray_pixels(self):
        centers = []
        for amount in np.linspace(-0.18, 0.18, 25):
            pose = replace(
                self.pose, turn_score=amount, xy={**self.pose.xy, "nose": np.array([200.0, 100.0])}
            )
            layer = _body_layer(self.rig, pose, (400, 530), False, 1.0)
            alpha = layer[:, :, 3] > 0.5
            self.assertEqual(cv2.connectedComponents(np.uint8(alpha))[0], 2)
            pupils = alpha & (layer[:, :, 0] < 0.2)
            count, _, _, points = cv2.connectedComponentsWithStats(np.uint8(pupils))
            self.assertEqual(count, 3)
            centers.append(points[1:, 0].mean())
        self.assertLess(np.max(np.abs(np.diff(centers))), 6.0)
        self.assertGreater(centers[-1] - centers[0], 15.0)

    def test_edge_coordinates_do_not_interpolate_outside_sentinel(self):
        turn = self.rig.turn
        x = np.array([[184.01, 184.25, 184.75, -184.25]], np.float32)
        # 均在最后一个采样中心之外；过界插值会从图内错误取色。
        uv = turn.project(x, np.zeros_like(x), 0.35)
        self.assertTrue((uv < 0).all())

    def test_rear_bypasses_frontal_projection(self):
        pose = replace(self.pose, back_facing=True, turn_score=0.06)
        active = _body_layer(self.rig, pose, (400, 530), False, 1.0)
        baseline = _body_layer(replace(self.rig, turn=None), pose, (400, 530), False, 1.0)
        np.testing.assert_array_equal(active, baseline)

    def test_invalid_profile_and_empty_mask_rejected(self):
        for settings in ({"bounds": [2, 0, 0, 2]}, {"near_eye": [2, 1, 3]}, {"centerline": []}):
            with self.assertRaises(ValueError):
                build_turn_map(self.rig.torso, self.pose, {**self.settings, **settings}, 1.0)
        with self.assertRaises(ValueError):
            build_turn_map(np.zeros_like(self.rig.torso), self.pose, self.settings, 1.0)
