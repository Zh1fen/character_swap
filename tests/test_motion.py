import unittest
from dataclasses import replace

import numpy as np

from core.articulation import _joint_slope, _over_raised_limb, _terminal_direction
from core.people import Person
from core.video import (
    _bridge_pose_gaps,
    _cover_edge_hands,
    _directions,
    _foot_headings,
    _repair_edge_wrists,
    _stabilize,
    _steady_contacts,
)
from core.vision import JOINTS, Pose, facing_score


def skeleton():
    coords = [(50, 15), (62, 30), (38, 30), (70, 45), (30, 45), (80, 54), (20, 54),
              (58, 70), (42, 70), (58, 92), (42, 92), (57, 114), (43, 114)]
    return Pose(dict(zip(JOINTS, np.array(coords, float), strict=True)), dict.fromkeys(JOINTS, 0.))


def moved(pose, **points):
    return replace(pose, xy={**pose.xy, **{k: np.array(v, float) for k, v in points.items()}})


class MotionTests(unittest.TestCase):
    def test_shoe_heading_rejects_noise_and_resets_after_lift(self):
        stance = moved(skeleton(), left_heel=(57, 115), left_contact=(57, 118))
        forward = moved(stance, left_toe=(59, 118))
        turned = moved(stance, left_toe=(48, 118))
        track = [forward, forward, turned, forward, forward, turned, turned, turned]
        headings = _foot_headings(track + [skeleton(), forward, forward])
        self.assertTrue(all(x > 0 for x, _ in headings[:5]))
        self.assertTrue(all(x < 0 for x, _ in headings[5:8]))
        self.assertEqual(headings[8:], [(None, None)] * 3)
        self.assertTrue(all(y is None for _, y in headings))

    def test_shoe_heading_carries_between_windows(self):
        foot = moved(skeleton(), left_contact=(57, 118), left_heel=(57, 115), left_toe=(53, 118))
        history = replace(foot, foot_heading=(-.18, None))
        self.assertLess(_foot_headings([history, foot, foot])[2][0], 0)
        self.assertGreater(_foot_headings([foot, foot, foot])[2][0], 0)

    def test_stance_only_smooths_supported_still_foot(self):
        base = moved(skeleton(), left_contact=(56, 118))
        spike = moved(base, left_contact=(58, 120))
        fixed = _steady_contacts([base, spike, base])[1]
        self.assertLess(fixed.xy["left_contact"][1], 119)
        np.testing.assert_equal(spike.xy["left_contact"], [58, 120])
        for after in (skeleton(), moved(base, left_ankle=(70, 101)), moved(base, left_contact=(65, 119))):
            self.assertIs(_steady_contacts([base, spike, after])[1], spike)

    def test_torso_slope_is_independent_of_joint_order_and_bounded(self):
        down = np.array([0., 1.])
        pose = moved(skeleton(), left_shoulder=(62, 39), right_shoulder=(38, 21))
        swap = moved(pose, left_shoulder=(38, 21), right_shoulder=(62, 39))
        slope = _joint_slope(pose, "shoulder", down)
        # 局部横轴在正立时指向画面左侧，向右下倾斜对应负斜率。
        self.assertAlmostEqual(slope, -.35)
        self.assertEqual(slope, _joint_slope(swap, "shoulder", down))
        narrow = moved(pose, left_shoulder=(50, 39), right_shoulder=(50, 21))
        self.assertEqual(_joint_slope(narrow, "shoulder", down), 0.)

    def test_orientation_holds_through_noise_but_allows_turn(self):
        a = moved(skeleton(), nose=(42, 15))
        b = moved(skeleton(), nose=(58, 15))
        self.assertEqual(_directions([a, a, b, a, a, b, b, b]), [-1] * 5 + [1] * 3)
        self.assertEqual(_directions([replace(a, facing_hint=-1)] + [skeleton()] * 5), [-1] * 6)

    def test_reach_is_secondary_to_face(self):
        left = moved(skeleton(), left_wrist=(42, 41), right_wrist=(29, 40))
        self.assertLess(facing_score(left), -.09)
        self.assertGreater(facing_score(moved(left, nose=(61, 18))), .09)

    def test_short_missing_pose_requires_same_subject_and_mask(self):
        mask = np.ones((128, 100), bool)
        person = Person((10, 8, 90, 120), mask, skeleton())
        gap = replace(person, pose=None)
        bridged = _bridge_pose_gaps([[person], [gap], [gap], [person]])
        self.assertTrue(bridged[1][0].pose.has_legs)
        self.assertIsNone(gap.pose)
        for middle in ([[gap]] * 3, [[gap, person]], [[replace(gap, mask=~mask)]]):
            track = _bridge_pose_gaps([[person], *middle, [person]])
            self.assertIsNone(track[1][0].pose)

    def test_missing_fingertip_follows_moving_wrist(self):
        poses = []
        for i in range(5):
            pose = moved(skeleton(), left_wrist=(75 + 3 * i, 54))
            if i != 2:
                pose = moved(pose, left_fingertip=(83 + 3 * i, 54))
            poses.append(pose)
        middle = _stabilize(poses)[0][2]
        np.testing.assert_allclose(middle.xy["left_fingertip"] - middle.xy["left_wrist"], [8., 0.])

    def test_collapsed_wrist_near_edge_only(self):
        a = moved(skeleton(), left_elbow=(84, 47), left_wrist=(97, 45))
        b = moved(a, left_wrist=(85, 46))
        c = moved(a, left_wrist=(95, 37))
        fixed = _repair_edge_wrists([a, b, c], (128, 100))[1]
        np.testing.assert_array_equal(fixed.xy["left_wrist"], [96, 41])
        self.assertIs(_repair_edge_wrists([a, b, c], (128, 200))[1], b)
        mask = np.zeros((128, 100), np.uint8)
        _cover_edge_hands(mask, fixed)
        self.assertTrue(mask[41, 96])
        self.assertFalse(mask[10, 10])

    def test_foreshortened_foot_is_shorter_than_side_view(self):
        ankle = np.array([40., 80.])
        axis, scale = _terminal_direction(ankle + (0, 13), ankle, ankle, 50, True, np.array([8., 4.]))
        self.assertGreater(axis[0], 0)
        self.assertLess(abs(axis[1]), abs(axis[0]))
        self.assertLess(scale, 1.)

    def test_arm_shadow_respects_body_alpha(self):
        body = np.zeros((40, 40, 4), np.float32)
        body[8:32, 10:30] = 1
        arm = np.zeros_like(body)
        arm[16:20, 1:22] = [.8, .7, .2, 1.]
        _over_raised_limb(body, arm, 45)
        self.assertLess(body[20, 15, 0], 1.)
        self.assertEqual(body[20, 15, 3], 1.)
        np.testing.assert_equal(body[20, 3], 0.)
