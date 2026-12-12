import unittest

import numpy as np

from core.video import _background, _shots


class VideoTests(unittest.TestCase):
    def test_batch_overlap_and_scene_cuts_preserve_each_frame_once(self):
        frames = [
            np.full((16, 20, 3), 0 if index < 43 else 255, np.uint8)
            for index in range(90)
        ]
        output = []
        for batch, first, stop in _shots(frames):
            self.assertEqual(len({int(frame[0, 0, 0]) for _, frame in batch}), 1)
            output.extend(index for index, _ in batch[first:stop])
        self.assertEqual(output, list(range(90)))

    def test_background_uses_uncovered_frames(self):
        frames = [np.full((16, 20, 3), value, np.uint8) for value in (23, 91, 170, 166)]
        masks = np.zeros((4, 16, 20), bool)
        masks[:2, 2:6, 3:8] = True
        background = _background(frames, masks)
        np.testing.assert_array_equal(background[4, 6], [166] * 3)
        np.testing.assert_array_equal(background[10, 10], [166] * 3)
