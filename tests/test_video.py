import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe

from core.video import _background, _shots, decode, encode, replace_video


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

    def test_whole_video_retains_all_frames_in_order_and_native_rate(self):
        # 用亮度标记帧号，覆盖多批处理和一帧未检出人物的情况。
        frames = [np.full((32, 48, 3), i * 4, np.uint8) for i in range(55)]
        seen = []
        person = SimpleNamespace(removal=np.zeros((32, 48), np.uint8), pose=None)

        def detect(frame, *args, **kwargs):
            seen.append(round(frame.mean() / 4))
            return ([], 0) if len(seen) == 10 else ([person], 1)

        with TemporaryDirectory() as directory:
            src, dst = Path(directory) / "src.mp4", Path(directory) / "dst.mp4"
            encode(src, iter(frames), 25, get_ffmpeg_exe())
            with (
                patch("core.video.segmentation_backend", return_value="test"),
                patch("core.video.find_people", side_effect=detect),
                patch("core.video.role_renderer"),
                patch("core.video.render_swap", side_effect=lambda rgb, *a, **kw: SimpleNamespace(repaired=rgb)),
            ):
                info = replace_video(src, dst, "", "cpu", follow=False, quality=False,
                                     start=0, duration=None, progress=lambda **kw: None)
            self.assertEqual(seen, list(range(55)))
            self.assertEqual(info["frames"], 55)
            self.assertEqual(info["empty_frames"], 1)
            self.assertEqual(info["fps"], 25)
            self.assertAlmostEqual(info["duration"], 2.2)
            output = list(decode(dst, 0, None))
            self.assertEqual(len(output), 55)
            np.testing.assert_allclose([f.mean() for f in output], np.arange(55) * 4, atol=4)
            self.assertEqual(len(list(decode(dst, 1, None))), 30)

    def test_clip_and_explicit_sampling(self):
        with TemporaryDirectory() as directory:
            src = Path(directory) / "src.mp4"
            frames = (np.full((24, 24, 3), i * 5, np.uint8) for i in range(48))
            encode(src, frames, 24, get_ffmpeg_exe())
            clip = list(decode(src, 1, .5))
            self.assertEqual(len(clip), 12)
            self.assertAlmostEqual(clip[0].mean(), 120, delta=2)
            self.assertAlmostEqual(clip[-1].mean(), 175, delta=2)
            self.assertEqual(len(list(decode(src, 0, None, 12))), 24)
