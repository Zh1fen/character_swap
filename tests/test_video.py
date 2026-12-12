import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe

from core.people import Person, _detect_batch, video_people
from core.video import (
    _analyze_frames,
    _background,
    _shots,
    decode,
    encode,
    replace_video,
)
from core.video_cache import VideoAnalysisCache
from core.vision import Pose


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

        def detect(frames, *args, **kwargs):
            for frame in frames:
                seen.append(round(frame.mean() / 4))
                yield [] if len(seen) == 10 else [person]

        with TemporaryDirectory() as directory:
            src, dst = Path(directory) / "src.mp4", Path(directory) / "dst.mp4"
            encode(src, iter(frames), 25, get_ffmpeg_exe())
            progress = []
            with (
                patch("core.video.segmentation_backend", return_value="test"),
                patch("core.video.video_people", side_effect=detect),
                patch("core.video.role_renderer"),
                patch("core.video.render_swap", side_effect=lambda rgb, *a, **kw: SimpleNamespace(repaired=rgb)),
            ):
                info = replace_video(src, dst, "", "cpu", follow=False, quality=False,
                                     start=0, duration=None, progress=lambda **kw: progress.append(kw))
            self.assertEqual(seen, list(range(55)))
            for key in ("analyzed", "processed"):
                self.assertEqual([p[key] for p in progress if key in p], list(range(1, 56)))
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

    def test_pipeline_orders_partial_batches_and_empty_frames(self):
        frames = [np.full((16, 24, 3), i, np.uint8) for i in range(7)]
        events = []

        def detect(batch, device):
            events.append(("batch", len(batch)))
            return [([1] if rgb[0, 0, 0] != 3 else [], []) for rgb in batch]

        def start(rgb, *args):
            events.append(("start", int(rgb[0, 0, 0])))
            return [int(rgb[0, 0, 0])], []

        def finish(rgb, people, *args):
            events.append(("finish", int(rgb[0, 0, 0])))
            return people

        with (
            patch("core.people._detect_batch", side_effect=detect),
            patch("core.people._start_poses", side_effect=start),
            patch("core.people._finish_poses", side_effect=finish),
        ):
            self.assertEqual(list(video_people(frames, "cuda", "sam2")), [[0], [1], [2], [], [4], [5], [6]])
        self.assertEqual([size for name, size in events if name == "batch"], [3, 3, 1])
        self.assertLess(events.index(("start", 2)), events.index(("finish", 0)))

    def test_detection_retries_single_frames_only_on_batch_oom(self):
        import torch

        def predict(images):
            if len(images) > 1:
                raise torch.cuda.OutOfMemoryError("test")
            return [int(images[0][0, 0, 0])]

        frames = [np.full((8, 8, 3), i, np.uint8) for i in range(3)]
        with (
            patch("core.people._detector", return_value=(lambda im: torch.tensor(np.array(im)), predict, {})),
            patch("core.people._filter_boxes", side_effect=lambda rgb, pred, ids: pred),
        ):
            self.assertEqual(_detect_batch(frames, "cpu"), [0, 1, 2])

    def test_cached_groups_keep_accessories_empty_frames_and_frame_order(self):
        cache = VideoAnalysisCache()
        frames = [np.full((13, 17, 3), i, np.uint8) for i in range(3)]
        mask = np.zeros((13, 17), bool)
        mask[1:10, 3:14] = True
        bag = np.zeros_like(mask)
        bag[4:9, :5] = True
        pose = Pose({"nose": np.array([4., 5.])}, {})
        group = (Person((3, 1, 14, 10), mask, pose, bag),)
        cache.put(cache.key(frames[0], "cpu", "sam2"), group)
        cache.put(cache.key(frames[2], "cpu", "sam2"), ())
        with patch("core.video.video_people", return_value=iter([group])) as detect:
            output = list(_analyze_frames(frames, "cpu", "sam2", cache))
        self.assertEqual([hit for _, hit in output], [True, False, True])
        self.assertEqual(output[2][0], ())
        np.testing.assert_array_equal(detect.call_args.args[0], [frames[1]])
        restored = output[0][0][0]
        np.testing.assert_array_equal(restored.mask, mask)
        np.testing.assert_array_equal(restored.worn, bag)
        np.testing.assert_array_equal(restored.pose.xy["nose"], pose.xy["nose"])
        self.assertIsNone(cache.get(cache.key(frames[0], "cpu", "sam3")))
        self.assertIsNone(cache.get(cache.key(frames[0].reshape(17, 13, 3), "cpu", "sam2")))

    def test_cache_evicts_oldest_and_skips_oversize_items(self):
        cache = VideoAnalysisCache(max_frames=2)
        keys = [cache.key(np.array([[[i]]]), "cpu", "sam2") for i in range(3)]
        cache.put(keys[0], ())
        cache.put(keys[1], ())
        self.assertEqual(cache.get(keys[0]), ())
        cache.put(keys[2], ())
        self.assertIsNone(cache.get(keys[1]))
        self.assertEqual(cache.get(keys[0]), ())
        tiny = VideoAnalysisCache(budget=8)
        tiny.put(keys[0], ())
        self.assertEqual(tiny.used, 0)
