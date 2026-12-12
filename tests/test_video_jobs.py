"""在进程内测试工作台队列，不占用推理卡。"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
from unittest.mock import patch

from fastapi.testclient import TestClient

import app


class VideoJobTests(unittest.TestCase):
    def test_duplicate_example_reuses_active_and_completed_job(self):
        started, release = Event(), Event()

        def render(source, destination, *args, **kwargs):
            started.set()
            release.wait(4)
            destination.write_bytes(b"test")
            return {"segmenter": "sam2", "frames": 1}

        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "sample.mp4"
            source.write_bytes(b"video")
            role = Path(tmp) / "role.png"
            role.write_bytes(b"sprite")
            with (
                patch.dict(app.VIDEO_EXAMPLES, {"sample": {"original": source}}),
                patch("app.artwork_path", return_value=role),
                patch("app.segmentation_backend", return_value="sam2"),
                patch("app.replace_video", side_effect=render) as run,
                TestClient(app.create_app("cpu")) as client,
            ):
                fields = {"example": "sample", "role": role.name}

                def submit(**changes):
                    response = client.post("/api/replace-video", data={**fields, **changes})
                    self.assertEqual(response.status_code, 202)
                    return response.json()

                first = submit()["job"]
                try:
                    self.assertTrue(started.wait(3))
                    self.assertEqual(submit(), {"job": first, "reused": "running"})
                finally:
                    release.set()
                self.wait_for_job(client, first)
                self.assertEqual(submit(), {"job": first, "reused": "complete"})
                self.assertEqual(run.call_count, 1)
                self.assertEqual(client.get(first + "/result.mp4").content, b"test")
                for change in ({"mode": "keep"}, {"start": "1"}, {"duration": "2"}, {"repair": "telea"}):
                    other = submit(**change)["job"]
                    self.assertNotEqual(other, first)
                    self.wait_for_job(client, other)
                role.with_suffix(".json").write_text("{}")
                changed = submit()["job"]
                self.assertNotEqual(changed, first)
                self.wait_for_job(client, changed)

    def test_uploads_do_not_share_job_urls(self):
        with (
            patch("app.replace_video", return_value={"frames": 1, "segmenter": "sam2"}),
            TestClient(app.create_app("cpu")) as client,
        ):
            jobs = []
            for _ in range(2):
                response = client.post("/api/replace-video", data={"role": "builtin:" + app.BUILTINS[0]},
                                       files={"video": ("my.mp4", b"test", "video/mp4")})
                self.assertEqual(response.status_code, 202)
                jobs.append(response.json()["job"])
                self.wait_for_job(client, jobs[-1])
            self.assertNotEqual(*jobs)

    def wait_for_job(self, client, url):
        stop = monotonic() + 4
        while monotonic() < stop:
            job = client.get(url).json()
            if job["state"] != "running":
                self.assertEqual(job["state"], "complete")
                return
            sleep(.01)
        self.fail("job did not finish")
