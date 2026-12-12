"""FastAPI 后端，负责素材列表、图像处理和结果读取。"""

import argparse
import logging
import math
from asyncio import Lock, create_task
from collections import OrderedDict
from enum import Enum
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated
from urllib.parse import quote
from uuid import uuid4

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image

from core.characters import BUILTINS, character_preview
from core.materials import role_files
from core.video import replace_video
from core.video_cache import VideoAnalysisCache
from core.vision import ROOT, segmentation_backend
from core.workbench import Analysis, artwork_path, replace_people

ASSETS = ROOT / "assets"
WEB = ROOT / "web"
VIDEO_SAMPLES = ROOT / "outputs" / "video-samples"
VIDEO_DEMO = ROOT / "outputs" / "video-demo"
MAX_UPLOAD = 32 * 1024 * 1024
MAX_VIDEO_UPLOAD = 256 * 1024 * 1024
VIDEO_EXTENSIONS = {".mp4", ".webm", ".mov", ".m4v"}
LOG = logging.getLogger(__name__)
EXAMPLES = {
    "group-hike": {
        "name": "林间徒步",
        "credit": "Altitonantis · CC0 1.0",
        "source": "https://commons.wikimedia.org/wiki/File:A_group_of_friends_on_a_casual_hike.jpg",
        "license": "https://creativecommons.org/publicdomain/zero/1.0/",
    },
    "parkour-four": {
        "name": "四人跑酷",
        "credit": "Arber57 · 公有领域",
        "source": "https://commons.wikimedia.org/wiki/File:Four_guys_doing_Parkour_(2008).jpg",
        "license": "https://creativecommons.org/publicdomain/mark/1.0/",
    },
    "street-dance": {
        "name": "街舞定格",
        "credit": "Ngumenawesamson · CC BY-SA 4.0",
        "source": "https://commons.wikimedia.org/wiki/File:Dance_group1.jpg",
        "license": "https://creativecommons.org/licenses/by-sa/4.0/",
    },
    "stage-dance": {
        "name": "舞台群舞",
        "credit": "Jim Lamberson (Lambtron) · 公有领域",
        "source": "https://commons.wikimedia.org/wiki/File:CompetitiveDanceGroup.jpg",
        "license": "https://creativecommons.org/publicdomain/mark/1.0/",
    },
    "beach-warrior": {
        "name": "海边战士式",
        "credit": "Lilianwhite · CC BY 4.0",
        "source": "https://commons.wikimedia.org/wiki/File:Rocket-yoga-06-1200px.jpg",
        "license": "https://creativecommons.org/licenses/by/4.0/",
    },
    "river-tree": {
        "name": "河边树式",
        "credit": "BodyBendYoga/Nappy.co · CC0 1.0",
        "source": "https://commons.wikimedia.org/wiki/File:Woman_yoga_pose.jpg",
        "license": "https://creativecommons.org/publicdomain/zero/1.0/",
    },
}
VIDEO_EXAMPLES = {
    "studio-solo": {
        "name": "单人现代舞",
        "duration": "59 秒",
        "source": "https://www.pexels.com/video/video-of-a-man-dancing-7571381/",
        "credit": "Antoni Shkraba · Pexels",
        "original": VIDEO_SAMPLES / "studio-solo.mp4",
        "result": VIDEO_SAMPLES / "studio-solo-result.mp4",
    },
    "charleston": {
        "name": "查尔斯顿群舞",
        "duration": "1 分 28 秒",
        "source": "https://commons.wikimedia.org/wiki/File:Charleston-dance.webm",
        "credit": "ARTSEDGE The Kennedy Center · CC BY 3.0",
        "original": VIDEO_SAMPLES / "charleston.webm",
        "result": None,
    },
    "breakdance": {
        "name": "霹雳舞",
        "duration": "1 分 44 秒",
        "source": "https://commons.wikimedia.org/wiki/File:Breakdancer_Malden_naar_WK_in_Schotland.webm",
        "credit": "RN7 · CC BY 3.0",
        "original": VIDEO_SAMPLES / "breakdance.webm",
        "result": None,
    },
    "jumping-jacks": {
        "name": "户外开合跳",
        "duration": "23 秒",
        "source": "https://www.pexels.com/video/woman-doing-jumping-jacks-5025960/",
        "credit": "olia danilevich · Pexels",
        "original": VIDEO_SAMPLES / "jumping-jacks.mp4",
        "result": VIDEO_SAMPLES / "jumping-jacks-result.mp4",
    },
    "dance": {
        "name": "黑白单人舞",
        "duration": "16 秒",
        "source": "https://www.pexels.com/video/monochrome-video-of-person-dancing-857070/",
        "credit": "Vimeo · Pexels",
        "original": VIDEO_DEMO / "pexels-857070.mp4",
        "result": VIDEO_DEMO / "dance-result.mp4",
    },
}


class PoseMode(str, Enum):
    follow = "follow"
    keep = "keep"


class RepairMode(str, Enum):
    lama = "lama"
    telea = "telea"


def _png(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG", compress_level=3)
    return buffer.getvalue()


def _process(data, role, device, mode, repair, cached):
    with Image.open(BytesIO(data)) as photo:
        analysis, result = replace_people(
            photo, role, device, follow=mode == PoseMode.follow, quality=repair == RepairMode.lama,
            previous=cached,
        )
    images = {name: _png(Image.fromarray(array)) for name, array in result.images.items()}
    height, width = result.images["result"].shape[:2]
    details = {
        "people": result.people, "candidates": result.candidates, "fallback": result.fallback,
        "pose_estimators": result.pose_estimators,
        "exposed_fraction": result.exposed_fraction, "segmenter": result.segmenter, "width": width, "height": height,
    }
    return analysis, images, details


def _save_video(upload, path):
    total = 0
    with path.open("wb") as stream:
        for chunk in iter(lambda: upload.read(1024 * 1024), b""):
            total += len(chunk)
            if total > MAX_VIDEO_UPLOAD:
                raise HTTPException(413, "单个视频最大支持 256 MB。")
            stream.write(chunk)
    if not total:
        raise HTTPException(400, "视频文件为空。")


def _example_key(source, role, mode, repair, start, duration):
    """仅内置示例共享输出。素材或关节配置更新后重新生成。"""
    paths = [source]
    artwork = artwork_path(role)
    if artwork is not None:
        paths.extend((artwork, artwork.with_suffix(".json"), artwork.with_suffix(".rig.json"),
                      ROOT / "core" / "rig_profiles" / f"{artwork.stem}.json"))
    versions = []
    for path in paths:
        try:
            stat = path.stat()
        except FileNotFoundError:
            versions.append(None)
        else:
            versions.append((stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return source, tuple(versions), role, mode, repair, start, duration, segmentation_backend()


def create_app(device: str = "auto") -> FastAPI:
    app = FastAPI(title="角色迁移")
    inference = Lock()
    analyses: OrderedDict[str, Analysis] = OrderedDict()
    results: OrderedDict[str, dict[str, bytes]] = OrderedDict()
    video_jobs: OrderedDict[str, tuple[dict, TemporaryDirectory]] = OrderedDict()
    example_keys = {}
    active_tasks = set()
    video_cache = VideoAnalysisCache()

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(WEB / "index.html")

    @app.get("/demo/dance.mp4", include_in_schema=False)
    def dance_demo():
        return example_video("dance", "result")

    @app.get("/api/video-examples")
    def video_example_list():
        examples = []
        for name, item in VIDEO_EXAMPLES.items():
            if not item["original"].is_file():
                continue
            result = item["result"]
            examples.append({
                "id": name, "name": item["name"], "duration": item["duration"],
                "source": item["source"], "credit": item["credit"],
                "start": 0, "length": None,
                "original": f"/api/video-examples/{name}/original",
                "result": f"/api/video-examples/{name}/result" if result and result.is_file() else None,
            })
        return examples

    @app.get("/api/video-examples/{name}/{version}", include_in_schema=False)
    def example_video(name: str, version: str):
        if name not in VIDEO_EXAMPLES or version not in {"original", "result"}:
            raise HTTPException(404, "找不到这个视频示例。")
        video = VIDEO_EXAMPLES[name][version]
        if video is None or not video.is_file():
            raise HTTPException(404, "这个视频版本还未生成。")
        media_type = "video/webm" if video.suffix == ".webm" else "video/mp4"
        return FileResponse(video, media_type=media_type, headers={"Cache-Control": "no-cache"})

    async def run_video_job(job, source, directory, role, mode, repair, start, duration):
        try:
            async with inference:
                path = Path(directory.name) / "result.mp4"
                details = await run_in_threadpool(
                    replace_video, source, path, role, device, follow=mode == PoseMode.follow,
                    quality=repair == RepairMode.lama, start=start, duration=duration,
                    progress=lambda **updates: job.update(updates), cache=video_cache,
                )
                job.update(state="complete", phase="complete", **details)
        except (ValueError, OSError, RuntimeError) as error:
            job.update(state="failed", error=str(error))
        except Exception:
            LOG.exception("视频替换失败")
            job.update(state="failed", error="视频处理时发生错误。")
        finally:
            if source.parent == Path(directory.name):
                source.unlink(missing_ok=True)
            if job["state"] == "failed":
                directory.cleanup()

    @app.post("/api/replace-video", status_code=202)
    async def submit_video(
        role: Annotated[str, Form()],
        mode: Annotated[PoseMode, Form()] = PoseMode.follow,
        repair: Annotated[RepairMode, Form()] = RepairMode.lama,
        example: Annotated[str | None, Form()] = None,
        video: Annotated[UploadFile | None, File()] = None,
        start: Annotated[float, Form()] = 0.,
        duration: Annotated[float | None, Form()] = None,
    ):
        if bool(example) == (video is not None):
            raise HTTPException(400, "请选择示例视频或上传一个视频。")
        if not math.isfinite(start) or start < 0 or (
            duration is not None and (not math.isfinite(duration) or duration <= 0)
        ):
            raise HTTPException(422, "起点应为非负秒数，时长应为正数。")
        if role not in {f"builtin:{name}" for name in BUILTINS} and artwork_path(role) is None:
            raise HTTPException(422, "找不到所选角色。")
        key = None
        directory = TemporaryDirectory()
        try:
            if video is not None:
                suffix = Path(video.filename or "").suffix.lower()
                if suffix not in VIDEO_EXTENSIONS:
                    raise HTTPException(422, "请选择 MP4、WebM、MOV 或 M4V 视频。")
                source = Path(directory.name) / f"input{suffix}"
                await run_in_threadpool(_save_video, video.file, source)
            else:
                item = VIDEO_EXAMPLES.get(example)
                if not item or not item["original"].is_file():
                    raise HTTPException(404, "找不到这个示例视频。")
                source = item["original"]
                key = await run_in_threadpool(_example_key, source, role, mode, repair, start, duration)
                for old_id, (old, _) in video_jobs.items():
                    if example_keys.get(old_id) != key or old["state"] == "failed":
                        continue
                    if old["state"] == "complete" and old["segmenter"] != key[-1]:
                        continue
                    directory.cleanup()
                    video_jobs.move_to_end(old_id)
                    return {"job": f"/api/video-jobs/{old_id}", "reused": old["state"]}
        except BaseException:
            directory.cleanup()
            raise
        finally:
            if video is not None:
                await video.close()
        if sum(job["state"] == "running" for job, _ in video_jobs.values()) >= 4:
            directory.cleanup()
            raise HTTPException(429, "视频队列已满，请等当前任务完成后重试。")
        for old_id, (old_job, old_directory) in list(video_jobs.items()):
            if len(video_jobs) < 8:
                break
            if old_job["state"] != "running":
                old_directory.cleanup()
                del video_jobs[old_id]
                example_keys.pop(old_id, None)

        job_id = uuid4().hex
        job = {"state": "running", "phase": "queued", "analyzed": 0, "processed": 0, "total": 0}
        video_jobs[job_id] = (job, directory)
        if key is not None:
            example_keys[job_id] = key
        task = create_task(run_video_job(job, source, directory, role, mode, repair, start, duration))
        active_tasks.add(task)
        task.add_done_callback(active_tasks.discard)
        return {"job": f"/api/video-jobs/{job_id}"}

    @app.get("/api/video-jobs/{job_id}")
    async def video_status(job_id: str):
        item = video_jobs.get(job_id)
        if item is None:
            raise HTTPException(404, "视频任务已过期。")
        job, _ = item
        return {**job, "result": f"/api/video-jobs/{job_id}/result.mp4" if job["state"] == "complete" else None}

    @app.get("/api/video-jobs/{job_id}/result.mp4", include_in_schema=False)
    async def video_result(job_id: str):
        item = video_jobs.get(job_id)
        if item is None or item[0]["state"] != "complete":
            raise HTTPException(404, "视频结果不可用。")
        return FileResponse(Path(item[1].name) / "result.mp4", media_type="video/mp4")

    @app.get("/api/examples")
    def example_list():
        return [
            {"id": key, "image": f"/api/examples/{key}/photo", **info}
            for key, info in EXAMPLES.items()
        ]

    @app.get("/api/examples/{name}/photo", include_in_schema=False)
    def example_photo(name: str):
        if name not in EXAMPLES:
            raise HTTPException(404, "找不到这张示例照片。")
        return FileResponse(ASSETS / f"{name}.jpg", media_type="image/jpeg")

    @app.get("/api/roles")
    def roles():
        items = [
            (f"builtin:{name}", name, "内置角色") for name in BUILTINS
        ] + [
            (path.name, path.stem, "本地素材") for path in role_files()
        ]
        return [
            {"id": key, "name": name, "kind": kind, "preview": f"/api/roles/{quote(key, safe='')}/preview"}
            for key, name, kind in items
        ]

    @app.get("/api/roles/{role}/preview", include_in_schema=False)
    def role_preview(role: str):
        if role.startswith("builtin:") and (name := role.removeprefix("builtin:")) in BUILTINS:
            return Response(_png(character_preview(name)), media_type="image/png")
        file = artwork_path(role)
        if file is None:
            raise HTTPException(404, "找不到这个角色。")
        return FileResponse(file)

    @app.post("/api/replace")
    async def replace_photo(
        role: Annotated[str, Form()],
        mode: Annotated[PoseMode, Form()] = PoseMode.follow,
        repair: Annotated[RepairMode, Form()] = RepairMode.lama,
        example: Annotated[str | None, Form()] = None,
        photo: Annotated[UploadFile | None, File()] = None,
    ):
        if example and photo:
            raise HTTPException(400, "请在示例和上传照片中选择一种输入。")
        if photo is not None:
            data = await photo.read(MAX_UPLOAD + 1)
            await photo.close()
        elif example in EXAMPLES:
            data = await run_in_threadpool((ASSETS / f"{example}.jpg").read_bytes)
        else:
            raise HTTPException(400, "请先上传照片或选择示例。")
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "照片最大支持 32 MB。")
        if not data:
            raise HTTPException(400, "照片文件为空。")

        key = sha256(data).hexdigest()
        async with inference:
            try:
                analysis, images, details = await run_in_threadpool(
                    _process, data, role, device, mode, repair, analyses.get(key)
                )
            except (Image.UnidentifiedImageError, Image.DecompressionBombError) as error:
                raise HTTPException(422, "无法读取图片，请尝试 JPG、PNG 或 WebP。") from error
            except (ValueError, OSError, RuntimeError) as error:
                raise HTTPException(422, str(error)) from error
            analyses[key] = analysis
            analyses.move_to_end(key)
            if len(analyses) > 2:
                analyses.popitem(last=False)
            result_id = uuid4().hex
            results[result_id] = images
            if len(results) > 8:
                results.popitem(last=False)

        return {
            **details,
            "images": {name: f"/api/results/{result_id}/{name}.png" for name in images},
        }

    @app.get("/api/results/{result_id}/{view}.png", include_in_schema=False)
    async def result_image(result_id: str, view: str):
        image = results.get(result_id, {}).get(view)
        if image is None:
            raise HTTPException(404, "结果已过期，请重新生成。")
        return Response(image, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})

    app.mount("/static", StaticFiles(directory=WEB), name="static")
    return app


if __name__ == "__main__":
    args = argparse.ArgumentParser(description="运行照片角色迁移工作台")
    args.add_argument("--host", default="127.0.0.1")
    args.add_argument("--port", type=int, default=7861)
    args.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    config = args.parse_args()
    uvicorn.run(create_app(config.device), host=config.host, port=config.port)
else:
    app = create_app()
