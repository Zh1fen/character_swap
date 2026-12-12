"""FastAPI 后端，负责素材列表、图像处理和结果读取。"""

import argparse
from asyncio import Lock
from collections import OrderedDict
from enum import Enum
from hashlib import sha256
from io import BytesIO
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
from core.vision import ROOT
from core.workbench import Analysis, artwork_path, replace_people

ASSETS = ROOT / "assets"
WEB = ROOT / "web"
VIDEO_SAMPLES = ROOT / "outputs" / "video-samples"
VIDEO_DEMO = ROOT / "outputs" / "video-demo"
MAX_UPLOAD = 32 * 1024 * 1024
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


def create_app(device: str = "auto") -> FastAPI:
    app = FastAPI(title="角色迁移")
    inference = Lock()
    analyses: OrderedDict[str, Analysis] = OrderedDict()
    results: OrderedDict[str, dict[str, bytes]] = OrderedDict()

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
