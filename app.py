"""角色迁移工作台。"""

import argparse
from dataclasses import dataclass, replace
from hashlib import sha256

import gradio as gr
import numpy as np
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware

from core.characters import (
    BUILTINS,
    character_preview,
    character_sprite,
    draw_character,
)
from core.composite import render_swap
from core.inpainting import inpaint_background
from core.materials import place_material, render_material, role_files
from core.vision import ROOT, Pose, estimate_pose, image_array, inspect_pose, segment

ASSETS = ROOT / "assets"
QUEUE = {"concurrency_id": "vision", "concurrency_limit": 1}
FOLLOW = "跟随原图姿态"
KEEP = "保留素材姿态"
QUALITY = "LaMa"
QUICK = "快速 Telea"
CSS = """
.gradio-container { max-width: 1240px !important; margin-inline: auto; }
#masthead { border-bottom: 1px solid var(--border-color-primary); padding: 14px 4px 20px; }
#masthead h1 { font-family: "Instrument Serif", Georgia, serif; font-size: clamp(2.5rem, 6vw, 4.4rem);
                letter-spacing: -.045em; line-height: 1; margin: 0 0 8px; }
#masthead p { margin: 0; color: var(--body-text-color-subdued); }
"""


@dataclass(frozen=True)
class Analysis:
    fingerprint: str
    pose: Pose
    mask: np.ndarray
    background: np.ndarray | None = None


async def _only_local_scripts(request, call_next):
    response = await call_next(request)
    if response.headers.get("content-type", "").startswith("text/html"):
        # Gradio 的外部 iframe 脚本在局域网环境可能拖延页面加载。
        response.headers.setdefault("Content-Security-Policy", "script-src 'self' 'unsafe-inline' blob:")
    return response


def _roles():
    return [(name, f"builtin:{name}") for name in BUILTINS] + [
        (path.name, path.name) for path in role_files()
    ]


def _role_preview(role: str):
    if not role:
        return None
    if role.startswith("builtin:"):
        return character_preview(role.removeprefix("builtin:"))
    path = next((item for item in role_files() if item.name == role), None)
    return str(path) if path else None


def _replace(photo, role, previous, device, mode=FOLLOW, repair_mode=QUALITY):
    if photo is None:
        raise gr.Error("请先上传照片或选择一张真实示例。")
    if not role:
        raise gr.Error("请先选择角色素材。")
    try:
        rgb = image_array(photo)
        fingerprint = sha256(repr(rgb.shape).encode() + rgb.tobytes()).hexdigest()
        if previous is None or previous.fingerprint != fingerprint:
            pose, visible = estimate_pose(rgb)
            previous = Analysis(fingerprint, pose, segment(rgb, pose, visible, device))

        def restore(src, removal):
            nonlocal previous
            # 同一张照片换角色或切换姿态时，背景掩码和补齐结果可直接复用。
            if previous.background is None:
                previous = replace(previous, background=inpaint_background(src, removal, device))
            return previous.background

        dimensions = (rgb.shape[1], rgb.shape[0])
        keep_pose = mode == KEEP
        if role.startswith("builtin:"):
            name = role.removeprefix("builtin:")
            if name not in BUILTINS:
                raise ValueError("找不到这个内置角色。")
            if keep_pose:
                material = place_material(character_sprite(name), previous.mask, previous.pose)
            else:
                material = draw_character(previous.pose, dimensions, name)
        else:
            path = next((item for item in role_files() if item.name == role), None)
            if path is None:
                raise ValueError("角色文件已移动。请刷新素材列表。")
            material = render_material(
                path, previous.pose, dimensions, device, person=previous.mask if keep_pose else None,
            )
        margin = max(4, round(min(rgb.shape[:2]) * .009))
        result = render_swap(
            rgb, previous.mask, material, margin=margin, repair=restore if repair_mode == QUALITY else None,
        )
    except (OSError, ValueError, RuntimeError) as error:
        raise gr.Error(str(error)) from error
    area = result.exposed.mean()
    return (
        previous, result.repaired, result.direct, inspect_pose(rgb, previous.mask, previous.pose),
        np.uint8(result.exposed) * 255,
        f"已完成替换 · {mode} · {repair_mode} · 修补区 {area:.2%}",
    )


def build_app(device: str = "auto") -> gr.Blocks:
    theme = gr.themes.Soft(
        primary_hue=gr.themes.colors.teal, neutral_hue=gr.themes.colors.stone,
        font=["Instrument Sans", "system-ui", "sans-serif"],
    )
    with gr.Blocks(theme=theme, css=CSS, analytics_enabled=False, title="角色迁移") as demo:
        previous = gr.State()
        gr.HTML(
            '<header id="masthead"><h1>角色迁移</h1>'
            '<p>换上另一个角色，保留原场景。</p></header>'
        )
        with gr.Row():
            with gr.Column(scale=2):
                photo = gr.Image(label="原始照片", type="pil", sources=["upload"], height=345, elem_id="source-photo")
                gr.Examples(
                    examples=[[str(ASSETS / name)] for name in ("beach-warrior.jpg", "river-tree.jpg")],
                    inputs=photo, cache_examples=False, label="真实照片示例",
                )
            with gr.Column(scale=1):
                default = f"builtin:{BUILTINS[0]}"
                role = gr.Dropdown(_roles(), value=default, label="角色素材", interactive=True)
                preview = gr.Image(value=_role_preview(default), label="角色预览", height=215, interactive=False)
                mode = gr.Radio([FOLLOW, KEEP], value=FOLLOW, label="姿态")
                with gr.Accordion("背景修补设置", open=False):
                    repair = gr.Radio([QUALITY, QUICK], value=QUALITY, label="修补方法")
                refresh = gr.Button("刷新素材目录", size="sm")
                run = gr.Button("替换人物", variant="primary")
        status = gr.Markdown("支持轮廓清楚的单人全身照。")
        repaired = gr.Image(label="替换结果", interactive=False, height=435, elem_id="repaired-result", format="png")
        with gr.Accordion("查看直接覆盖、人物轮廓和修补区", open=False), gr.Row():
            direct = gr.Image(label="直接覆盖", interactive=False, height=250, elem_id="direct-result", format="png")
            pose_overlay = gr.Image(label="SAM 人物轮廓与人体关节", interactive=False, height=250)
            exposed = gr.Image(label="替换后露出的区域", interactive=False, height=250, format="png")
        with gr.Accordion("示例照片来源", open=False):
            gr.Markdown((ASSETS / "README.md").read_text(encoding="utf-8"))

        def refresh_roles(current):
            choices = _roles()
            selected = current if current in {key for _, key in choices} else default
            return gr.update(choices=choices, value=selected), _role_preview(selected)

        demo.load(refresh_roles, role, [role, preview], api_name=False, show_progress="hidden")
        refresh.click(
            refresh_roles, role, [role, preview], api_name="refresh_roles",
            queue=False, show_api=False, show_progress="hidden",
        )
        role.change(_role_preview, role, preview, api_name="preview_role", queue=False, show_api=False)

        def replace_photo(photo, role, cached, mode=FOLLOW, repair=QUALITY):
            return _replace(photo, role, cached, device, mode, repair)

        run.click(
            replace_photo, [photo, role, previous, mode, repair],
            [previous, repaired, direct, pose_overlay, exposed, status],
            api_name="replace", **QUEUE,
        )
    return demo


if __name__ == "__main__":
    args = argparse.ArgumentParser(description="运行照片角色迁移工作台")
    args.add_argument("--host", default="127.0.0.1")
    args.add_argument("--port", type=int, default=7861)
    args.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    config = args.parse_args()
    build_app(config.device).queue().launch(
        server_name=config.host, server_port=config.port,
        app_kwargs={"middleware": [Middleware(BaseHTTPMiddleware, dispatch=_only_local_scripts)]},
    )
