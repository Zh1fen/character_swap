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
from core.composite import render_swap, stack_roles
from core.inpainting import inpaint_background
from core.materials import load_material, place_material, role_files, warp_material
from core.people import Person, find_people, inspect_people
from core.vision import ROOT, image_array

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
    people: tuple[Person, ...]
    detected: int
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
            people, detected = find_people(rgb, device)
            previous = Analysis(fingerprint, people, detected, np.logical_or.reduce([p.mask for p in people]))

        def restore(src, removal):
            nonlocal previous
            # 同一张照片换角色或切换姿态时，背景掩码和补齐结果可直接复用。
            if previous.background is None:
                previous = replace(previous, background=inpaint_background(src, removal, device))
            return previous.background

        dimensions = (rgb.shape[1], rgb.shape[0])
        follow_count = sum(mode == FOLLOW and person.pose is not None for person in previous.people)
        builtin = role.startswith("builtin:")
        if builtin:
            role_name = role.removeprefix("builtin:")
            if role_name not in BUILTINS:
                raise ValueError("找不到这个内置角色。")
            artwork, art_pose = character_sprite(role_name), None
        else:
            path = next((item for item in role_files() if item.name == role), None)
            if path is None:
                raise ValueError("角色文件已移动。请刷新素材列表。")
            artwork, art_pose = load_material(path, device, need_pose=follow_count > 0)

        def render_layer(person):
            if mode == KEEP or person.pose is None:
                width_cap = 1.55 * (person.box[2] - person.box[0]) if len(previous.people) > 1 else None
                return place_material(artwork, person.mask, person.pose, width_cap=width_cap)
            if builtin:
                return draw_character(person.pose, dimensions, role_name)
            return warp_material(artwork, art_pose, person.pose, dimensions)

        material = stack_roles((render_layer(person) for person in previous.people), rgb.shape[:2])
        margin = max(4, round(min(rgb.shape[:2]) * .009))
        result = render_swap(
            rgb, previous.mask, material, margin=margin, repair=restore if repair_mode == QUALITY else None,
        )
    except (OSError, ValueError, RuntimeError) as error:
        raise gr.Error(str(error)) from error
    area = result.exposed.mean()
    count = len(previous.people)
    total = f"已完成替换 {count} 人"
    if previous.detected != count:
        total += f"（处理了 {previous.detected} 个检测框）"
    fallback = f" · {count - follow_count} 人按素材姿态放置" if mode == FOLLOW and follow_count < count else ""
    return (
        previous, result.repaired, result.direct, inspect_people(rgb, previous.people),
        np.uint8(result.exposed) * 255,
        f"{total} · {mode}{fallback} · {repair_mode} · 修补区 {area:.2%}",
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
            '<p>把照片里检测到的人换成所选角色。</p></header>'
        )
        with gr.Row():
            with gr.Column(scale=2):
                photo = gr.Image(label="原始照片", type="pil", sources=["upload"], height=345, elem_id="source-photo")
                gr.Examples(
                    examples=[
                        [str(ASSETS / name)] for name in ("beach-warrior.jpg", "river-tree.jpg", "group-hike.jpg")
                    ],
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
                run = gr.Button("替换所有人物", variant="primary")
        status = gr.Markdown("支持单人照和多人照。")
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
