"""用目标骨架驱动内置的分部件角色。"""

import numpy as np
from PIL import Image, ImageDraw

from . import naiwa3d
from .vision import Pose

BUILTINS = ("橙色机器人", "白色宇航员", *naiwa3d.TITLES)
PALETTES = {
    BUILTINS[0]: ("#30273b", "#f48a43", "#ffb35e", "#c45734", "#6ce0ce"),
    BUILTINS[1]: ("#24344a", "#ece6cf", "#fff9e1", "#aebbd0", "#ffb55e"),
}


def _tuple(position):
    return tuple(np.rint(position).astype(int))


def draw_character(pose: Pose, size: tuple[int, int], title: str, *, scene_light=None) -> np.ndarray:
    if title in naiwa3d.TITLES:
        return naiwa3d.render(size, pose, light=scene_light, carved=title == naiwa3d.sculpt.TITLE, sculta=title == naiwa3d.SCULTA)
    ink, main, light, shade, accent = PALETTES[title]
    canvas = Image.new("RGBA", (size[0] * 2, size[1] * 2))
    draw = ImageDraw.Draw(canvas)
    p = {name: np.asarray(joint, dtype=np.float32) * 2 for name, joint in pose.xy.items()}
    strength = max(pose.torso * 2, 16)

    def circle(center, radius, fill):
        box = (*_tuple(center - radius), *_tuple(center + radius))
        draw.ellipse(box, fill)

    def capsule(start, stop, width, fill):
        radius = strength * width / 2
        draw.line([_tuple(start), _tuple(stop)], fill=ink, width=max(2, round(2 * radius + strength * .025)))
        for center in (start, stop):
            circle(center, radius + strength * .012, ink)
        draw.line([_tuple(start), _tuple(stop)], fill=fill, width=max(1, round(2 * radius)))
        for center in (start, stop):
            circle(center, radius, fill)

    def arm(side, fill):
        shoulder, elbow, wrist = [p[f"{side}_{name}"] for name in ("shoulder", "elbow", "wrist")]
        capsule(shoulder, elbow, .21, fill)
        capsule(elbow, wrist, .18, main if fill == main else shade)
        circle(elbow, strength * .075, accent)
        capsule(wrist, wrist + (wrist - elbow) * .14, .18, light)

    rear = max(("left", "right"), key=lambda side: pose.z[f"{side}_wrist"])
    front = "left" if rear == "right" else "right"
    arm(rear, shade)

    for side in (rear, front) if pose.has_legs else ():
        hip, knee, ankle = [p[f"{side}_{part}"] for part in ("hip", "knee", "ankle")]
        capsule(hip, knee, .26, shade if side == rear else main)
        capsule(knee, ankle, .23, main)
        circle(knee, strength * .08, light)
        offset = p["left_hip"] - p["right_hip"]
        offset /= max(np.linalg.norm(offset), 1)
        foot = ankle + offset * strength * (.14 if side == "left" else -.14)
        capsule(ankle, foot, .21, ink)

    shoulders = (p["left_shoulder"] + p["right_shoulder"]) / 2
    hips = (p["left_hip"] + p["right_hip"]) / 2
    down = (hips - shoulders) / strength
    across = np.array([down[1], -down[0]])
    if across[0] < 0:
        across = -across
    body_width = np.clip(np.linalg.norm(p["left_shoulder"] - p["right_shoulder"]), strength * .48, strength * .88)
    corners = [
        shoulders - across * body_width * .55, shoulders + across * body_width * .55,
        hips + across * body_width * .41, hips - across * body_width * .41,
    ]
    draw.polygon([_tuple(point) for point in corners], fill=main, outline=ink, width=max(2, round(strength * .025)))
    chest = shoulders + down * strength * .36
    capsule(chest - across * body_width * .21, chest + across * body_width * .21, .21, ink)
    for spread, color in ((-.14, accent), (0, light), (.14, accent)):
        circle(chest + across * body_width * spread, strength * .024, color)
    arm(front, main)

    head = p["nose"] - down * strength * .06
    radius = strength * (.27 if title == BUILTINS[0] else .32)
    outline = (*_tuple(head - radius), *_tuple(head + radius))
    draw.rounded_rectangle(outline, radius=round(radius * (.54 if title == BUILTINS[0] else .92)),
                           fill=main, outline=ink, width=max(2, round(strength * .025)))
    visor = head + down * strength * .015
    capsule(visor - across * radius * .52, visor + across * radius * .52, .23, ink)
    for side in (-1, 1):
        circle(visor + across * radius * .37 * side, strength * .036, accent)
    return np.array(canvas.resize(size, Image.Resampling.LANCZOS))


def character_sprite(title: str) -> np.ndarray:
    if title in naiwa3d.TITLES:
        return naiwa3d.render((240, 258), angle=.38, carved=title == naiwa3d.sculpt.TITLE, sculta=title == naiwa3d.SCULTA)
    groups = {
        "nose": (120, 47), "left_shoulder": (147, 85), "right_shoulder": (93, 85),
        "left_elbow": (175, 110), "right_elbow": (65, 110),
        "left_wrist": (197, 135), "right_wrist": (43, 135),
        "left_hip": (139, 155), "right_hip": (101, 155),
        "left_knee": (149, 191), "right_knee": (91, 191),
        "left_ankle": (158, 231), "right_ankle": (82, 231),
    }
    pose = Pose({name: np.array(point) for name, point in groups.items()}, dict.fromkeys(groups, 0.0))
    return draw_character(pose, (240, 258), title)


def character_preview(title: str) -> Image.Image:
    sprite = Image.fromarray(character_sprite(title))
    background = Image.new("RGBA", sprite.size, "#e6eee9")
    background.alpha_composite(sprite)
    return background.convert("RGB")
