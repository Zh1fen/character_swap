"""人物替换业务流程，与网页及 HTTP 接口独立。"""

from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image

from . import naiwa3d
from .articulation import render_rig
from .characters import BUILTINS, character_sprite, draw_character
from .composite import render_swap, stack_roles
from .crowd import complete_crowd_mask, occluded_floor
from .inpainting import inpaint_background
from .lighting import measure
from .materials import load_material, load_rig, place_material, role_files
from .people import Person, find_people, inspect_people
from .vision import image_array, segmentation_backend


@dataclass(frozen=True)
class Analysis:
    fingerprint: str
    people: tuple[Person, ...]
    detected: int
    mask: np.ndarray
    segmenter: str
    background: np.ndarray | None = None


@dataclass(frozen=True)
class Replacement:
    images: dict[str, np.ndarray]
    people: int
    candidates: int
    fallback: int
    exposed_fraction: float
    segmenter: str
    pose_estimators: dict[str, int]


def artwork_path(role: str) -> Path | None:
    return next((item for item in role_files() if item.name == role), None)


def role_renderer(role, device, *, follow):
    """一张图或一段视频只加载一次角色和关节贴图。"""
    role_name = role.removeprefix("builtin:")
    builtin = role.startswith("builtin:") and role_name in BUILTINS
    rig = None
    if builtin:
        artwork = character_sprite(role_name)
    else:
        path = artwork_path(role)
        if path is None:
            raise ValueError("找不到所选角色。请刷新素材列表。")
        artwork, art_pose = load_material(path, device, need_pose=follow)
        if art_pose is not None and follow:
            rig = load_rig(path, artwork, art_pose)

    def render(people, shape, light=None):
        def layer(person):
            if not follow or person.pose is None:
                floor = occluded_floor(person, people, shape)
                width_cap = (1.85 if floor is not None else 1.55) * (person.box[2] - person.box[0])
                return place_material(artwork, person.mask, person.pose,
                                      width_cap=width_cap if len(people) > 1 else None, floor=floor)
            if builtin:
                return draw_character(person.pose, shape[::-1], role_name, scene_light=light)
            return render_rig(rig, person.pose, shape[::-1], light=light)

        return stack_roles((layer(person) for person in people), shape)

    render.scene_light = bool(rig and rig.scene_light) or (builtin and follow and role_name in naiwa3d.TITLES)
    return render


def replace_people(
    photo: Image.Image, role: str, device: str, *, follow: bool = True, quality: bool = True,
    previous: Analysis | None = None,
) -> tuple[Analysis, Replacement]:
    rgb = image_array(photo)
    fingerprint = sha256(repr(rgb.shape).encode() + rgb.tobytes()).hexdigest()
    backend = segmentation_backend()
    if previous is None or previous.fingerprint != fingerprint or previous.segmenter != backend:
        people, detected = find_people(rgb, device, backend=backend)
        removal = np.logical_or.reduce([p.removal for p in people])
        removal = complete_crowd_mask(rgb, people, removal, device, backend)
        previous = Analysis(fingerprint, people, detected, removal, backend)

    def restore(src, removal):
        nonlocal previous
        if previous.background is None:
            previous = replace(previous, background=inpaint_background(src, removal, device))
        return previous.background

    follow_count = sum(follow and person.pose is not None for person in previous.people)
    render = role_renderer(role, device, follow=follow_count > 0)
    light = measure(rgb, previous.mask) if render.scene_light else None
    material = render(previous.people, rgb.shape[:2], light)
    margin = max(4, round(min(rgb.shape[:2]) * .009))
    result = render_swap(
        rgb, previous.mask, material, margin=margin, repair=restore if quality else None,
    )
    preview = inspect_people(rgb, previous.people)
    instances = np.logical_or.reduce([p.removal for p in previous.people])
    added = previous.mask & ~instances
    preview[added] = np.uint8(preview[added] * .55 + np.array([245, 166, 72]) * .45)
    count = len(previous.people)
    return previous, Replacement(
        images={
            "original": rgb,
            "result": result.repaired,
            "direct": result.direct,
            "pose": preview,
            "mask": np.uint8(result.exposed) * 255,
        },
        people=count,
        candidates=previous.detected,
        fallback=count - follow_count if follow else 0,
        exposed_fraction=float(result.exposed.mean()),
        segmenter=previous.segmenter,
        pose_estimators=dict(Counter(p.pose.estimator for p in previous.people if p.pose is not None)),
    )
