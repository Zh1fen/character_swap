"""人物替换业务流程，与网页及 HTTP 接口独立。"""

from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image

from .characters import BUILTINS, character_sprite, draw_character
from .composite import render_swap, stack_roles
from .inpainting import inpaint_background
from .materials import load_material, place_material, role_files, warp_material
from .people import Person, find_people, inspect_people
from .vision import image_array


@dataclass(frozen=True)
class Analysis:
    fingerprint: str
    people: tuple[Person, ...]
    detected: int
    mask: np.ndarray
    background: np.ndarray | None = None


@dataclass(frozen=True)
class Replacement:
    images: dict[str, np.ndarray]
    people: int
    candidates: int
    fallback: int
    exposed_fraction: float


def artwork_path(role: str) -> Path | None:
    return next((item for item in role_files() if item.name == role), None)


def replace_people(
    photo: Image.Image, role: str, device: str, *, follow: bool = True, quality: bool = True,
    previous: Analysis | None = None,
) -> tuple[Analysis, Replacement]:
    rgb = image_array(photo)
    fingerprint = sha256(repr(rgb.shape).encode() + rgb.tobytes()).hexdigest()
    if previous is None or previous.fingerprint != fingerprint:
        people, detected = find_people(rgb, device)
        previous = Analysis(fingerprint, people, detected, np.logical_or.reduce([p.mask for p in people]))

    def restore(src, removal):
        nonlocal previous
        if previous.background is None:
            previous = replace(previous, background=inpaint_background(src, removal, device))
        return previous.background

    dimensions = (rgb.shape[1], rgb.shape[0])
    follow_count = sum(follow and person.pose is not None for person in previous.people)
    role_name = role.removeprefix("builtin:")
    builtin = role.startswith("builtin:") and role_name in BUILTINS
    if builtin:
        artwork, art_pose = character_sprite(role_name), None
    else:
        path = artwork_path(role)
        if path is None:
            raise ValueError("找不到所选角色。请刷新素材列表。")
        artwork, art_pose = load_material(path, device, need_pose=follow_count > 0)

    def render_layer(person):
        if not follow or person.pose is None:
            width_cap = 1.55 * (person.box[2] - person.box[0]) if len(previous.people) > 1 else None
            return place_material(artwork, person.mask, person.pose, width_cap=width_cap)
        if builtin:
            return draw_character(person.pose, dimensions, role_name)
        return warp_material(artwork, art_pose, person.pose, dimensions)

    material = stack_roles((render_layer(person) for person in previous.people), rgb.shape[:2])
    margin = max(4, round(min(rgb.shape[:2]) * .009))
    result = render_swap(
        rgb, previous.mask, material, margin=margin, repair=restore if quality else None,
    )
    count = len(previous.people)
    return previous, Replacement(
        images={
            "original": rgb,
            "result": result.repaired,
            "direct": result.direct,
            "pose": inspect_people(rgb, previous.people),
            "mask": np.uint8(result.exposed) * 255,
        },
        people=count,
        candidates=previous.detected,
        fallback=count - follow_count if follow else 0,
        exposed_fraction=float(result.exposed.mean()),
    )
