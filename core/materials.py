"""从角色目录读取图片，并将各肢体对齐到照片的骨架。"""

import json
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .articulation import Rig, build_rig, render_rig
from .composite import paint_contact_shadow, soften_outline, warp_sprite
from .vision import JOINTS, ROOT, Pose, estimate_pose, image_array, segment

ROLES = ROOT / "roles"
FORMATS = {".png", ".webp", ".jpg", ".jpeg"}


def role_files() -> list[Path]:
    return sorted(
        path for path in ROLES.iterdir()
        if path.is_file() and path.suffix.lower() in FORMATS and not path.name.startswith(".")
    )


def _read_pose(sidecar: Path, width: int, height: int) -> Pose:
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    return _pose_from_points(data, width, height, sidecar.name)


def _pose_from_points(data, width, height, name):
    if not isinstance(data, dict) or not set(JOINTS) <= data.keys():
        raise ValueError(f"{name} 需要包含完整的 13 个关节坐标。")
    points = np.array([data[joint] for joint in JOINTS], dtype=np.float32)
    if points.shape != (len(JOINTS), 2) or not np.isfinite(points).all() or np.any((points < 0) | (points > 1)):
        raise ValueError(f"{name} 中每个关节须是 [x, y]，坐标范围为 0 到 1。")
    xy = dict(zip(JOINTS, points * np.array([width - 1, height - 1]), strict=True))
    pose = Pose(xy, dict.fromkeys(JOINTS, 0.0))
    if pose.torso < 10:
        raise ValueError(f"{name} 的肩部和髋部位置过近。")
    return pose


def _rig_settings(path: Path) -> dict | None:
    profile = path.with_suffix(".rig.json")
    if not profile.is_file():
        profile = Path(__file__).with_name("rig_profiles") / f"{path.stem}.json"
    if not profile.is_file():
        return None
    settings = json.loads(profile.read_text(encoding="utf-8"))
    expected = settings.get("sha256")
    if expected and sha256(path.read_bytes()).hexdigest() != expected:
        return None
    return settings


def _paper_alpha(rgb):
    """仅移除连通到画布边缘的近白底色，保留衣服上的白色区域。"""
    paper = np.min(rgb, axis=2) >= 241
    padded = np.pad(paper.astype(np.uint8), 1, constant_values=1)
    cv2.floodFill(padded, None, (0, 0), 2)
    mask = np.uint8(padded[1:-1, 1:-1] != 2) * 255
    if not mask.any():
        raise ValueError("白底角色素材没有可用的前景轮廓。")
    return cv2.GaussianBlur(cv2.erode(mask, np.ones((2, 2), np.uint8)), (3, 3), .55)


def _white_background_alpha(rgb):
    # 为已标明的白底素材按颜色取最大轮廓，抑制脚底的淡色投影。
    saturation = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1]
    contours, _ = cv2.findContours(np.uint8(saturation > 62), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("白底角色素材没有可用的前景轮廓。")
    mask = np.zeros(rgb.shape[:2], np.uint8)
    cv2.drawContours(mask, [max(contours, key=cv2.contourArea)], -1, 255, cv2.FILLED)
    return cv2.GaussianBlur(mask, (5, 5), .9)


def load_material(path: Path, device: str, *, need_pose: bool = True) -> tuple[np.ndarray, Pose | None]:
    with Image.open(path) as image:
        rgba = image_array(image, "RGBA", long_side=900)
    has_alpha = np.any(rgba[:, :, 3] < 255)
    profile = _rig_settings(path)
    if not has_alpha and profile is not None and profile.get("background") == "white":
        rgba[:, :, 3] = _white_background_alpha(rgba[:, :, :3])
        has_alpha = True
    if not has_alpha and profile is not None and profile.get("background") == "paper":
        rgba[:, :, 3] = _paper_alpha(rgba[:, :, :3])
        has_alpha = True
    if has_alpha and not need_pose:
        return rgba, None
    height, width = rgba.shape[:2]
    rgb = np.array(Image.alpha_composite(Image.new("RGBA", (width, height), "#e8e8e8"), Image.fromarray(rgba)))[:, :, :3]
    rgb = np.ascontiguousarray(rgb)
    sidecar = path.with_suffix(".json")
    if sidecar.is_file():
        pose = _read_pose(sidecar, width, height)
        visible = np.array(list(pose.xy.values()))
    elif profile and "joints" in profile:
        reference = np.asarray(profile["reference"], dtype=float)
        if reference.shape != (2,) or not np.isfinite(reference).all() or (reference <= 0).any():
            raise ValueError("素材关节配置需要有效的参考宽高。")
        data = {k: np.array(v) / reference for k, v in profile["joints"].items()}
        pose = _pose_from_points(data, width, height, path.name)
        visible = np.array(list(pose.xy.values()))
    else:
        try:
            pose, visible = estimate_pose(rgb)
        except ValueError as error:
            raise ValueError(f"识别不到素材 {path.name} 的完整骨架。请按 roles/README.md 添加同名 JSON。") from error
    if not has_alpha:
        mask = np.uint8(segment(rgb, pose, visible, device)) * 255
        rgba[:, :, 3] = cv2.GaussianBlur(cv2.erode(mask, np.ones((3, 3), np.uint8)), (3, 3), .65)
    return rgba, pose


def load_rig(path: Path, rgba: np.ndarray, pose: Pose) -> Rig:
    return build_rig(rgba, pose, _rig_settings(path))


def _artwork_soles(alpha: np.ndarray, bottom: int, span: int) -> list[np.ndarray]:
    """从素材底部的连续不透明区域取接地点，忽略单像素的透明边缘。"""
    depth = max(3, round(span * .042))
    y0 = max(0, bottom - depth)
    foot_y, foot_x = np.nonzero(alpha[y0:bottom + 1] > 140)
    if not len(foot_x):
        return []
    columns = np.unique(foot_x)
    groups = np.split(columns, np.flatnonzero(np.diff(columns) > max(2., span * .018)) + 1)
    soles = []
    for group in groups:
        if len(group) < max(3., span * .03):
            continue
        section = (foot_x >= group[0]) & (foot_x <= group[-1])
        soles.append(np.array([np.median(foot_x[section]), np.percentile(foot_y[section], 95.) + y0]))
    return soles


def place_material(
    rgba: np.ndarray, person: np.ndarray, target: Pose | None, *,
    width_cap: float | None = None, floor: float | None = None,
) -> np.ndarray:
    """保持素材姿态，用同一个等比变换匹配人物位置和支撑面。"""
    height, width = person.shape
    body_y, body_x = np.nonzero(person)
    art_y, art_x = np.nonzero(rgba[:, :, 3] > 32)
    if not len(art_y) or not len(body_y):
        raise ValueError("角色素材或原人物没有可见像素。")
    top, bottom = np.percentile(body_y, (0.2, 99.8))
    foot_y = float(np.clip(bottom, 0, height - 1))
    hip_x = target.midpoint("hip")[0] if target is not None else np.median(body_x)
    hip_x = float(np.clip(hip_x, 0, width - 1))
    art_left, art_right = int(art_x.min()), int(art_x.max())
    art_top, art_bottom = int(art_y.min()), int(art_y.max())
    art_width, art_height = art_right - art_left + 1, art_bottom - art_top + 1
    soles = _artwork_soles(rgba[:, :, 3], art_bottom, art_height)
    inverted = target is not None and {"left_shoulder", "right_shoulder"} <= target.xy.keys() and target.inverted
    support = ("left_hand_contact", "right_hand_contact") if inverted else ("left_contact", "right_contact")
    contacts = [target.xy[key] for key in support
                if target is not None and key in target.xy]
    max_width = width * .96 if width_cap is None else min(width * .96, width_cap)
    height_guess = bottom - top + 1
    if floor is not None:
        height_guess += max(0., floor - bottom) * .40
    scale = float(min(height_guess / art_height, max_width / art_width))
    art_center = (art_left + art_right) / 2
    dx = hip_x - art_center * scale
    if contacts and soles:
        stature = bottom - top + 1
        ground = max(contacts, key=lambda point: point[1])
        # 透视下前后两只脚有纵向落差，仍可用它们的横向跨度估计支撑面积。
        contact_x = np.array(contacts)[:, 0]
        spread = float(np.ptp(contact_x))
        soles_x = np.array(soles)[:, 0]
        artwork_spread = float(np.ptp(soles_x))
        if artwork_spread > 1:
            # 单脚支撑或两脚靠近时，限制素材站距，免得另一只脚跨出支撑面。
            standing_room = max(stature * .34, spread * (.70 if inverted else 1.25))
            scale = min(scale, standing_room / artwork_spread)
        support_x = float(np.mean(contact_x))
        anchor = np.clip(support_x, hip_x - stature * .14, hip_x + stature * .14)
        dx = (.20 * hip_x + .80 * anchor) - (.20 * art_center + .80 * np.mean(soles_x)) * scale
        foot_y = float(np.clip(ground[1], foot_y - stature * .08, min(height - 1., foot_y + stature * .035)))
    if floor is not None:
        foot_y = floor
    dx = float(np.clip(dx, -art_left * scale, max(-art_left * scale, width - 1 - art_right * scale)))
    dy = foot_y - art_bottom * scale
    matrix = np.array([[scale, 0, dx], [0, scale, dy]], dtype=np.float32)
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255
    premultiplied = np.concatenate((rgba[:, :, :3] / 255 * alpha, alpha), axis=2).astype(np.float32)
    layer = warp_sprite(premultiplied, matrix, (width, height))
    soften_outline(layer, float(np.clip(.39 + art_height * scale * .0012, .48, .92)))
    if contacts and soles and floor is None:
        base = np.zeros_like(layer)
        for point in soles:
            paint_contact_shadow(base, point * scale + (dx, dy), art_height * scale * .34)
        layer += base * (1 - layer[:, :, 3:4])
    layer[:, :, :3] /= np.maximum(layer[:, :, 3:4], 1e-6)
    return np.uint8(np.rint(layer.clip(0, 1) * 255))


def render_material(
    path: Path, target: Pose, size: tuple[int, int], device: str, *, person: np.ndarray | None = None,
) -> np.ndarray:
    rgba, original = load_material(path, device, need_pose=person is None)
    if person is not None:
        return place_material(rgba, person, target)
    return render_rig(load_rig(path, rgba, original), target, size)
