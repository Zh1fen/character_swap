"""从角色目录读取图片，并将各肢体对齐到照片的骨架。"""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .articulation import Rig, build_rig, render_rig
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
    if not isinstance(data, dict) or not set(JOINTS) <= data.keys():
        raise ValueError(f"{sidecar.name} 需要包含完整的 13 个关节坐标。")
    points = np.array([data[name] for name in JOINTS], dtype=np.float32)
    if points.shape != (len(JOINTS), 2) or not np.isfinite(points).all() or np.any((points < 0) | (points > 1)):
        raise ValueError(f"{sidecar.name} 中每个关节须是 [x, y]，坐标范围为 0 到 1。")
    xy = dict(zip(JOINTS, points * np.array([width - 1, height - 1]), strict=True))
    pose = Pose(xy, dict.fromkeys(JOINTS, 0.0))
    if pose.torso < 10:
        raise ValueError(f"{sidecar.name} 的肩部和髋部位置过近。")
    return pose


def _rig_settings(path: Path) -> dict | None:
    profile = path.with_suffix(".rig.json")
    if not profile.is_file():
        profile = Path(__file__).with_name("rig_profiles") / f"{path.stem}.json"
    return json.loads(profile.read_text(encoding="utf-8")) if profile.is_file() else None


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
    if has_alpha and not need_pose:
        return rgba, None
    height, width = rgba.shape[:2]
    rgb = np.array(Image.alpha_composite(Image.new("RGBA", (width, height), "#e8e8e8"), Image.fromarray(rgba)))[:, :, :3]
    rgb = np.ascontiguousarray(rgb)
    sidecar = path.with_suffix(".json")
    if sidecar.is_file():
        pose = _read_pose(sidecar, width, height)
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


def place_material(
    rgba: np.ndarray, person: np.ndarray, target: Pose | None, *, width_cap: float | None = None,
) -> np.ndarray:
    """对整张素材等比缩放，以原人物髋部和脚底为放置参考。"""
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
    max_width = width * .96 if width_cap is None else min(width * .96, width_cap)
    scale = float(min((bottom - top + 1) / art_height, max_width / art_width))
    center_x = float(np.clip(hip_x, art_width * scale / 2, width - art_width * scale / 2))
    dx = center_x - (art_left + art_right) * scale / 2
    dy = foot_y - art_bottom * scale
    matrix = np.array([[scale, 0, dx], [0, scale, dy]], dtype=np.float32)
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255
    premultiplied = np.concatenate((rgba[:, :, :3] / 255 * alpha, alpha), axis=2).astype(np.float32)
    layer = cv2.warpAffine(premultiplied, matrix, (width, height))
    layer[:, :, :3] /= np.maximum(layer[:, :, 3:4], 1e-6)
    return np.uint8(np.rint(layer.clip(0, 1) * 255))


def render_material(
    path: Path, target: Pose, size: tuple[int, int], device: str, *, person: np.ndarray | None = None,
) -> np.ndarray:
    rgba, original = load_material(path, device, need_pose=person is None)
    if person is not None:
        return place_material(rgba, person, target)
    return render_rig(load_rig(path, rgba, original), target, size)
