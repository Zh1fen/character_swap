"""从角色目录读取图片，并将各肢体对齐到照片的骨架。"""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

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


def load_material(path: Path, device: str, *, need_pose: bool = True) -> tuple[np.ndarray, Pose | None]:
    with Image.open(path) as image:
        rgba = image_array(image, "RGBA", long_side=900)
    has_alpha = np.any(rgba[:, :, 3] < 255)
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


def _radial_basis(points: np.ndarray, controls: np.ndarray) -> np.ndarray:
    squared = np.square(points[:, None, :] - controls[None, :, :]).sum(axis=2)
    return squared * np.log(np.maximum(squared, 1e-10))


def _displacement(points, controls, offsets):
    """用薄板样条从有限的关节位移得到连续、平滑的逆变形。"""
    affine = np.column_stack((np.ones(len(controls)), controls))
    system = np.block([
        [_radial_basis(controls, controls) + np.eye(len(controls)) * .003, affine],
        [affine.T, np.zeros((3, 3))],
    ])
    weights = np.linalg.solve(system, np.vstack((offsets, np.zeros((3, 2)))))
    return (
        _radial_basis(points, controls) @ weights[:-3]
        + np.column_stack((np.ones(len(points)), points)) @ weights[-3:]
    )


def warp_material(rgba: np.ndarray, original: Pose, target: Pose, size: tuple[int, int]) -> np.ndarray:
    """把单张角色贴图整体放到目标位置，再沿关节平滑调整姿态。"""
    source_ankles = original.midpoint("ankle")
    target_ankles = target.midpoint("ankle")
    source_height = np.linalg.norm(original.xy["nose"] - source_ankles)
    target_height = np.linalg.norm(target.xy["nose"] - target_ankles)
    scale = float(target_height / max(source_height, 1))
    source_center = np.array([original.midpoint("hip")[0], source_ankles[1]])
    target_center = np.array([target.midpoint("hip")[0], target_ankles[1]])
    origin = target_center - source_center * scale

    source = np.array([original.xy[name] * scale + origin for name in JOINTS])
    destination = np.array([target.xy[name] for name in JOINTS])
    unit = max(target.torso, 12)
    delta = (destination - source) * .55
    distance = np.linalg.norm(delta, axis=1, keepdims=True)
    delta *= np.minimum(1, .32 * unit / np.maximum(distance, 1e-6))

    # 约束头部周围的点一起移动，突出眼睛和脸部等身份特征。
    head_offsets = np.array([[-.15, 0], [.15, 0], [0, -.18], [0, .18]]) * unit
    head_points = source[0] + head_offsets
    positions = np.concatenate((source + delta, head_points + delta[0]))
    offsets = -np.concatenate((delta, np.repeat(delta[:1], len(head_points), axis=0)))

    # 在角色外用静止的锚点限制形变外推，避免把人物拖到画面其他区域。
    low = np.minimum(positions.min(axis=0), origin) - unit * .7
    high = np.maximum(positions.max(axis=0), origin + np.array(rgba.shape[1::-1]) * scale) + unit * .7
    bounds = np.array([[x, y] for x in (low[0], high[0]) for y in (low[1], high[1])])
    controls = (np.concatenate((positions, bounds)) - target_center) / unit
    offsets = np.vstack((offsets, np.zeros((len(bounds), 2)))) / unit

    width, height = size
    yy, xx = np.mgrid[0:height:complex(0, max(16, height // 6)),
                      0:width:complex(0, max(16, width // 6))]
    grid = np.stack((xx * (width - 1) / width, yy * (height - 1) / height), axis=-1)
    sampled = _displacement((grid.reshape(-1, 2) - target_center) / unit, controls, offsets)
    shift = cv2.resize(sampled.reshape(grid.shape).astype(np.float32) * unit, size)
    yy, xx = np.indices((height, width), dtype=np.float32)
    map_x = np.float32((xx + shift[:, :, 0] - origin[0]) / max(scale, .01))
    map_y = np.float32((yy + shift[:, :, 1] - origin[1]) / max(scale, .01))

    alpha = rgba[:, :, 3:4].astype(np.float32) / 255
    premultiplied = np.concatenate((rgba[:, :, :3].astype(np.float32) / 255 * alpha, alpha), axis=2)
    layer = cv2.remap(premultiplied, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    layer[:, :, :3] /= np.maximum(layer[:, :, 3:4], 1e-6)
    return np.uint8(np.rint(layer.clip(0, 1) * 255))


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
    return warp_material(rgba, original, target, size)
