"""从角色目录读取图片，并将各肢体对齐到照片的骨架。"""

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .vision import JOINTS, ROOT, Pose, estimate_pose, image_array, segment

ROLES = ROOT / "roles"
FORMATS = {".png", ".webp", ".jpg", ".jpeg"}
BONES = (
    ("hips", "neck", 0.44),
    ("neck", "nose", 0.29),
    *(
        (f"{side}_{start}", f"{side}_{end}", width)
        for side in ("left", "right")
        for start, end, width in (
            ("shoulder", "elbow", .18), ("elbow", "wrist", .15),
            ("hip", "knee", .23), ("knee", "ankle", .17),
        )
    ),
)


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


def _source(path: Path, device: str) -> tuple[np.ndarray, Pose]:
    with Image.open(path) as image:
        rgba = image_array(image, "RGBA", long_side=900)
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
    if np.all(rgba[:, :, 3] == 255):
        rgba[:, :, 3] = np.uint8(segment(rgb, pose, visible, device)) * 255
    return rgba, pose


def _points(pose: Pose):
    return {**pose.xy, "hips": pose.midpoint("hip"), "neck": pose.midpoint("shoulder")}


def _basis(vector: np.ndarray) -> tuple[np.ndarray, float]:
    length = max(float(np.linalg.norm(vector)), 1.0)
    direction = vector / length
    normal = np.array([-direction[1], direction[0]])
    return np.stack((direction, normal), axis=1), length


def _affine(source_a, source_b, target_a, target_b, width_scale):
    source_basis, src_length = _basis(source_b - source_a)
    target_basis, tgt_length = _basis(target_b - target_a)
    if abs(np.linalg.det(source_basis)) < .01 or abs(np.linalg.det(target_basis)) < .01:
        return None
    transform = target_basis @ np.diag([tgt_length / src_length, width_scale]) @ source_basis.T
    return np.column_stack((transform, target_a - transform @ source_a))


def warp_material(rgba: np.ndarray, original: Pose, target: Pose, size: tuple[int, int]) -> np.ndarray:
    """在素材里按距骨骼的距离拆件，逐段变换后用预乘 Alpha 合成。"""
    source, destination = _points(original), _points(target)
    yy, xx = np.indices(rgba.shape[:2], dtype=np.float32)
    best = np.full(xx.shape, np.inf, dtype=np.float32)
    labels = np.zeros(xx.shape, dtype=np.uint8)
    for index, (start, end, width) in enumerate(BONES):
        a, b = source[start], source[end]
        ab = b - a
        fraction = np.clip(((xx - a[0]) * ab[0] + (yy - a[1]) * ab[1]) / max(float(ab @ ab), 1), 0, 1)
        distance = np.hypot(xx - a[0] - fraction * ab[0], yy - a[1] - fraction * ab[1]) / width
        update = distance < best
        best[update], labels[update] = distance[update], index

    alpha = rgba[:, :, 3:4].astype(np.float32) / 255
    premultiplied = np.concatenate((rgba[:, :, :3].astype(np.float32) / 255 * alpha, alpha), axis=2)
    target_layer = np.zeros((size[1], size[0], 4), dtype=np.float32)
    overlap = max(2, round(original.torso * .05))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (overlap * 2 + 1,) * 2)

    def depth(index):
        start, end, _ = BONES[index]
        return (target.z.get(start, 0) + target.z.get(end, 0)) / 2

    for index in sorted(range(len(BONES)), key=depth, reverse=True):
        start, end, _ = BONES[index]
        matrix = _affine(source[start], source[end], destination[start], destination[end],
                         target.torso / max(original.torso, 1))
        if matrix is None:
            continue
        mask = cv2.dilate(np.uint8(labels == index), kernel)
        layer = cv2.warpAffine(premultiplied * mask[:, :, None], matrix, size)
        target_layer = layer + target_layer * (1 - layer[:, :, 3:4])

    alpha = target_layer[:, :, 3:4]
    target_layer[:, :, :3] /= np.maximum(alpha, 1e-6)
    return np.uint8(np.rint(target_layer.clip(0, 1) * 255))


def render_material(path: Path, target: Pose, size: tuple[int, int], device: str) -> np.ndarray:
    rgba, original = _source(path, device)
    return warp_material(rgba, original, target, size)
