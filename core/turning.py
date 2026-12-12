"""为左右近似对称、只有一张斜正面图的角色建立连续转向的纹理坐标表。"""

from dataclasses import dataclass

import cv2
import numpy as np


def _ease(value):
    t = np.clip(value, 0.0, 1.0)
    return t * t * (3 - 2 * t)


@dataclass(frozen=True)
class TurnMap:
    uv: np.ndarray
    origin: np.ndarray
    spacing: float

    def project(self, across, along, amount):
        """插值的是原图的采样位置，五官只在最后一步采样一次。"""
        position = np.clip(amount, 0.0, 1.0) * (len(self.uv) - 1)
        lo = min(int(position), len(self.uv) - 2)
        w = position - lo
        uv = cv2.addWeighted(self.uv[lo], 1 - w, self.uv[lo + 1], w, 0)
        x = np.float32(across / self.spacing - self.origin[0])
        y = np.float32(along / self.spacing - self.origin[1])
        # 越界标记不能参与双线性插值，否则会在查找表边缘错误采样到躯干内部。
        result = cv2.remap(uv, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        result[(x < 0) | (x > uv.shape[1] - 1) | (y < 0) | (y > uv.shape[0] - 1)] = -1.0e4
        return result


def build_turn_map(plate, pose, settings, scale):
    """逐行标定角色左右边缘和正中线，在肩髋坐标系下展开靠近镜头的半边。"""
    center = pose.midpoint("shoulder")
    down = (pose.midpoint("hip") - center) / pose.torso
    basis = np.array([[down[1], -down[0]], down])
    # 配置坐标原点为肩部中点，横轴指向素材右边。每隔两个参考像素存一个采样点。
    x0, y0, x1, y1 = settings["bounds"]
    if not (0 < x1 - x0 <= 2048 and 0 < y1 - y0 <= 2048):
        raise ValueError("转向范围无效或过大。")
    x, y = np.arange(x0, x1, 2), np.arange(y0, y1, 2)
    axis = np.asarray(settings["centerline"])
    if (
        axis.ndim != 2
        or axis.shape[1] != 2
        or len(axis) < 2
        or not np.isfinite(axis).all()
        or np.any(np.diff(axis[:, 0]) <= 0)
        or len(x) < 2
        or len(y) < 2
    ):
        raise ValueError("转向配置需要有效的范围和按高度递增的中线坐标。")

    def original(horizontal):
        return np.float32(
            np.stack([horizontal, np.broadcast_to(y[:, None], horizontal.shape)], axis=-1) @ basis * scale
            + center
        )

    # 从实际透明轮廓提取宽度，避免用矩形包围框推测头顶和下巴。
    grid = original(np.broadcast_to(x, (len(y), len(x))))
    silhouette = cv2.remap(plate[:, :, 3], grid, None, cv2.INTER_LINEAR) > 0.05
    valid = silhouette.any(axis=1)
    if not valid.any():
        raise ValueError("转向配置范围内没有角色。")
    # 边界行可能完全透明，宽度沿用最近的有效值，避免极小分母或头顶尖刺。
    left = np.interp(y, y[valid], x[silhouette[valid].argmax(axis=1)])
    right = np.interp(y, y[valid], x[-1 - silhouette[valid, ::-1].argmax(axis=1)])
    radius = np.maximum(1.0, (right - left) * 0.5)
    mid = (left + right) * 0.5

    def smooth(values, sigma):
        return cv2.GaussianBlur(values[:, None], (0, 0), sigma)[:, 0]

    seam = smooth(np.interp(y, axis[:, 0], axis[:, 1]), 2.5)
    seam = mid + np.clip(seam - mid, -0.72 * radius, 0.72 * radius)
    near, far = smooth(np.maximum(seam - left, 1.0), 1.5), smooth(np.maximum(right - seam, 1.0), 1.5)
    radius = smooth(radius, 1.5)
    # 限制眼睛周围的压缩，远侧眼睛随偏转逐渐变窄并向轮廓移动。
    eye_y, half_height = settings["eyes"]
    eye = _ease((half_height + 12 - np.abs(y - eye_y)) / 12)[:, None]

    def rail(span, landmarks):
        # 眼眶内侧、瞳孔和眼眶外侧分别设锚点，避免近侧的眼睛随每行头宽变化而歪斜。
        values = np.asarray(landmarks, dtype=float)
        if (
            values.shape != (3,)
            or not np.isfinite(values).all()
            or values[0] <= 0
            or np.any(np.diff(values) <= 0)
        ):
            raise ValueError("眼部锚点需要从内到外递增的三个正数。")
        rail = span[:, None] * np.array([0.0, 0.19, 0.395, 0.595, 1.0, 1.6])
        anchors = np.minimum(values, span[:, None] * [0.53, 0.75, 0.985])
        rail[:, 1:4] += eye * (anchors - rail[:, 1:4])
        return rail

    source = rail(near, settings["near_eye"])
    face = rail(radius, settings["front_eye"])
    outer = rail(far, settings["far_eye"])
    knots = np.hstack((source[:, ::-1], source[:, 1:]))
    rolloff = 0.001 + 34 * _ease((y[:, None] - eye_y - 14) / 50)
    views = []
    for t in np.linspace(0, 1, 17):
        lhs = (1 - t) * face + t * source
        rhs = (1 - t) * face + t * outer
        sections = t * seam[:, None] + np.hstack((-lhs[:, ::-1], rhs[:, 1:]))
        distance = np.stack([np.interp(x, row, uv) for row, uv in zip(sections, knots, strict=True)])
        # 镜像接缝附近的腹部纹理用平滑的一阶导数衔接。
        u = np.minimum(distance / rolloff, 1.0)
        mapped = original(seam[:, None] - distance * u * (2 - u))
        views.append(mapped)
    return TurnMap(np.stack(views), np.array([x0, y0]) / 2, scale * 2)
