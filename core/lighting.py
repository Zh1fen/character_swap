"""从人物外的背景估计环境光，再给预乘图层补充明暗与贴地阴影。"""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Light:
    gain: np.ndarray
    lateral: float
    contrast: float


def measure(rgb, removal):
    """只用未被人物覆盖的采样格。亮度、色偏和侧光分别限幅。"""
    size = (64, 48)
    mask = cv2.resize(removal.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    clean = cv2.dilate(mask, np.ones((3, 3), np.uint8)) < 0.001
    if np.count_nonzero(clean) < 0.1 * clean.size:
        return None
    scene = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    luma = cv2.cvtColor(scene, cv2.COLOR_RGB2GRAY)
    low, mid, high = np.percentile(luma[clean], [15, 50, 85])
    exposure = np.clip(0.74 + 0.30 * mid + 0.091 * high, 0.78, 1.025)
    # 偏色只参考偏亮、低饱和度的区域。树叶和舞台幕布不应染绿或染红角色。
    neutral = clean & (luma >= mid) & (luma > 0.18) & (np.ptp(scene, axis=2) < 0.20)
    tint = np.ones(3, np.float32)
    if neutral.sum() > 32:
        color = np.mean(scene[neutral], axis=0)
        tint += np.clip(0.38 * (color / color.mean() - 1), -0.052, 0.052)
    # 左右相同高度的亮度差提供侧光线索，不把天空与地面的反差算作侧光。
    pairs = (clean & clean[:, ::-1])[:, :24]
    side = 0.0
    if pairs.sum() > 48:
        delta = (luma[:, ::-1] - luma)[:, :24][pairs]
        side = float(np.clip(np.mean(delta.clip(-0.4, 0.4)) * 4.0, -0.9, 0.9))
    return Light(np.float32(exposure * tint), side, float(np.clip((high - low) * 1.6, 0.0, 1.0)))


class LightMeter:
    """每个视频独立测光。按输入顺序更新，在硬切镜头处重置。"""

    def __init__(self, fps):
        self.weight = float(1 - np.exp(-1 / (0.22 * max(1.0, fps))))
        self.last = None

    def sample(self, rgb, removal):
        new = measure(rgb, removal)
        if new is None:
            return self.last
        if self.last is None:
            self.last = new
        else:
            old, w = self.last, self.weight
            self.last = Light(
                old.gain + w * (new.gain - old.gain),
                old.lateral + w * (new.lateral - old.lateral),
                old.contrast + w * (new.contrast - old.contrast),
            )
        return self.last


def shade(canvas, torso, light):
    """轮廓内的平滑距离梯度近似曲面法线。保持像素位置、Alpha 和贴图细节。"""
    x, y, w, h = cv2.boundingRect(np.uint8(canvas[:, :, 3] > 0.02))
    if not w or not h:
        return
    roi = canvas[y : y + h, x : x + w]
    # 在小尺寸上求低频照明场，避免把纹理和眼睛当成几何起伏。
    scale = min(1.0, 56 / max(torso, 1.0))
    size = max(1, round(w * scale)), max(1, round(h * scale))
    alpha = cv2.resize(roi[:, :, 3], size, interpolation=cv2.INTER_AREA)
    unit = max(4.0, torso * scale)
    inside = np.pad(np.uint8(alpha > 0.4), 1)
    depth = cv2.distanceTransform(inside, cv2.DIST_L2, 3)
    depth = cv2.GaussianBlur(depth, (0, 0), max(0.7, 0.045 * unit))
    nx = cv2.Sobel(depth, cv2.CV_32F, 1, 0, scale=-0.125)[1:-1, 1:-1]
    ny = cv2.Sobel(depth, cv2.CV_32F, 0, 1, scale=-0.125)[1:-1, 1:-1]
    rim = np.exp(-depth[1:-1, 1:-1] / (0.125 * unit))
    intensity = 0.085 + 0.08 * light.contrast
    field = 1.015 + intensity * (nx * light.lateral - ny * 0.77) - 0.11 * rim
    field += np.linspace(0.025, -0.045, size[1], dtype=np.float32)[:, None]
    gain = cv2.resize(field.clip(0.76, 1.15), (w, h), interpolation=cv2.INTER_LINEAR)
    color = roi[:, :, :3]
    # 用剩余亮度空间约束增益，保留亮黄皮肤和浅色肚皮的纹理。
    change = gain[:, :, None] * light.gain - 1.
    headroom = np.maximum(roi[:, :, 3:4] - color, 0.)
    color += np.minimum(color * change, headroom * .52)
    np.minimum(color, roi[:, :, 3:4], out=color)


def ground_shadow(canvas, contacts, torso, light):
    """接触处最深，向背光侧平缓衰减。只作用于角色后方，弱化位置偏高的接触点。"""
    height, width = canvas.shape[:2]
    visible = [(p, factor) for p, factor in contacts if 0 <= p[0] < width and 0 <= p[1] < height]
    if not visible:
        return
    floor = max(point[1] for point, _ in visible)
    for (cx, cy), factor in visible:
        confidence = np.clip(1 - max(floor - cy - 0.10 * torso, 0) / max(0.20 * torso, 1), 0.0, 1.0)
        if not confidence:
            continue
        u = max(torso * factor, 12.0)
        dx = -0.24 * light.lateral
        x0, x1 = max(0, int(cx - 0.97 * u)), min(width, int(cx + 0.97 * u) + 1)
        y0, y1 = max(0, int(cy - 0.27 * u)), min(height, int(cy + 0.22 * u) + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        x = (xx - cx) / u
        y = (yy - cy) / u
        core = np.exp(-0.5 * ((x / 0.145) ** 2 + (y / 0.024) ** 2))
        penumbra = np.exp(-0.5 * (((x - dx) / 0.28) ** 2 + ((y + 0.024) / 0.068) ** 2))
        density = (0.36 * core + (0.15 + 0.085 * light.contrast) * penumbra) * confidence
        region = canvas[y0:y1, x0:x1]
        opacity = density.astype(np.float32) * (1 - region[:, :, 3])
        region += opacity[:, :, None] * np.array([0.073, 0.067, 0.08, 1.0], np.float32)
