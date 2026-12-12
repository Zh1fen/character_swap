"""计算替换角色后新暴露的区域，并合成背景及角色。"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Composite:
    direct: np.ndarray
    repaired: np.ndarray
    exposed: np.ndarray


def prefilter_sprite(sprite, scale):
    """把大幅缩小的预乘素材按面积预采样，输出像素中心坐标的换算比例。"""
    if scale >= .68:
        return sprite, None
    height, width = sprite.shape[:2]
    factor = float(np.clip(scale * 1.47, .025, 1.))
    size = (max(1, round(width * factor)), max(1, round(height * factor)))
    sampled = cv2.resize(sprite, size, interpolation=cv2.INTER_AREA)
    return sampled, np.array(size, np.float32) / (width, height)


def warp_sprite(sprite, matrix, size):
    linear = matrix[:, :2]
    scale = np.linalg.svd(linear, compute_uv=False)[-1]
    sprite, ratio = prefilter_sprite(sprite, scale)
    if ratio is not None:
        # OpenCV 的 resize 按像素中心对齐，平移也需要随采样网格换算。
        shift = matrix[:, 2] + linear @ (.5 / ratio - .5)
        matrix = np.column_stack((linear / ratio, shift))
    return cv2.warpAffine(sprite, matrix, size)


def soften_outline(layer, radius, *, joints=(), extent=0.):
    """在预乘 Alpha 下平滑轮廓带，使内部素材纹理保持清晰。"""
    x, y, width, height = cv2.boundingRect(np.uint8(layer[:, :, 3] > .025))
    if not width or not height:
        return
    joint_radius = max(radius, min(3.4, .16 * extent))
    padding = int(np.ceil(joint_radius * 3.5))
    y0, x0 = max(0, y - padding), max(0, x - padding)
    roi = layer[y0:min(layer.shape[0], y + height + padding),
                x0:min(layer.shape[1], x + width + padding)]
    smooth = cv2.GaussianBlur(roi, (0, 0), radius, borderType=cv2.BORDER_CONSTANT)
    if len(joints) and joint_radius > radius:
        yy, xx = np.indices(roi.shape[:2], dtype=np.float32)
        influence = np.zeros(roi.shape[:2], np.float32)
        for jx, jy in joints:
            distance = ((xx + x0 - jx) ** 2 + (yy + y0 - jy) ** 2) / extent ** 2
            influence = np.maximum(influence, np.maximum(1. - distance, 0.) ** 2)
        wide = cv2.GaussianBlur(roi, (0, 0), joint_radius, borderType=cv2.BORDER_CONSTANT)
        smooth += (wide - smooth) * influence[:, :, None]
    # 用中间覆盖率确定轮廓，收紧过渡带，避免在照片上出现发虚的包边。
    coverage = np.clip((smooth[:, :, 3:4] - .23) / .54, 0., 1.)
    weight = np.minimum(roi[:, :, 3:4], smooth[:, :, 3:4])
    weight = np.clip((weight - .22) / .72, 0., 1.)
    original = roi[:, :, :3] / np.maximum(roi[:, :, 3:4], 1e-6)
    edge = smooth[:, :, :3] / np.maximum(smooth[:, :, 3:4], 1e-6)
    roi[:, :, :3] = (original * weight + edge * (1 - weight)) * coverage
    roi[:, :, 3:4] = coverage


def paint_contact_shadow(canvas, contact, torso):
    """把很浅的接触阴影写到预乘 Alpha 画布。"""
    height, width = canvas.shape[:2]
    if not (0 <= contact[0] < width and 0 <= contact[1] < height):
        return
    x, y = np.rint(contact).astype(int)
    wide, thin = max(2., torso * .13), max(1., torso * .026)
    x0, x1 = max(0, x - round(3 * wide)), min(width, x + round(3 * wide) + 1)
    y0, y1 = max(0, y - round(3 * thin)), min(height, y + round(3 * thin) + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    # 脚底紧贴处较深，外侧过渡到浅而宽的软影。
    radius = ((xx - x) / wide)**2 + ((yy - y) / thin)**2
    opacity = .22 * np.exp(-1.5 * radius) + .15 * np.exp(-.36 * radius)
    tint = np.array([.12, .10, .085, 1.], np.float32)
    region = canvas[y0:y1, x0:x1]
    alpha = opacity[:, :, None].astype(np.float32)
    region *= 1 - alpha
    region += alpha * tint


def stack_roles(layers: Iterable[np.ndarray], shape: tuple[int, int]) -> np.ndarray:
    """把从远到近的角色图层合为一张透明图，供背景修补时统一计算缺口。"""
    canvas = np.zeros((*shape, 4), dtype=np.float32)
    for layer in layers:
        x, y, w, h = cv2.boundingRect(layer[:, :, 3])
        if not w or not h:
            continue
        region = canvas[y:y + h, x:x + w]
        patch = layer[y:y + h, x:x + w]
        alpha = patch[:, :, 3:4] / np.float32(255)
        region *= 1 - alpha
        region[:, :, :3] += (patch[:, :, :3] / np.float32(255)) * alpha
        region[:, :, 3:4] += alpha
    canvas[:, :, :3] /= np.maximum(canvas[:, :, 3:4], 1e-6)
    return np.uint8(np.rint(canvas.clip(0, 1) * 255))


def render_swap(
    rgb: np.ndarray, person: np.ndarray, role: np.ndarray, margin: int = 3,
    *, repair: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> Composite:
    if person.shape != rgb.shape[:2] or role.shape != (*rgb.shape[:2], 4):
        raise ValueError("人物掩码和角色图层须与原图尺寸一致。")
    alpha = role[:, :, 3:4].astype(np.float32) / 255
    foreground = role[:, :, :3] * alpha
    direct = np.rint(foreground + rgb * (1 - alpha)).astype(np.uint8)

    # 把原人物及其边缘全部标为未知，旧衣服颜色就不会成为补洞的参考。
    removal = cv2.dilate(person.astype(np.uint8), np.ones((2 * margin + 1,) * 2, np.uint8))
    if margin > 1:
        # 小孔里常是漏掉的衣物纹理，继续把这些像素当背景会把花纹扩散到修补结果。
        _, labels, stats, _ = cv2.connectedComponentsWithStats(1 - removal)
        outside = np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))
        enclosed = stats[:, cv2.CC_STAT_AREA] <= 14 * margin ** 2
        enclosed[outside] = False
        enclosed[0] = False
        removal |= enclosed[labels]
    exposed = removal.astype(bool) & (alpha[:, :, 0] < 1)
    result = direct.copy()
    if exposed.any():
        # 只回写最终画面中可见的缺口，可见背景像素保持原样。
        background = repair(rgb, removal) if repair else cv2.inpaint(rgb, removal, 4, cv2.INPAINT_TELEA)
        cleaned = background[exposed]
        if margin > 1:
            # 原遮挡像素完全替换，只在扩出的背景边沿把修补结果淡入。
            inward = cv2.distanceTransform(removal, cv2.DIST_L2, 5)
            weight = np.clip(inward / max(1., margin * .65), 0., 1.)
            weight[person.astype(bool)] = 1.
            factor = weight[exposed, None]
            cleaned = cleaned * factor + rgb[exposed] * (1 - factor)
        result[exposed] = np.rint(
            foreground[exposed] + cleaned * (1 - alpha[exposed])
        ).astype(np.uint8)
    return Composite(direct, result, exposed)
