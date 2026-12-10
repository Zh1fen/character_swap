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
    opacity = .23 * np.exp(-.5 * (((xx - x) / wide)**2 + ((yy - y) / thin)**2))
    tint = np.array([.12, .10, .085, 1.], np.float32)
    region = canvas[y0:y1, x0:x1]
    alpha = opacity[:, :, None].astype(np.float32)
    region *= 1 - alpha
    region += alpha * tint


def stack_roles(layers: Iterable[np.ndarray], shape: tuple[int, int]) -> np.ndarray:
    """把从远到近的角色图层合为一张透明图，供背景修补时统一计算缺口。"""
    canvas = np.zeros((*shape, 4), dtype=np.float32)
    for layer in layers:
        alpha = layer[:, :, 3:4] / np.float32(255)
        canvas *= 1 - alpha
        canvas[:, :, :3] += (layer[:, :, :3] / np.float32(255)) * alpha
        canvas[:, :, 3:4] += alpha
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
