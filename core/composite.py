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
    exposed = removal.astype(bool) & (alpha[:, :, 0] < 1)
    result = direct.copy()
    if exposed.any():
        # 只回写最终画面中可见的缺口，可见背景像素保持原样。
        background = repair(rgb, removal) if repair else cv2.inpaint(rgb, removal, 4, cv2.INPAINT_TELEA)
        result[exposed] = np.rint(
            foreground[exposed] + background[exposed] * (1 - alpha[exposed])
        ).astype(np.uint8)
    return Composite(direct, result, exposed)
