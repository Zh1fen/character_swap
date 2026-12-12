"""双骨骼带状网格。截面共享纹理坐标，弯曲时内侧收缩、外侧展开。"""

from dataclasses import dataclass

import cv2
import numpy as np

# 每段直边 5 格，弯曲区 8 格，首尾各留一格供端盖裁切。
_STRAIGHT = np.linspace(0, 1, 6)[:-1, None]
_ARC = np.linspace(0, 1, 9)[:, None]
_FACES = (np.arange(20)[:, None, None] * 2 + np.array([[0, 2, 1], [1, 2, 3]])).reshape(-1, 3)


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _profile(t, widths, calf):
    f = np.abs(t)
    radius = widths[1] + (np.where(t < 0, widths[0], widths[2]) - widths[1]) * f**2 * (3 - 2 * f)
    if calf:
        radius += widths[1] * 0.88 * np.maximum(t, 0) * (1 - f) ** 2
    return radius


@dataclass(frozen=True)
class LimbMesh:
    vertices: np.ndarray
    uv: np.ndarray
    lengths: np.ndarray
    turn: float
    weight: float


def limb_mesh(joints, widths, calf) -> LimbMesh | None:
    """由两根骨骼构建左右轮廓。投影过短、反折或三角形翻转时交还距离场。"""
    if widths[1] <= 3.5:
        return None
    delta = np.diff(joints.astype(float), axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    if lengths.min() < 2:
        return None
    a, b = delta / lengths[:, None]
    cosine = np.clip(a @ b, -1.0, 1.0)
    if cosine <= -0.78:
        return None
    turn = _cross(a, b)
    normals = np.stack((-np.array([a[1], b[1]]), [a[0], b[0]]), axis=1)
    # 外扩一像素用于抗锯齿。内侧的切点须越过两条偏移边的交点。
    radius = widths[1] + 1
    tangent = radius * abs(turn) / (1 + cosine)
    reach = 0.72 * radius + np.maximum(0.0, np.array([-turn, turn])) * radius / (1 + cosine)
    compression = reach.max() / lengths.min()
    if compression >= 0.86:
        return None

    # 用有理二次曲线连接两骨的切点，保持端点一阶相切。
    h = _ARC
    w0, w1, w2 = (1 - h) ** 2, 2 * h * (1 - h) * np.sqrt((1 + cosine) / 2), h**2
    center = joints[1]
    rails = []
    for sign, distance in zip((-1, 1), reach, strict=True):
        root, tip = joints[0], joints[2]
        n0, n1 = normals * sign
        start = center + radius * n0 - distance * a
        stop = center + radius * n1 + distance * b
        control = center + radius * (n0 + n1) / (1 + cosine)
        arc = (w0 * start + w1 * control + w2 * stop) / (w0 + w1 + w2)
        ends = []
        for point, edge, normal, direction in (
            (root, start, n0, -1),
            (tip, stop, n1, 1),
        ):
            r = _profile(direction * (1 - _STRAIGHT), widths, calf) + 1
            line = point + (edge - point - radius * normal) * _STRAIGHT + normal * r
            ends.append(line)
        rails.append(
            np.vstack(
                (
                    ends[0][0] - a * (widths[0] + 1),
                    ends[0],
                    arc,
                    ends[1][::-1],
                    ends[1][0] + b * (widths[2] + 1),
                )
            )
        )
    vertices = np.stack(rails, axis=1).astype(np.float32)
    # 每根骨骼对应原贴图的一半。纵向贴图坐标在关节中心严格相等。
    span = (0.72 * radius + 0.5 * tangent) / lengths
    axis = np.r_[
        -1 - (widths[0] + 1) / lengths[0],
        -1 + _STRAIGHT[:, 0] * (1 - span[0]),
        np.linspace(-span[0], 0, 5),
        np.linspace(0, span[1], 5)[1:],
        1 - _STRAIGHT[::-1, 0] * (1 - span[1]),
        1 + (widths[2] + 1) / lengths[1],
    ]
    radii = _profile(axis.clip(-1, 1), widths, calf)
    uv = np.stack((np.outer(1 + 1 / radii, [-1, 1]), np.repeat(axis[:, None], 2, axis=1)), axis=2)
    # 关节接近退化或人物逐渐远离时，避免相邻帧在两种轮廓间跳变。
    weight = min(1.0, (cosine + 0.78) / 0.15, (0.86 - compression) / 0.16, (widths[1] - 3.5) / 0.55)
    return LimbMesh(vertices, uv.astype(np.float32), lengths, turn, weight**2 * (3 - 2 * weight))


def _runs(count):
    """把每一行的长度展开为行号和行内偏移量。"""
    ids = np.repeat(np.arange(len(count)), count)
    return ids, np.arange(len(ids)) - (count.cumsum() - count)[ids]


def _raster(vertices, uv, shape):
    """与三角形逐行求交，只为覆盖到的像素计算贴图坐标。"""
    p, q, r = vertices.reshape(-1, 2)[_FACES].transpose(1, 0, 2)
    u, v = q - p, r - p
    det = _cross(u, v)
    if det.min() < 0.01:
        return None
    # 沿三条有向边取半平面交集。水平边已由行范围裁切。
    height, width = shape
    top = np.maximum(np.ceil(np.minimum(np.minimum(p[:, 1], q[:, 1]), r[:, 1])), 0).astype(int)
    bottom = np.minimum(np.floor(np.maximum(np.maximum(p[:, 1], q[:, 1]), r[:, 1])) + 1, height).astype(int)
    faces, offset = _runs(np.maximum(bottom - top, 0))
    lines = top[faces] + offset
    left = np.zeros(len(lines))
    right = np.full(len(lines), width - 1.0, dtype=float)
    for start, end in ((p, q), (q, r), (r, p)):
        dx, dy = (end - start).T
        slope = np.divide(dx, dy, out=np.zeros(len(dx)), where=dy != 0, dtype=float)
        boundary = start[faces, 0] + (lines - start[faces, 1]) * slope[faces]
        np.maximum(left, boundary, out=left, where=dy[faces] < 0)
        np.minimum(right, boundary, out=right, where=dy[faces] > 0)
    first = np.ceil(left - 1e-5).astype(int)
    last = np.floor(right + 1e-5).astype(int)
    rows, offset = _runs(np.maximum(last - first + 1, 0))
    y, x = lines[rows], first[rows] + offset
    # 同一个三角形内 UV 是屏幕坐标的仿射函数。
    ta, tb, tc = uv.reshape(-1, 2)[_FACES].transpose(1, 0, 2)
    du, dv = (tb - ta) / det[:, None], (tc - ta) / det[:, None]
    grad_x = du * v[:, 1:] - dv * u[:, 1:]
    grad_y = dv * u[:, :1] - du * v[:, :1]
    base = ta - grad_x * p[:, :1] - grad_y * p[:, 1:]
    tri = faces[rows]
    coords = (
        base[tri] + grad_x[tri] * x.astype(np.float32)[:, None] + grad_y[tri] * y.astype(np.float32)[:, None]
    )
    return y, x, coords


def skin_limb(canvas, mesh: LimbMesh, widths, texture, *, calf, fade_root):
    """只处理网格覆盖的像素，预乘 Alpha 后叠入角色图层。"""
    pixels = _raster(mesh.vertices, mesh.uv, canvas.shape[:2])
    lengths = mesh.lengths
    if pixels is None:
        return False
    y, x, coords = pixels
    if not len(x):
        return True
    side, t = coords.T
    axis = t.clip(-1, 1)
    width = _profile(axis, widths, calf)
    cap = (t - axis) * np.where(t < 0, lengths[0], lengths[1])
    radial = np.hypot(side * width, cap)
    alpha = np.clip(0.54 + (width - radial) / 1.4, 0, 1)
    if fade_root:
        alpha *= np.clip(((t + 1) * lengths[0] / widths[0] + 0.35) / 1.66, 0, 1)
    alpha = (alpha**2 * (3 - 2 * alpha)).astype(np.float32)[:, None]

    # 横向圆柱明暗和弯曲内侧的局部遮蔽。贴图只采样一次。
    shade = 1.025 - 0.16 * np.minimum(radial / width, 1) ** 2
    shade -= 0.105 * np.maximum(side * mesh.turn, 0) * np.maximum(1 - 2.8 * np.abs(t), 0)
    coords *= 0.5
    coords += 0.5
    coords *= (texture.shape[1] - 1, texture.shape[0] - 1)
    # OpenCV remap 单个维度上限为 32766。
    maps = np.zeros(((len(x) + 255) // 256, 256, 2), np.float32)
    maps.reshape(-1, 2)[: len(x)] = coords
    rgb = cv2.remap(texture, maps, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    rgb = rgb.reshape(-1, 3)[: len(x)] * shade.astype(np.float32)[:, None]
    dst = canvas[y, x] * (1 - alpha)
    dst[:, :3] += np.minimum(rgb, 1) * alpha
    dst[:, 3:] += alpha
    canvas[y, x] = dst
    return True
