"""角色网格与姿态驱动共用的绑定姿势。"""

from functools import lru_cache
from pathlib import Path

import numpy as np

from .softbody import deform

NAMES = ["Spine"]
lines = [[[0.0, 0.92, 0.0], [0.0, -0.35, 0.0]]]
for sign, suffix in ((1, ".L"), (-1, ".R")):
    shoulder = [sign * 0.415, -0.019, 0]
    elbow = [sign * 0.748, 0.237, 0.205]
    wrist = [sign * 0.967, 0.508, 0.453]
    hip = [sign * 0.31, 0.963, 0]
    knee = [sign * 0.539, 1.355, 0.093]
    ankle = [sign * 0.538, 1.68, 0]
    toe = [sign * (0.538 + 0.25 * np.sin(0.48)), 1.68, 0.25 * np.cos(0.48)]
    lines.extend(
        [(shoulder, elbow), (elbow, wrist), (hip, knee), (knee, ankle), (ankle, toe)]
    )
    NAMES.extend(
        name + suffix for name in ("UpperArm", "Forearm", "Thigh", "Shin", "Foot")
    )
REST = np.array(lines)

TITLE = "奶娃 3D · 雕刻版"


@lru_cache(maxsize=2)
def skin(sculta=False):
    """预计算每根骨骼的稀疏影响范围和静止姿态法线。"""
    name = "sculta.npz" if sculta else "skin.npz"
    with np.load(Path(__file__).resolve().parents[1] / "assets/naiwa3d" / name) as data:
        p, f, c, w = (data[key] for key in ("p", "f", "c", "w"))
    weights = w / np.maximum(1, w.sum(1, keepdims=True))
    a, b, d = p[f].transpose(1, 0, 2)
    normals = np.cross(b - a, d - a)
    total = np.column_stack(
        [np.bincount(f.ravel(), np.repeat(k, 3), minlength=len(p)) for k in normals.T]
    )
    total /= np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-9)
    subsets = []
    for weight, (start, _) in zip(weights.T, REST, strict=True):
        ids = np.flatnonzero(weight)
        subsets.append(
            (
                ids,
                weight[ids, None].astype("f"),
                (p[ids] - start).astype("f"),
                total[ids].astype("f"),
            )
        )
    return (
        f,
        c.astype("f") / 255.0,
        subsets,
        weights[:, 0] + weights[:, 3] + weights[:, 8],
    )


def align(a, b):
    """最短弧旋转加沿骨轴的伸缩。避免短前臂把掌宽也缩小。"""
    length = max(np.linalg.norm(b), 0.001)
    u = a / np.linalg.norm(a)
    v = b / length if length > 0.001 else u
    x, y, z = np.cross(u, v)
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    if u @ v < -0.9999:
        axis = np.cross(u, np.eye(3)[np.argmin(abs(u))])
        r = 2 * np.outer(axis, axis) / (axis @ axis) - np.eye(3)
    else:
        r = np.eye(3) + k + k @ k / (1 + u @ v)
    return r @ (
        np.eye(3) + (max(0.36, length / np.linalg.norm(a)) - 1) * np.outer(u, u)
    )


def wrist_points(p, n, rest, target, anchor, transformed, normals, *, natural=False):
    # 腕后保留掌长，手掌的横轴取前臂与视线的叉积。
    def frame(vec):
        forward = vec / np.linalg.norm(vec)
        across = np.cross(forward, [0, 0, 1])
        across /= max(np.linalg.norm(across), 1e-6)
        return np.array([forward, across, np.cross(forward, across)])

    if np.linalg.norm(target[:2]) < 0.01:
        return
    local = (p - rest) @ frame(rest).T
    t = np.clip((local[:, 0] + 0.087) / 0.145, 0, 1)[:, None]
    t = t * t * (3 - 2 * t) * min(1.0, np.linalg.norm(target[:2]) / 0.16)
    orientation = frame(target)
    if natural:
        # 腕部靠近腹部时屈指。抬臂时掌面朝外，减小深度估计带来的缩短。
        reach = np.linalg.norm((anchor + target)[:2])
        curl = np.clip((0.85 - reach) / 0.48, 0, 1)
        curl = curl * curl * (3 - 2 * curl)
        tilt = target.copy()
        tilt[2] *= 0.3
        tilt[1] -= 0.115 * np.clip(-target[1] * 5, 0, 1) + 0.084 * curl
        orientation = frame(tilt)
        along = np.maximum(local[:, 0] - 0.085, 0.0)
        phi = np.minimum(along * 8.7, 1.62) * curl
        local[:, 0] -= along * (1 - np.sinc(phi / np.pi))
        local[:, 2] -= along * np.sin(phi * 0.43)
        local[:, 1] *= 1 - 0.08 * curl
    transformed += t * (anchor + target + local @ orientation - transformed)
    normals += t * (n @ frame(rest).T @ orientation - normals)


def pose_skin(rot, targets, axis, spring, *, sculta=False):
    f, c, groups, soft = skin(sculta)
    vertices = np.zeros((len(c), 9), "f")
    vertices[:, 6:] = c
    for i, ((ids, weight, p, n), (a, b)) in enumerate(zip(groups, REST, strict=True)):
        if not i or not targets:
            mat = rot
            anchor = rot @ a
        else:
            anchor, end = targets[i - 1]
            mat = end if end.ndim == 2 else align(b - a, end - anchor)
        transformed = p @ mat.astype("f").T + anchor.astype("f")
        normals = n @ np.linalg.inv(mat).astype("f")
        if targets and i in (2, 7):
            wrist_points(
                p, n, b - a, end - anchor, anchor, transformed, normals, natural=sculta
            )
        vertices[ids, :3] += weight * transformed
        vertices[ids, 3:6] += weight * normals
    vertices[:, 3:6] /= np.maximum(
        np.linalg.norm(vertices[:, 3:6], axis=1, keepdims=True), 1e-7
    )
    if spring is not None:
        part = vertices.copy()
        deform(part, axis, spring)
        vertices[:, :6] += (part[:, :6] - vertices[:, :6]) * soft[:, None]
    return vertices, f
