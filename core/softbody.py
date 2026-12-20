"""逐人积分的腹部二次运动。屏幕坐标向下为正，位移以角色模型单位表示。"""

from dataclasses import dataclass
from math import cos, exp, pi, sin, sqrt

import numpy as np


@dataclass(frozen=True)
class Spring:
    center: tuple[float, float]
    velocity: tuple[float, float] = (0.0, 0.0)
    offset: tuple[float, float] = (0.0, 0.0)
    speed: tuple[float, float] = (0.0, 0.0)


def advance(pose, previous, fps):
    """以肩髋中心的加速度驱动欠阻尼弹簧，按帧间隔解析积分。"""
    center = 0.42 * pose.midpoint("shoulder") + 0.58 * pose.midpoint("hip")
    scale = max(4.0, pose.torso * 1.24)
    if previous is None:
        return Spring(tuple(center))
    delta = (center - previous.center) / scale
    if np.linalg.norm(delta) > 0.62:
        return Spring(tuple(center))
    dt = 1.0 / fps
    velocity = delta / dt
    # 一帧内加速度视作常量。先平移到受力平衡点，再求自由振动。
    omega = 2 * pi * 2.55
    damping = 0.43
    decay = damping * omega
    freq = omega * sqrt(1 - damping**2)
    force = np.clip((previous.velocity - velocity) / dt, -125.0, 125.0)
    equilibrium = force / omega**2
    x = previous.offset - equilibrium
    v = np.asarray(previous.speed)
    c = exp(-decay * dt) * cos(freq * dt)
    s = exp(-decay * dt) * sin(freq * dt) / freq
    offset = equilibrium + c * x + s * (v + decay * x)
    speed = c * v - s * (decay * v + omega**2 * x)
    return Spring(tuple(center), tuple(velocity), tuple(offset), tuple(speed))


def simulate(poses, fps):
    """重叠帧直接复用已输出时刻的弹簧状态，不重复积分。"""
    previous = None
    for pose in poses:
        previous = getattr(pose, "spring", None) or advance(pose, previous, fps)
        yield previous


def deform(vertices, axis, spring, *, leg_columns=None):
    """在躯干坐标系内做局部剪切和挤压。用逆转置雅可比矩阵修正法线。"""
    lag = np.asarray(spring.offset) @ axis[:2, :2]
    if np.max(np.abs(lag)) < 0.0001:
        return
    dx, dy = np.tanh(lag / [0.129, 0.132]) * [0.16, 0.131]
    p = vertices[:, :3] @ axis
    n = vertices[:, 3:6] @ axis
    x, y, z = p.T
    # 权重在颈根和大腿处平滑归零，纵向压缩同时增加横向和前后厚度。
    t = np.clip((y - 0.54) / 0.87, -1.0, 1.0)
    w = (1 - t * t) ** 2
    dw = -4 * t * (1 - t * t) / 0.87
    if leg_columns:
        # 顶点按髋到踝的截面排序；抬腿时膝以下不受腹部位移牵引。
        u = np.clip(
            (0.57 - np.linspace(0, 1, len(vertices) // leg_columns)) / 0.29, 0, 1
        )
        fade = np.repeat(u * u * (3 - 2 * u), leg_columns)
        w *= fade
        dw *= fade
    spread = 0.91 * dy
    radial = 1 + spread * w
    a = dx + spread * x
    b = dy * (0.85 - 1.18 * (y - 0.54))
    c = spread * z
    nx, ny, nz = n.T
    nx /= radial
    nz /= radial
    ny[:] = (ny - dw * (a * nx + c * nz)) / (1 + dw * b - 1.18 * dy * w)
    x += a * w
    y += b * w
    z += c * w
    vertices[:, :3] = p @ axis.T
    vertices[:, 3:6] = (
        n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)
    ) @ axis.T
