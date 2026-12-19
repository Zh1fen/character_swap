"""奶娃的参数化三维网格。坐标为屏幕 x 向右、y 向下、z 朝相机。"""

from functools import lru_cache
from threading import local

import cv2
import numpy as np

from .vision import facing_score

TITLE = "奶娃 3D"
GOLD = np.array([1.0, 0.74, 0.19])
BROWN = np.array([0.39, 0.235, 0.095])
_threads = local()


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


def yaw(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


@lru_cache(maxsize=32)
def rings(rows, cols):
    t = np.arange(cols) * 2 * np.pi / cols
    a = np.arange((rows - 1) * cols).reshape(rows - 1, cols)
    b = np.roll(a, -1, axis=1)
    faces = np.stack((a, b, a + cols, b, b + cols, a + cols), axis=-1).reshape(-1, 3)
    return np.sin(t), np.cos(t), faces


def spline(points, n=5):
    p = np.pad(np.asarray(points, float), ((1, 1), (0, 0)), mode="edge")
    a, b, c, d = [p[i : i + len(points) - 1, None] for i in range(4)]
    t = np.arange(n)[None, :, None] / n
    v = b + 0.5 * t * (
        (c - a) + t * ((2 * a - 5 * b + 4 * c - d) + t * (3 * (b - c) + d - a))
    )
    return np.vstack((v.reshape(-1, p.shape[-1]), p[-1]))


class Mesh:
    def __init__(self):
        self.parts = []
        self.count = 0

    def add(self, pos, color, norm=None):
        if norm is None:
            around = np.roll(pos, -1, axis=1) - np.roll(pos, 1, axis=1)
            norm = unit(np.cross(around, np.gradient(pos, axis=0)))
        faces = rings(*pos.shape[:2])[2] + self.count
        self.parts.append(
            (
                np.concatenate(
                    (pos, norm, np.broadcast_to(color, pos.shape)), axis=2
                ).reshape(-1, 9),
                faces,
            )
        )
        self.count += pos.shape[0] * pos.shape[1]

    def ball(self, center, r, color, rotation=None, n=16):
        if rotation is None:
            rotation = np.eye(3)
        s, c, _ = rings(n // 2 + 1, n)
        t = np.linspace(-np.pi / 2, np.pi / 2, n // 2 + 1)[:, None]
        q = np.stack((np.cos(t) * s, np.sin(t) + 0 * s, np.cos(t) * c), axis=2)
        self.add((q * r) @ rotation.T + center, color, unit(q / r) @ rotation.T)

    def tube(self, points, radii, color, end=None):
        path = spline(np.column_stack((points, radii)), 4)
        center = path[:, :3]
        tangent = unit(np.gradient(center, axis=0))
        normal = unit(np.cross(tangent[0], np.eye(3)[np.argmin(abs(tangent[0]))]))
        frames = []
        for t in tangent:
            normal = unit(normal - t * np.dot(normal, t))
            frames.append(normal)
        s, c, _ = rings(len(path), 18)
        radial = (
            np.array(frames)[:, None] * c[:, None]
            + np.cross(tangent, frames)[:, None] * s[:, None]
        )
        positions = center[:, None] + path[:, None, 3:] * radial
        if end is not None:
            u = np.clip(np.linspace(-4, 2, len(path)), 0, 1)[:, None, None]
            color = color * (1 - u) + end * u
        self.add(positions, color)

    def arrays(self):
        v, f = zip(*self.parts)
        return np.vstack(v).astype("f4"), np.vstack(f).astype("i4")


def body(mesh, rot):
    # 手工拟合各高度截面的横半径、深半径和前后偏移。
    profile = [
        (-0.92, 0.001, 0.001, 0.06),
        (-0.89, 0.13, 0.14, 0.06),
        (-0.80, 0.24, 0.24, 0.06),
        (-0.65, 0.295, 0.29, 0.07),
        (-0.43, 0.34, 0.35, 0.045),
        (-0.25, 0.41, 0.405, 0),
        (-0.04, 0.54, 0.49, 0),
        (0.26, 0.68, 0.62, 0.035),
        (0.58, 0.745, 0.70, 0.08),
        (0.84, 0.72, 0.68, 0.085),
        (1.05, 0.61, 0.58, 0.07),
        (1.21, 0.43, 0.4, 0.05),
        (1.29, 0.22, 0.21, 0.04),
        (1.315, 0.001, 0.001, 0.04),
    ]
    y, w, d, z = spline(profile, 11).T[:, :, None]
    s, c, _ = rings(len(y), 144)
    pos = np.stack([w * s, y + 0 * s, z + d * c], axis=-1)
    patch = np.clip(
        (1 - (s / 0.91) ** 2 - ((y - 0.42) / 0.49) ** 2) * 6 + 0.5, 0, 1
    ) * (c > 0)
    color = GOLD + patch[:, :, None] * (np.array([1.0, 0.89, 0.69]) - GOLD)
    color = color * np.clip(1 - y[:, :, None] * np.array([0, 0.085, 0.12]), 0.8, 1.2)
    mesh.add(pos @ rot.T, color)
    for sign in (-1, 1):
        eye = np.array([sign * 0.168, -0.696, 0.284])
        for delta, r, col in [
            ([0, 0, 0], 0.082, [0.39, 0.61, 0.20]),
            ([0, 0.006, 0.047], 0.049, [0.027, 0.038, 0.019]),
            ([-0.015, -0.012, 0.092], 0.009, [1, 1, 0.92]),
        ]:
            mesh.ball(rot @ (eye + delta), r, np.array(col), n=24)
    lip = np.array(
        [
            [x, -0.542 - 1.6 * x * x, 0.383 - 1.48 * x * x]
            for x in np.linspace(-0.119, 0.119, 7)
        ]
    )
    mesh.tube(
        lip @ rot.T,
        [0.001, 0.007, 0.009, 0.009, 0.009, 0.007, 0.001],
        [0.27, 0.10, 0.04],
    )


def model(pose=None, angle=0):
    mesh = Mesh()
    if pose is None:
        origin = np.zeros(2)
        scale = 1.0
        axis = np.eye(3)
    else:
        origin = pose.midpoint("shoulder")
        scale = max(4.0, pose.torso * 1.24)
        dy = unit(pose.midpoint("hip") - origin)
        if pose.has_legs:
            origin = origin + 0.23 * scale * dy
        axis = np.array([[dy[1], dy[0], 0], [-dy[0], dy[1], 0], [0, 0, 1]])
        angle = np.clip(facing_score(pose) * 1.8, -1.0, 1.0)
        if pose.back_facing:
            angle = np.pi - angle
    rot = axis @ yaw(angle)
    body(mesh, rot)
    for sign, side in [(1, "left"), (-1, "right")]:
        shoulder = rot @ [sign * 0.395, -0.038, 0]
        hip = rot @ [sign * 0.295, 0.94, 0]
        if pose is None:
            elbow = rot @ [sign * 0.78, 0.20, 0.12]
            wrist = rot @ [sign * 1.06, 0.49, 0.24]
            knee = rot @ [sign * 0.47, 1.37, 0.09]
            ankle = rot @ [sign * 0.47, 1.70, 0]
            foot_rot = rot @ yaw(sign * 0.48)
        else:

            def target(part, depth, side=side):
                return np.r_[(pose.xy[side + "_" + part] - origin) / scale, depth]

            dz = pose.z.get(side + "_shoulder", 0) - pose.z.get(side + "_wrist", 0)
            elbow = target("elbow", 0.35 + shoulder[2])
            wrist = target("wrist", np.clip(0.68 + dz, 0.12, 0.98))
            # 手臂跨过腹部时，把肘和腕放到躯干前方，防止上臂陷入腹部。
            if not pose.back_facing:
                lateral = min(abs(point[:2] @ axis[:2, 0]) for point in (wrist, elbow))
                weight = np.clip((0.86 - lateral) / 0.28, 0.0, 1.0)
                for point, depth in ((shoulder, 0.23), (elbow, 0.78), (wrist, 0.85)):
                    point[2] += weight * max(0.0, depth - point[2])
            if pose.has_legs:
                knee = target("knee", hip[2] + 0.18)
                ankle = target("ankle", hip[2] + 0.02)
                contact = pose.xy.get(side + "_contact")
                if contact is not None:
                    ankle[1] = (contact[1] - origin[1]) / scale - 0.099
                # 抬膝时让小腿沿腹部前缘弯折，落脚时连续恢复站姿深度。
                lift = np.clip((1.39 - ankle[:2] @ dy) / 0.53, 0.0, 1.0)
                if not pose.back_facing:
                    knee[2] += lift * max(0.0, 0.69 - knee[2])
                    ankle[2] += lift * max(0.0, 0.85 - ankle[2])
                knee[:2] += 0.075 * sign * axis[:2, 0] * np.cos(angle)
                foot_rot = axis @ yaw(angle + sign * 0.55)
        # 连续截面穿过肘和膝，完整的手指、眼球和脚掌参与深度测试。
        direction = unit(wrist - elbow)
        palm = wrist + 0.09 * direction
        mesh.tube(
            [
                shoulder - 0.09 * unit(elbow - shoulder),
                shoulder,
                (shoulder + elbow) / 2,
                elbow,
                (elbow + wrist) / 2,
                wrist,
                palm,
                palm + 0.065 * direction,
            ],
            [0.01, 0.185, 0.187, 0.165, 0.15, 0.10, 0.097, 0.005],
            GOLD,
            BROWN,
        )
        cross = unit(np.cross(direction, [0, 0, 1]))
        for i in range(4):
            off = (i - 1.5) * 0.042 * cross
            start = palm + off
            stop = start + direction * (0.125 - 0.016 * abs(i - 1.5)) + 0.23 * off
            mesh.tube(
                [start - 0.06 * direction, start, stop, stop + 0.02 * direction],
                [0.001, 0.028, 0.022, 0.001],
                BROWN,
            )
        mesh.ball(palm - 0.088 * sign * cross, 0.043, BROWN)
        if pose is None or pose.has_legs:
            mesh.tube(
                [
                    hip - 0.12 * unit(knee - hip),
                    hip,
                    (hip + knee) / 2,
                    knee,
                    (knee + ankle) / 2,
                    ankle,
                    ankle + 0.045 * axis[:, 1],
                ],
                [0.01, 0.255, 0.234, 0.17, 0.136, 0.088, 0.002],
                GOLD,
                BROWN,
            )
            mesh.ball(
                ankle + foot_rot @ [0, 0.033, 0.078],
                [0.119, 0.073, 0.203],
                BROWN,
                foot_rot,
            )
            for i in (-1, 0, 1):
                mesh.ball(
                    ankle + foot_rot @ [i * 0.071, 0.055, 0.224],
                    [0.048, 0.044, 0.095 - 0.016 * abs(i)],
                    BROWN,
                    foot_rot,
                )
    v, f = mesh.arrays()
    return v, f, origin, scale


VERT = """#version 330
in vec3 pos,normal,color;
out vec3 n,base;
uniform vec2 center,extent;
uniform float size;
void main(){
 vec2 p=(pos.xy*size+center)/extent*2.-1.;
 gl_Position=vec4(p,-pos.z*.2,1.);
 n=normal;
 base=color;
}"""
FRAG = """#version 330
in vec3 n,base;
out vec4 frag;
uniform vec3 gain;
void main(){
 vec3 N=normalize(n);
 vec3 L=normalize(vec3(-.53,-.84,.62));
 float diffuse=clamp(.52+.48*dot(N,L),0.,1.);
 float rim=pow(1.-abs(N.z),3.)*max(0.,N.x-.7*N.y);
 float spec=pow(max(0.,dot(N,normalize(L+vec3(0,0,1)))),26.);
 vec3 c=base*(vec3(.55,.43,.38)+diffuse*vec3(.56,.66,.74));
 frag=vec4(gain*(c+rim*.17+spec*.067),1.);
}"""


def render(size, pose=None, angle=0, light=None):
    import moderngl as gl

    from .composite import paint_contact_shadow

    if not hasattr(_threads, "ctx"):
        ctx = gl.create_standalone_context(backend="egl")
        ctx.gc_mode = "auto"
        _threads.program = ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
        _threads.ctx = ctx
    ctx = _threads.ctx
    program = _threads.program
    width, height = size
    v, f, origin, scale = model(pose, angle)
    if pose is None:
        scale = min(width / 2.94, height / 2.97)
        origin = np.array([width * 0.5, height * 0.35])
    program["extent"].value = (width, height)
    program["center"].value = tuple(origin)
    program["size"].value = float(scale)
    program["gain"].value = tuple(light.gain) if light else (1.0, 1.0, 1.0)
    ctx.enable_only(gl.DEPTH_TEST)
    aa = 2 if max(size) <= 1600 else 1
    with ctx.scope(
        framebuffer=(
            fb := ctx.simple_framebuffer(
                (width * aa, height * aa), components=4, dtype="f1"
            )
        ),
        enable_only=gl.DEPTH_TEST,
    ):
        fb.clear()
        vb = ctx.buffer(v)
        ib = ctx.buffer(f)
        vao = ctx.simple_vertex_array(
            program, vb, "pos", "normal", "color", index_buffer=ib
        )
        vao.render()
        pixels = np.frombuffer(fb.read(components=4), np.uint8).reshape(
            height * aa, width * aa, 4
        )
    vao.release()
    vb.release()
    ib.release()
    fb.release()
    rgba = (
        cv2.resize(pixels, (width, height), interpolation=cv2.INTER_AREA).astype("f4")
        / 255
    )
    if pose is not None:
        shadow = np.zeros_like(rgba)
        for side in ("left", "right"):
            contact = pose.xy.get(side + "_contact")
            if contact is not None:
                paint_contact_shadow(shadow, contact, scale)
        rgba += shadow * (1 - rgba[:, :, 3:])
    rgba[:, :, :3] /= np.maximum(rgba[:, :, 3:], 1e-6)
    return np.uint8(np.clip(rgba * 255 + 0.5, 0, 255))


def export_glb(path):
    import trimesh

    v, f, _, _ = model()
    flip = np.array([1, -1, 1])
    mesh = trimesh.Trimesh(
        vertices=v[:, :3] * flip,
        faces=f[:, ::-1],
        vertex_normals=v[:, 3:6] * flip,
        vertex_colors=np.uint8(255 * np.clip(v[:, 6:9], 0, 1) ** 2.2),
        process=False,
    )
    mesh.export(str(path), include_normals=True)
