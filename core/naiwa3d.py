"""奶娃的参数化三维网格。坐标为屏幕 x 向右、y 向下、z 朝相机。"""

from functools import lru_cache
from threading import local

import cv2
import numpy as np

from . import sculpt
from .softbody import deform
from .vision import facing_score

TITLE = "奶娃 3D"
SCULTA = "奶娃 3D · Sculta"
TITLES = (TITLE, SCULTA, sculpt.TITLE)
GOLD = np.array([1.0, 0.783, 0.225])
BROWN = np.array([0.42, 0.296, 0.14])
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
    tube_columns = 32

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

    def ball(self, center, r, color, rotation=None, n=28):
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
        s, c, _ = rings(len(path), self.tube_columns)
        radial = (
            np.array(frames)[:, None] * c[:, None]
            + np.cross(tangent, frames)[:, None] * s[:, None]
        )
        positions = center[:, None] + path[:, None, 3:] * radial
        if end is not None:
            u = np.clip(np.linspace(-4, 2, len(path)), 0, 1)[:, None, None]
            u = u**2 * (3 - 2 * u)
            color = color * (1 - u) + end * u
        self.add(positions, color)

    def arrays(self):
        v, f = zip(*self.parts)
        return np.vstack(v).astype("f4"), np.vstack(f).astype("i4")


@lru_cache(maxsize=1)
def profile_samples():
    # 手工拟合各高度截面的横半径、深半径和前后偏移。
    profile = [
        (-0.92, 0.001, 0.001, 0.06),
        (-0.89, 0.13, 0.14, 0.06),
        (-0.80, 0.24, 0.24, 0.06),
        (-0.65, 0.302, 0.308, 0.07),
        (-0.43, 0.332, 0.343, 0.052),
        (-0.25, 0.402, 0.403, 0.01),
        (-0.04, 0.565, 0.48, 0),
        (0.26, 0.702, 0.625, 0.035),
        (0.58, 0.762, 0.70, 0.08),
        (0.84, 0.735, 0.675, 0.085),
        (1.05, 0.61, 0.58, 0.07),
        (1.21, 0.43, 0.4, 0.05),
        (1.29, 0.22, 0.21, 0.04),
        (1.315, 0.001, 0.001, 0.04),
    ]
    return spline(profile, 15)


def body(mesh, rot):
    y, w, d, z = profile_samples().T[:, :, None]
    s, c, _ = rings(len(y), 144)
    pos = np.stack([w * s, y + 0 * s, z + d * c], axis=-1)
    patch = np.clip(
        (1 - (s / 0.91) ** 2 - ((y - 0.413) / 0.462) ** 2) * 6 + 0.5, 0, 1
    ) * (c > 0)
    color = GOLD + patch[:, :, None] * (np.array([1.0, 0.883, 0.696]) - GOLD)
    color = color * np.clip(1 - y[:, :, None] * np.array([0, 0.06, 0.112]), 0.8, 1.2)
    cheeks = np.exp(
        -(((np.abs(pos[:, :, 0]) - 0.20) / 0.113) ** 2) - ((y + 0.53) / 0.101) ** 2
    ) * (c > 0)
    color -= cheeks[:, :, None] * np.array([0, 0.053, 0.024])
    mesh.add(pos @ rot.T, color)
    for sign in (-1, 1):
        eye = np.array([sign * 0.172, -0.698, 0.282])
        for delta, r, col in [
            ([0, 0, 0], [0.085, 0.086, 0.068], [0.37, 0.60, 0.21]),
            ([0, 0.006, 0.052], [0.049, 0.05, 0.025], [0.027, 0.038, 0.019]),
            ([-0.017, -0.014, 0.074], 0.008, [1, 1, 0.92]),
        ]:
            mesh.ball(rot @ (eye + delta), r, np.array(col), rot, n=40)
    lip = np.array(
        [
            [x, -0.543 - 0.93 * x * x, 0.384 - 1.65 * x * x]
            for x in np.linspace(-0.119, 0.119, 7)
        ]
    )
    mesh.tube(
        lip @ rot.T,
        [0.001, 0.007, 0.009, 0.009, 0.009, 0.007, 0.001],
        [0.27, 0.10, 0.04],
    )


def blend_root(mesh, rot, start, end, radius, width):
    """沿两个曲面的交线圆滑过渡。距离由肢体胶囊及躯干截面近似。"""
    torso = mesh.parts[0][0]
    limb = mesh.parts[-1][0]
    limit = 1.27 if radius > 0.22 else 0.94
    delta = end - start
    t = np.sum((torso[:, :3] - start) * delta, axis=1) / max(delta @ delta, 1e-6)
    offset = torso[:, :3] - start - t.clip(0, 1)[:, None] * delta
    dist = np.linalg.norm(offset, axis=1)
    near = (dist < radius + width) & (t < limit)
    v = torso[near]
    other = unit(offset[near])
    gap = dist[near] - radius
    fade = np.clip((limit - t[near]) / 0.42, 0, 1)
    soften(v, other, gap, fade, width)
    torso[near] = v
    # 由躯干中心向外采样剖面，避免在腹部下沿以高度查表导致法线突变。
    local = limb[:, :3] @ rot
    y, w, d, z = profile_samples().T
    polar = np.arctan2(y - 0.57, w)
    query = np.arctan2(local[:, 1] - 0.57, np.hypot(local[:, 0], local[:, 2] - 0.065))
    height, rx, rz, cz, slope = [
        np.interp(query, polar, a) for a in (y, w, d, z, np.gradient(w, y))
    ]
    x = local[:, 0] / rx
    depth = (local[:, 2] - cz) / rz
    other = unit(np.column_stack((x, -slope, depth))) @ rot.T
    gap = ((np.hypot(x, depth) - 1) * rx - slope * (local[:, 1] - height)) / np.hypot(
        1, slope
    )
    limb[:, 6:9] *= 1 - np.clip(local[:, 1:2], 0, 1.25) * np.array([0, 0.048, 0.084])
    fade = np.clip(
        (limit - (limb[:, :3] - start) @ delta / max(delta @ delta, 1e-6)) / 0.42, 0, 1
    )
    soften(limb, other, gap, fade, width)


def soften(v, other, gap, fade, width):
    n = v[:, 3:6]
    weight = (np.clip(1 - np.abs(gap) / width, 0, 1) * fade)[:, None]
    weight *= np.clip((np.sum(n * other, axis=1, keepdims=True) + 0.85) * 2, 0, 1)
    n[:] = unit(n + (other - n) * 0.5 * weight)
    v[:, :3] += n * weight**2 * width * 0.23


def shade_torso(mesh, segments):
    """用四肢对躯干的近场遮蔽近似柔和接触影。"""
    v = mesh.parts[0][0]
    shade = np.zeros(len(v))
    for a, b, radius in segments:
        axis = b - a
        delta = a - v[:, :3]
        u = np.clip(-np.sum(delta * axis, axis=1) / max(axis @ axis, 1e-6), 0, 1)
        delta += u[:, None] * axis
        d = np.linalg.norm(delta, axis=1)
        facing = np.clip(np.sum(delta * v[:, 3:6], axis=1) / np.maximum(d, 0.001), 0, 1)
        shade = np.maximum(shade, facing * np.clip(1 - (d - radius) / 0.34, 0, 1) ** 2)
    v[:, 6:9] *= 1 - shade[:, None] * np.array([0.33, 0.39, 0.43])


def _pose_mesh(pose, carved=False, angle=0.0, *, sculta=False):
    targets = []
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
        angle = getattr(pose, "yaw_radians", None)
        if angle is None:
            angle = np.clip(facing_score(pose) * 1.8, -1.0, 1.0)
            if pose.back_facing:
                angle = np.pi - angle
    rot = axis @ yaw(angle)
    if not sculta:
        body(mesh, rot)
    legs = []
    occluders = []
    for sign, side in [(1, "left"), (-1, "right")]:
        shoulder = rot @ [sign * 0.415, -0.019, 0]
        hip = rot @ [sign * 0.31, 0.963, 0]
        if pose is None:
            elbow = rot @ [sign * 0.748, 0.237, 0.205]
            wrist = rot @ [sign * 0.967, 0.508, 0.453]
            knee = rot @ [sign * 0.539, 1.355, 0.093]
            ankle = rot @ [sign * 0.538, 1.68, 0]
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
            if sculta:
                # 胸廓与上臂已经共用皮肤，肩根只承担部分向前位移。
                rest_depth = (rot @ [sign * 0.415, -0.019, 0])[2]
                shoulder[2] = 0.59 * rest_depth + 0.41 * shoulder[2]
                if not pose.back_facing:
                    far = np.clip(-rest_depth * 3.4, 0.0, 1.0)
                    shoulder[:2] += axis[:2, 1] * (0.055 * far)
                    # 手贴腹时肘部稍向外，避免前臂嵌进腹斑。
                    near = np.clip(
                        (0.82 - abs(wrist[:2] @ axis[:2, 0])) / 0.48, 0.0, 1.0
                    )
                    wrist[2] += near * max(0.0, 0.99 - wrist[2])
                    elbow[2] += near * max(0.0, 0.81 - elbow[2])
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
                # 支撑脚保持水平，减弱躯干转动对脚尖的牵引。
                foot_angle = angle - 0.53 * np.sin(angle) + sign * 0.73
                if sculta:
                    # 髋部后收，屈膝时由腹部覆盖大腿上沿。
                    hip[2] -= 0.105
                    knee[2] -= 0.08 * (1 - lift)
                    foot_angle = angle * 0.47 + sign * 0.916
                foot_rot = (
                    yaw(foot_angle) if contact is not None else axis @ yaw(foot_angle)
                )
        if carved or sculta:
            if pose is not None:
                targets.extend(
                    [
                        (shoulder, elbow),
                        (elbow, wrist),
                        (hip, knee),
                        (knee, ankle),
                        (ankle, foot_rot @ yaw(-sign * 0.48)),
                    ]
                )
                occluders.extend([(shoulder, elbow, 0.18), (elbow, wrist, 0.15)])
            continue
        # 连续截面穿过肘和膝，完整的手指、眼球和脚掌参与深度测试。
        direction = unit(wrist - elbow)
        palm = wrist + 0.09 * direction
        mesh.tube(
            [
                shoulder - 0.09 * unit(elbow - shoulder),
                shoulder,
                (shoulder + elbow) / 2,
                0.084 * shoulder + 0.832 * elbow + 0.084 * wrist,
                (elbow + wrist) / 2,
                wrist,
                palm,
                palm + 0.065 * direction,
            ],
            [0.01, 0.203, 0.188, 0.167, 0.156, 0.10, 0.097, 0.005],
            GOLD,
            BROWN,
        )
        blend_root(mesh, rot, shoulder, elbow, 0.194, 0.163)
        occluders.extend([(shoulder, elbow, 0.18), (elbow, palm, 0.145)])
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
                    0.57 * hip + 0.43 * knee,
                    0.13 * hip + 0.74 * knee + 0.13 * ankle,
                    0.54 * knee + 0.46 * ankle,
                    ankle,
                    ankle + 0.045 * axis[:, 1],
                ],
                [0.01, 0.255, 0.235, 0.185, 0.143, 0.088, 0.002],
                GOLD,
                BROWN,
            )
            blend_root(mesh, rot, hip, knee, 0.226, 0.185)
            legs.append(mesh.parts[-1][0])
            occluders.append((knee, ankle, 0.14))
            mesh.ball(
                ankle + foot_rot @ [0, 0.033, 0.078],
                [0.123, 0.073, 0.217],
                BROWN,
                foot_rot,
            )
            for i in (-1, 0, 1):
                mesh.ball(
                    ankle + foot_rot @ [i * 0.071, 0.055, 0.239],
                    [0.048, 0.044, 0.095 - 0.016 * abs(i)],
                    BROWN,
                    foot_rot,
                )
    if carved or sculta:
        vertices, faces = sculpt.pose_skin(
            rot, targets, axis, pose.spring if pose else None, sculta=sculta
        )
        if sculta:
            mesh.parts = [(vertices, faces)]
        else:
            # 保留可独立控制的眼球和嘴线，替换底模的躯干和四肢。
            offset = len(vertices) - len(mesh.parts[0][0])
            mesh.parts = [
                (vertices, faces),
                *((v, f + offset) for v, f in mesh.parts[1:]),
            ]
            mesh.parts[-1][0][:, :3] += 0.004 * rot[:, 2]
    elif pose is not None and pose.spring is not None:
        deform(mesh.parts[0][0], axis, pose.spring)
        for leg in legs:
            deform(leg, axis, pose.spring, leg_columns=mesh.tube_columns)
    if sculta and targets:
        # 将手臂在腹部投下的软影限制在躯干上，避免手给自己上色。
        skin = mesh.parts[0][0]
        torso_ids = sculpt.skin(True)[2][0][0]
        torso = skin[torso_ids]
        shadow = np.zeros(len(torso))
        for start, end, radius in occluders:
            delta = end - start
            rel = torso[:, :3] - start
            u = np.clip((rel * delta).sum(1) / max(delta @ delta, 1e-8), 0, 1)
            distance = rel - u[:, None] * delta
            gap = -distance[:, 2]
            d = np.linalg.norm(distance[:, :2] - [0.036, 0.072], axis=1)
            alpha = (
                np.exp(-((d / (radius + 0.067)) ** 2) * 1.33)
                * np.clip(gap / 0.14, 0, 1)
                * np.clip((1.03 - gap) / 0.49, 0, 1)
            )
            shadow = np.maximum(shadow, alpha)
        # 阴影向指尖延伸，补足手掌贴近腹部的位置。
        for j in (1, 6):
            a, b = targets[j]
            palm = b + 0.085 * unit(b - a)
            delta = torso[:, :3] - palm
            d = np.linalg.norm(delta[:, :2] - [0.018, 0.055], axis=1)
            shadow = np.maximum(
                shadow,
                np.exp(-((d / 0.157) ** 2))
                * np.clip(-delta[:, 2] / 0.15, 0, 1)
                * np.clip((0.73 + delta[:, 2]) / 0.37, 0, 1),
            )
        # 腋下和腿根遮蔽取决于关节与躯干的实际距离。
        for j in (0, 5):
            a, b = targets[j]
            mid = 0.26 * a + 0.74 * b
            delta = torso[:, :3] - mid
            shadow = np.maximum(
                shadow,
                np.exp(-np.sum((delta / [0.196, 0.216, 0.31]) ** 2, axis=1))
                * 0.79
                * np.clip(-delta[:, 2] / 0.10, 0, 1),
            )
        skin[torso_ids, 6:9] *= 1 - shadow[:, None] * [0.39, 0.48, 0.51]
    else:
        shade_torso(mesh, occluders)
    v, f = mesh.arrays()
    return v, f, origin, scale, rot


@lru_cache(maxsize=1)
def _rest_mesh():
    return _pose_mesh(None)


def _build(pose=None, angle=0):
    if pose is not None:
        return _pose_mesh(pose)
    # 固定顶点顺序，避免转台上手指始终朝向镜头或管状截面突然翻转。
    vertices, faces, origin, scale, _ = _rest_mesh()
    rot = yaw(angle)
    v = vertices.copy()
    v[:, :3] = vertices[:, :3] @ rot.T
    v[:, 3:6] = vertices[:, 3:6] @ rot.T
    return v, faces.copy(), origin.copy(), scale, rot


def model(pose=None, angle=0):
    return _build(pose, angle)[:4]


VERT = """#version 330
in vec3 pos,normal,color;
out vec3 n,base,rest;
uniform mat3 inversePose;
uniform vec2 center,extent;
uniform float size;
void main(){
 vec2 p=(pos.xy*size+center)/extent*2.-1.;
 gl_Position=vec4(p,-pos.z*.2,1.);
 rest=inversePose*pos;
 n=normal;
 base=color;
}"""
FRAG = """#version 330
in vec3 n,base,rest;
out vec4 frag;
uniform vec3 gain;
uniform float lateral,contrast;
uniform bool velvet;

float hash(vec3 p){
    p=fract(p*.1031);
    p+=dot(p,p.yzx+33.33);
    return fract((p.x+p.y)*p.z);
}
float noise3(vec3 p){
    vec3 f=fract(p), i=floor(p);
    f=f*f*(3.-2.*f);
    vec2 a=vec2(hash(i),hash(i+vec3(0,0,1)));
    vec2 b=vec2(hash(i+vec3(1,0,0)),hash(i+vec3(1,0,1)));
    vec2 c=vec2(hash(i+vec3(0,1,0)),hash(i+vec3(0,1,1)));
    vec2 d=vec2(hash(i+vec3(1,1,0)),hash(i+vec3(1)));
    vec2 xy=mix(mix(a,b,f.x),mix(c,d,f.x),f.y);
    return mix(xy.x,xy.y,f.z)-.5;
}
void main(){
    vec3 N=normalize(n);
    vec3 L=normalize(vec3(-.53+.85*lateral,-.86,.57));
    float diffuse=clamp(.55+.45*dot(N,L),0.,1.);
    diffuse=mix(.70,diffuse,.66+.34*contrast);
    float rim=pow(max(0.,1.-abs(N.z)),2.4)*max(0.,N.x-.62*N.y);
    float gloss=pow(max(0.,dot(N,normalize(L+vec3(0,0,1)))),42.);
    float skin=smoothstep(.52,.85,base.r);
    // 毛绒的掠射光和颜色起伏随物体转动，高频细节在远处衰减。
    float detail=1.-smoothstep(.003,.014,length(fwidth(rest)));
    float fiber=.013*noise3(rest*12.)+.018*noise3(rest*44.)+
                detail*.041*noise3(rest*165.);
    vec3 c=base*(vec3(.54,.408,.35)+diffuse*vec3(.54,.68,.745));
    c+=skin*(vec3(.99,.85,.51)*rim*.25+fiber+vec3(.015,.022,.018)*gloss);
    c+=vec3(.10)*gloss*(1.-skin);
    if(velvet){
        // 细绒的明暗随表面法线变化；保留虹膜和瞳孔的镜面反光。
        float nap=.019*noise3(rest*6.)+.015*noise3(rest*21.)+detail*.016*noise3(rest*112.);
        float bounce=pow(1.-clamp(N.z,0.,1.),3.)*.044;
        vec3 warm=base*(vec3(.701,.611,.487)+diffuse*vec3(.27,.365,.507));
        c=mix(c,warm,skin*.83);
        c+=skin*(vec3(nap)+vec3(1.,.79,.44)*bounce
                 +vec3(.004,.01,.021)*smoothstep(.28,.90,diffuse));
        c+=vec3(.16,.185,.14)*gloss*max(0.,base.g-base.r);
    }
    frag=vec4(gain*c,1.);
}"""


def render(size, pose=None, angle=0, light=None, *, carved=False, sculta=False):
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
    if (carved or sculta) and (pose is None or pose.has_legs):
        v, f, origin, scale, rot = _pose_mesh(pose, carved, angle, sculta=sculta)
    else:
        v, f, origin, scale, rot = _build(pose, angle)
    program["velvet"].value = sculta
    program["inversePose"].write(rot.astype("f4").tobytes())
    program["lateral"].value = float(light.lateral) if light else 0.0
    program["contrast"].value = float(light.contrast) if light else 0.72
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
