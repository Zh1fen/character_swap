"""Sculta-Pipe 造型，融合皮肤，生成可实时驱动的奶娃。"""

import argparse
import subprocess
from pathlib import Path

import mcubes
import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from core.sculpt import REST

ROOT = Path("assets/naiwa3d")


def ramp(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def read_parts(source):
    scene = trimesh.load_scene(source)
    for name in scene.graph.nodes_geometry:
        transform, key = scene.graph[name]
        m = scene.geometry[key].copy().apply_transform(transform)
        m.apply_transform(np.diag([1.0, -1.0, 1.0, 1.0]))
        yield name, m


def fuse(parts, step=0.012):
    # 软化肩髋处的相交边界，在手指和面部保留较窄的滤波半径。
    lower = np.array([-1.32, -1.09, -0.85])
    shape = np.ceil(np.array([2.64, 3.0, 1.84]) / step).astype(int)
    grid = np.zeros(shape, "f")
    samples = []
    for name, m in parts.items():
        v = m.voxelized(step).fill()
        pts = np.rint((v.points - lower) / step).astype(int)
        grid[tuple(pts.T)] = 1
        label = 0
        if name != "torso":
            label = 1 if "L" in name else 6
            if name.startswith("leg"):
                label += 2
            elif name.startswith(("foot", "toe")):
                label += 4
            elif not name.startswith("arm"):
                label += 1
        samples.append(np.column_stack((m.vertices, np.full(len(m.vertices), label))))
    # 接缝处做宽范围平滑，末端保留手指和脚趾。
    x = abs(np.arange(shape[0]) * step + lower[0])[:, None, None]
    y = (np.arange(shape[1]) * step + lower[1])[None, :, None]
    factor = ramp((0.96 - x) / 0.22) * ramp((y + 0.41) / 0.3) * ramp((1.66 - y) / 0.26)
    field = gaussian_filter(grid, 1.42)
    field += (gaussian_filter(grid, 0.059 / step) - field) * factor
    p, f = mcubes.marching_cubes(field, 0.51)
    surface = trimesh.Trimesh(p * step + lower, f, process=False)
    if surface.volume < 0:
        surface.invert()
    # Taubin 平滑减少采样格点印痕。
    trimesh.smoothing.filter_taubin(surface, lamb=0.53, nu=0.51, iterations=10)
    return surface, np.vstack(samples)


def rig(m, samples):
    p = m.vertices
    ref = cKDTree(samples[:, :3])
    labels = samples[ref.query(p)[1], 3].astype(int)
    w = np.eye(len(REST), dtype="f")[labels]
    for j in (1, 3, 6, 8):
        a, b = REST[j]
        ids = labels == j
        t = (p[ids] - a) @ (b - a) / np.sum((b - a) ** 2)
        w[ids, j + 1] = ramp((t - 0.61) / 0.69)
        w[ids, j] = 1 - w[ids, j + 1]
    a, b = m.edges.T
    mat = coo_matrix((np.ones(len(a), "f"), (a, b)), shape=(len(p), len(p))).tocsr()
    div = np.asarray(mat.sum(1)).clip(min=1)
    for _ in range(52):
        w = 0.2 * w + 0.8 * (mat @ w) / div
    # 腋下沿着表面继续扩散，胸口和下腹保持对脊柱的约束。
    smooth = w.copy()
    for _ in range(104):
        smooth = mat @ smooth / div
    x, y, _ = p.T
    influence = np.maximum(
        ramp((0.38 - abs(y)) / 0.24), ramp((0.25 - abs(y - 1.14)) / 0.18)
    )
    w += (smooth - w) * influence[:, None]
    for i in (1, 6):
        keep = ramp((abs(x) - 0.32) / 0.34) * ramp((y + 0.19) / 0.17)
        w[:, 0] += w[:, i] * (1 - keep)
        w[:, i] *= keep
    w[w < 0.005] = 0
    return w / w.sum(1, keepdims=True)


def paint(m, w):
    p = m.vertices.copy()
    x, y, z = p.T
    front = ramp((z - 0.18) / 0.16)
    r = np.hypot((abs(x) - 0.174) / 0.089, (y + 0.71) / 0.084)
    z += front * (
        0.013 * np.exp(-(((r - 0.96) / 0.26) ** 2)) - 0.012 * np.exp(-2 * r * r)
    )
    lip = y + 0.551 + 0.67 * x * x
    z += (
        front
        * np.exp(-((x / 0.123) ** 6))
        * (
            0.009 * np.exp(-(((lip - 0.023) / 0.019) ** 2))
            - 0.008 * np.exp(-((lip / 0.019) ** 2))
        )
    )
    tint = (
        np.exp(-(((abs(x) - 0.147) / 0.164) ** 2) - ((y + 0.559) / 0.103) ** 2) * front
    )
    base = np.tile([1.0, 0.813, 0.263], (len(p), 1))
    base -= ramp((y + 0.24) / 1.38)[:, None] * [0.018, 0.136, 0.095]
    base -= (
        np.exp(-(((y + 0.434) / 0.116) ** 2))[:, None]
        * front[:, None]
        * [0.015, 0.089, 0.031]
    )
    base -= tint[:, None] * [0.024, 0.075, 0.041]
    base += np.exp(-(((y + 0.865) / 0.236) ** 2))[:, None] * [0, 0.05, 0.063]
    # 原图腹斑上窄下宽，边缘向奶黄色渐变。
    bib = 1 - (x / (0.678 + 0.159 * (y - 0.4))) ** 2 - ((y - 0.414) / 0.478) ** 2
    patch = (
        ramp(0.5 + bib * (19 - 17.5 * ramp((y - 0.155) / 0.62)))
        * front
        * ramp((w[:, 0] - 0.38) * 2.8)
    )
    # 将腹斑限定在身前的曲面，避免大幅抬臂时向腋窝延伸。
    patch *= ramp((z - 0.36) / 0.14)
    base += patch[:, None] * ([0.989, 0.881, 0.699] - base)
    fingers = ramp(
        ((abs(x) - 0.967) * 0.54 + (y - 0.508) * 0.68 + (z - 0.453) * 0.48 + 0.106)
        / 0.184
    ) * (w[:, 2] + w[:, 7])
    dark = np.maximum(fingers, ramp((y - 1.56) / 0.134))
    base += dark[:, None] * ([0.435, 0.318, 0.165] - base)
    # 末端脚趾朝外，脚底共面。
    foot = ramp((y - 1.593) / 0.11)
    x += np.sign(x) * 0.45 * foot * z
    z += 0.27 * foot * z
    y[:] = np.minimum(y, 1.784)
    m.vertices = p
    return base


def generate(source, dest):
    parts = dict(read_parts(source))
    toes = {k: parts.pop(k) for k in list(parts) if k.startswith("toe")}
    fingers = {k: parts.pop(k) for k in list(parts) if k.startswith("finger")}
    face = {
        k: parts.pop(k)
        for k in list(parts)
        if k.startswith(("eye", "pupil", "spark", "smile"))
    }
    # 腹部自由盖在腿根上。分开重建两个封闭表面，大跨步不会把肚子横向抻平。
    lower = {k: parts.pop(k) for k in list(parts) if k.startswith(("leg", "foot"))}
    mesh, samples = fuse(parts)
    legs, leg_samples = fuse(lower)
    leg_w = rig(legs, leg_samples)
    leg_c = paint(legs, leg_w)
    leg_c *= 1 - 0.20 * ramp((1.32 - legs.vertices[:, 1]) / 0.39)[:, None]
    weights = rig(mesh, samples)
    # 恢复 Sculta 原始细分头型，减少体素采样对脸颊高光的影响。
    from scipy.interpolate import CubicSpline

    cap = parts["torso"].vertices
    rows = []
    for level in np.unique(cap[:, 1].round(5)):
        ring = cap[np.abs(cap[:, 1] - level) < 0.0000051]
        if len(ring) >= 32:
            rows.append(
                [
                    level,
                    np.ptp(ring[:, 0]) / 2,
                    np.ptp(ring[:, 2]) / 2,
                    np.mean(ring[:, 2]),
                ]
            )
    rows = np.asarray(rows)
    pts = mesh.vertices.copy()
    idx = pts[:, 1] < -0.286
    x, y, z = pts[idx].T
    width, depth, offset = CubicSpline(rows[:, 0], rows[:, 1:])(
        np.maximum(y, rows[0, 0])
    ).T
    t = np.arctan2(x / width, (z - offset) / depth)
    desired = np.column_stack((np.sin(t) * width, y, np.cos(t) * depth + offset))
    pts[idx] += (
        ramp((-y - 0.286) / 0.14)[:, None]
        * (desired - pts[idx])
        * ramp((y + 0.927) / 0.041)[:, None]
    )
    mesh.vertices = pts
    color = paint(mesh, weights)
    colors = [color, leg_c]
    meshes = [mesh, legs]
    weights = np.vstack((weights, leg_w))
    for name, obj in toes.items():
        v = obj.vertices.copy()
        v[:, 0] += np.sign(v[:, 0]) * 0.45 * v[:, 2]
        v[:, 2] *= 1.27
        v[:, 1] = np.minimum(v[:, 1], 1.784)
        obj.vertices = v
        meshes.append(obj)
        colors.append(np.tile([0.382, 0.262, 0.131], (len(v), 1)))
        weights = np.vstack(
            (weights, np.tile(np.eye(11)[5 if "L" in name else 10], (len(v), 1)))
        )
    for name, obj in fingers.items():
        obj.merge_vertices()
        obj.fix_normals()
        meshes.append(obj)
        colors.append(np.tile([0.435, 0.318, 0.165], (len(obj.vertices), 1)))
        bone = 2 if "L" in name else 7
        weights = np.vstack(
            (weights, np.tile(np.eye(11)[bone], (len(obj.vertices), 1)))
        )
    for name, obj in face.items():
        obj.merge_vertices(merge_norm=True)
        if name.startswith(("eye", "pupil", "spark")):
            # 眼球沿脸颊弧面向外转，远侧虹膜在斜视角自然变窄。
            sign = 1 if name.endswith("L") else -1
            a = 0.39 * sign
            rotation = np.array(
                [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
            )
            center = np.array([0.174 * sign, -0.71, 0.437])
            points = obj.vertices - center
            if name.startswith(("pupil", "spark")):
                points[:, 0] -= 0.012 * sign
                points[:, 1] -= 0.005
            obj.vertices = points @ rotation.T + center + [sign * 0.003, 0, -0.002]
        x, y, z = obj.vertices.T
        if name.startswith("eye"):
            glow = ramp((y + 0.795) / 0.172)
            shade = ramp((z - 0.434) / 0.052)
            c = (
                np.tile([0.39, 0.596, 0.265], (len(x), 1))
                + glow[:, None] * [0.161, 0.175, 0.083]
                + shade[:, None] * [-0.067, -0.085, 0.031]
            )
        else:
            rgb = (
                [0.019, 0.033, 0.017]
                if name.startswith("pupil")
                else [0.255, 0.098, 0.033]
                if name == "smile"
                else [0.392, 0.48, 0.381]
            )
            c = np.tile(rgb, (len(x), 1))
        colors.append(c)
        meshes.append(obj)
    model = trimesh.util.concatenate(meshes)
    w = np.zeros((len(model.vertices), 11), "f")
    w[:, 0] = 1
    w[: len(weights)] = weights
    p = model.vertices.astype("f")
    f = model.faces.astype("i")
    c = np.uint8(np.clip(np.vstack(colors), 0, 1) * 255)
    np.savez_compressed(dest, p=p, f=f, c=c, w=np.uint8(np.rint(w * 255)))
    print(
        "skin",
        len(mesh.vertices),
        mesh.is_watertight,
        mesh.volume,
        "total",
        len(p),
        len(f),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", default="sculta")
    args = parser.parse_args()
    src = Path("outputs/three/source-sculta.glb")
    src.parent.mkdir(exist_ok=True, parents=True)
    subprocess.run(
        (["node", args.cli] if args.cli.endswith(".mjs") else [args.cli])
        + ["eval", "--scene", "--strict", "-o", str(src), str(ROOT / "naiwa.sculta")],
        check=True,
    )
    generate(src, ROOT / "sculta.npz")
