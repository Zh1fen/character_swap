"""Blender 4.3 离线制作奶娃。使用项目的参数网格作为雕刻底模。"""

from itertools import pairwise
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from scipy.spatial import cKDTree

from core import naiwa3d as rig

D = Path("outputs/three")
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.threads_mode = "FIXED"
scene.render.threads = 8
scene.render.engine = "CYCLES"
scene.cycles.samples = 10
scene.cycles.max_bounces = 3
scene.cycles.use_denoising = True
scene.render.resolution_x = scene.render.resolution_y = 640
scene.render.resolution_percentage = 100
scene.world = bpy.data.worlds.new("Studio")
scene.world.use_nodes = True
scene.world.node_tree.nodes["Background"].inputs[0].default_value = (0.68, 0.75, 0.9, 1)
scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.48
scene.view_settings.view_transform = "Khronos PBR Neutral"
scene.view_settings.exposure = -0.58


def world(p):
    return p[:, [0, 2, 1]] * np.array([1, -1, -1])


def obj(name, p, f):
    m = bpy.data.meshes.new(name)
    m.from_pydata(world(p).tolist(), [], f[:, ::-1].tolist())
    m.update()
    o = bpy.data.objects.new(name, m)
    scene.collection.objects.link(o)
    bpy.context.view_layer.objects.active = o
    o.select_set(True)
    return o


def smoothstep(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def material(name, col=None, fuzz=False):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    graph = mat.node_tree
    bs = graph.nodes.get("Principled BSDF")
    bs.inputs["Roughness"].default_value = 0.69 if fuzz else 0.29
    if col is None:
        a = graph.nodes.new("ShaderNodeVertexColor")
        a.layer_name = "Pigment"
        a.location = (-360, 250)
        graph.links.new(a.outputs["Color"], bs.inputs["Base Color"])
    else:
        bs.inputs["Base Color"].default_value = (*col, 1)
    if fuzz:
        bs.inputs["Sheen Weight"].default_value = 0.16
        bs.inputs["Subsurface Weight"].default_value = 0.045
        bs.inputs["Subsurface Scale"].default_value = 0.018
        noise = graph.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 350
        noise.inputs["Detail"].default_value = 2
        noise.location = (-590, -90)
        bump = graph.nodes.new("ShaderNodeBump")
        bump.location = (-290, -60)
        bump.inputs["Strength"].default_value = 0.23
        bump.inputs["Distance"].default_value = 0.006
        graph.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        graph.links.new(bump.outputs["Normal"], bs.inputs["Normal"])
    return mat


def coords(m):
    a = np.empty(len(m.vertices) * 3, "f")
    m.vertices.foreach_get("co", a)
    return world(a.reshape(-1, 3))


def apply(o, kind, **kwargs):
    mod = o.modifiers.new(kind, kind)
    for k, v in kwargs.items():
        setattr(mod, k, v)
    bpy.ops.object.modifier_apply(modifier=mod.name)


def pigment(o, c):
    att = o.data.color_attributes.new("Pigment", "FLOAT_COLOR", "POINT")
    att.data.foreach_set(
        "color", np.column_stack((c**2.2, np.ones(len(c)))).astype("f").ravel()
    )
    o.data.materials.append(material(o.name, None, True))


def sculpt():
    # 用每个连通部件的环封口，体素重建消除肩髋处的交叠表面。
    v, f, _, _ = rig.model()
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    graph = coo_matrix(
        (np.ones(len(f) * 2), (f[:, [0, 1]].ravel(), f[:, [1, 2]].ravel())),
        shape=(len(v), len(v)),
    )
    count, labels = connected_components(graph, directed=False)
    assert count == 30
    triangles = []
    for i in [0, *range(8, 30)]:
        ix = np.flatnonzero(labels == i)
        cols = 144 if i == 0 else (32 if len(ix) in (928, 416, 800) else 28)
        triangles.append(f[labels[f[:, 0]] == i])
        for loop in (ix[:cols][::-1], ix[-cols:]):
            triangles.append(np.array([[loop[0], a, b] for a, b in pairwise(loop[1:])]))
    for index in (9, 10, 11, 12, 20, 21, 22, 23):
        ids = np.flatnonzero(labels == index)
        sign = 1 if index < 19 else -1
        v[ids, :3] += (index - (10.5 if sign > 0 else 21.5)) * np.array(
            [0.012, -0.01 * sign, 0]
        )
    skin = obj("Naiwa • sculpt", v[:, :3], np.vstack(triangles))
    m = skin.data
    m.remesh_voxel_size = 0.010
    m.use_remesh_fix_poles = True
    bpy.ops.object.voxel_remesh()
    apply(skin, "SMOOTH", factor=0.67, iterations=6)
    shoulder = skin.vertex_groups.new(name="Shoulder smoothing")
    xyz = coords(skin.data)
    shoulder.add(
        np.flatnonzero(
            (np.abs(xyz[:, 0]) > 0.28) & (np.abs(xyz[:, 1]) < 0.29)
        ).tolist(),
        1.0,
        "REPLACE",
    )
    apply(skin, "SMOOTH", factor=0.83, iterations=26, vertex_group=shoulder.name)
    skin.vertex_groups.remove(skin.vertex_groups["Shoulder smoothing"])
    m = skin.data
    p = coords(m)
    x, y, z = p.T
    # 眼窝凹陷、圆润眼睑、颊肉、嘴角与下唇。
    face = smoothstep((z - 0.09) / 0.14)
    r = np.hypot((abs(x) - 0.171) / 0.091, (y + 0.698) / 0.093)
    z += face * (
        0.020 * np.exp(-(((r - 0.95) / 0.32) ** 2)) - 0.021 * np.exp(-r * r * 1.8)
    )
    z += (
        face
        * 0.024
        * np.exp(-(((abs(x) - 0.182) / 0.112) ** 2) - ((y + 0.562) / 0.11) ** 2)
    )
    lip = y + 0.542 + 1.08 * x * x
    z += (
        face
        * np.exp(-((x / 0.122) ** 6))
        * (
            0.009 * np.exp(-(((lip - 0.021) / 0.021) ** 2))
            - 0.015 * np.exp(-((lip / 0.012) ** 2))
        )
    )
    # 脚底落在同一平面。
    y[:] = np.minimum(y, 1.784)
    m.vertices.foreach_set("co", world(p).astype("f").ravel())
    m.update()
    nearest = cKDTree(v[:, :3]).query(p, k=1)[1]
    regions = labels[nearest]
    is_limb = regions >= 8
    belly = 1 - (x / 0.638) ** 2 - ((y - 0.419) / 0.47) ** 2
    bib = smoothstep(0.5 + belly * 13) * smoothstep((z - 0.24) / 0.18) * (~is_limb)
    c = np.tile([1.0, 0.802, 0.245], (len(p), 1))
    c -= np.clip(y[:, None] + 0.17, 0, 1) * [0.018, 0.106, 0.054]
    c += np.exp(-(((y + 0.72) / 0.27) ** 2))[:, None] * [0, 0.045, 0.033]
    c -= (
        face[:, None]
        * np.exp(-(((abs(x) - 0.193) / 0.099) ** 2) - ((y + 0.54) / 0.087) ** 2)[
            :, None
        ]
        * [0, 0.10, 0.033]
    )
    c = c * (1 - bib[:, None]) + bib[:, None] * [1.0, 0.891, 0.696]

    hands = (
        smoothstep(
            ((abs(x) - 0.967) * 0.54 + (y - 0.508) * 0.68 + (z - 0.453) * 0.48 + 0.096)
            / 0.128
        )
        * (abs(x) > 0.78)
        * (y < 0.91)
    )
    dark = np.maximum(hands, smoothstep((y - 1.56) / 0.118))
    c = c * (1 - dark[:, None]) + dark[:, None] * [0.427, 0.313, 0.168]
    pigment(skin, c)
    bpy.ops.object.shade_smooth()
    skin.select_set(False)
    print("skin", len(p), flush=True)
    # 眼球、瞳孔与唇线独立，避免重网格化吞掉细节。
    for i in range(1, 8):
        ix = np.flatnonzero(labels == i)
        points = v[ix, :3].copy()
        if i == 7:
            points[:, 2] += 0.004
        else:
            points[:, 2] += 0.0005
        eye = obj(
            ["Iris", "Pupil", "Catchlight"][(i - 1) % 3] if i < 7 else "Smile",
            points,
            f[labels[f[:, 0]] == i] - ix[0],
        )
        color = (
            [[0.105, 0.305, 0.031], [0.002, 0.005, 0.002], [1.0, 1.0, 0.95]][
                (i - 1) % 3
            ]
            if i < 7
            else [0.087, 0.019, 0.004]
        )
        eye.data.materials.append(material(eye.name, color))
        bpy.ops.object.shade_smooth()
        eye.select_set(False)
    w = skin_weights(m, p, regions)
    bind(skin, w)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.export_scene.gltf(
        filepath=str((D / "Naiwa-Sculpt.glb").resolve()),
        export_format="GLB",
        use_selection=True,
        export_animations=False,
        export_yup=True,
    )
    bpy.ops.object.select_all(action="DESELECT")
    m.calc_loop_triangles()
    triangles = np.empty(len(m.loop_triangles) * 3, "i")
    m.loop_triangles.foreach_get("vertices", triangles)
    np.savez_compressed(
        D / "skin.npz",
        p=p.astype("f"),
        f=triangles.reshape(-1, 3)[:, ::-1],
        c=np.uint8(c * 255),
        w=np.uint8(np.rint(w * 255)),
    )
    fur(skin)
    return skin


def skin_weights(m, p, regions):
    """按原始部件分区播种权重，再沿重建表面的边扩散，避免腋下粘连。"""
    from scipy.sparse import coo_matrix

    from core.sculpt import REST

    weights = np.zeros((len(p), len(REST)), np.float32)
    weights[:, 0] = 1
    for start, j in ((8, 1), (19, 6)):
        for part, bone in ((start, j), (start + 6, j + 2)):
            ids = np.flatnonzero(regions == part)
            a, b = REST[bone]
            t = (p[ids] - a) @ (b - a) / np.sum((b - a) ** 2)
            follow = smoothstep((t - 0.68) / 0.62)
            weights[ids, 0] = 0
            weights[ids, bone] = 1 - follow
            weights[ids, bone + 1] = follow
        for lo, hi, bone in (
            (start + 1, start + 6, j + 1),
            (start + 7, start + 11, j + 4),
        ):
            pick = (regions >= lo) & (regions < hi)
            weights[pick, 0] = 0
            weights[pick, bone] = 1
    ed = np.empty(len(m.edges) * 2, "i")
    m.edges.foreach_get("vertices", ed)
    a, b = ed.reshape(-1, 2).T
    mat = coo_matrix((np.ones(len(a), "f"), (a, b)), shape=(len(p), len(p))).tocsr()
    mat = mat + mat.T
    div = np.maximum(np.asarray(mat.sum(1)), 1)
    for _ in range(38):
        weights = 0.22 * weights + 0.78 * (mat @ weights) / div
    weights[weights < 0.004] = 0
    return weights / np.maximum(weights.sum(1, keepdims=True), 1e-6)


def bind(skin, weights):
    from core.sculpt import NAMES, REST

    bpy.ops.object.select_all(action="DESELECT")
    arm = bpy.data.armatures.new("Naiwa")
    skeleton = bpy.data.objects.new("Naiwa Rig", arm)
    scene.collection.objects.link(skeleton)
    skeleton.select_set(True)
    bpy.context.view_layer.objects.active = skeleton
    bpy.ops.object.mode_set(mode="EDIT")
    bones = []
    for i, (name, line) in enumerate(zip(NAMES, REST, strict=True)):
        bone = arm.edit_bones.new(name)
        bone.head, bone.tail = world(line)
        if i:
            bone.parent = bones[[0, 0, 1, 0, 3, 4, 0, 6, 0, 8, 9][i]]
        bones.append(bone)
    bpy.ops.object.mode_set(mode="OBJECT")
    for ob in list(scene.objects):
        if ob.type != "MESH":
            continue
        for i, name in enumerate(NAMES):
            group = ob.vertex_groups.new(name=name)
            if ob == skin:
                values = np.rint(weights[:, i] * 255).astype(int)
                for k in np.unique(values):
                    if k:
                        group.add(
                            np.flatnonzero(values == k).tolist(),
                            float(k) / 255,
                            "REPLACE",
                        )
            elif not i:
                group.add(list(range(len(ob.data.vertices))), 1.0, "REPLACE")
        ob.parent = skeleton
        ob.modifiers.new("Skin", "ARMATURE").object = skeleton
    skeleton.select_set(False)


def fur(skin):
    # 短绒随骨架变形，毛长约为身高的千分之四。
    bpy.context.view_layer.objects.active = skin
    skin.select_set(True)
    bpy.ops.object.particle_system_add()
    h = skin.particle_systems[-1].settings
    skin.data.materials.append(material("Golden down", (0.94, 0.56, 0.102), True))
    group = skin.vertex_groups.new(name="Fleece")
    p = coords(skin.data)
    x, y, z = p.T
    ids = np.flatnonzero(
        (y < 1.55)
        & (abs(x) < 0.93)
        & ~((y < -0.48) & (z > 0.18))
        & ~((abs(x) < 0.65) & (z > 0.39) & (y > -0.06) & (y < 0.9))
    )
    group.add(ids.tolist(), 1.0, "REPLACE")
    skin.particle_systems[-1].vertex_group_density = "Fleece"
    h.type = "HAIR"
    h.material = 2
    h.count = 48000
    h.hair_length = 0.009
    h.hair_step = 2
    h.child_type = "INTERPOLATED"
    h.rendered_child_count = 6
    h.child_percent = 1
    h.roughness_1 = 0.002
    h.roughness_2 = 0.002
    h.length_random = 0.48
    h.root_radius = 0.74
    h.tip_radius = 0.06
    h.radius_scale = 0.00048
    h.use_modifier_stack = True
    skin.select_set(False)


def studio():
    bpy.ops.mesh.primitive_plane_add(size=200, location=(0, 0, -1.785))
    floor = bpy.context.object
    floor.name = "Cyclorama"
    floor.data.materials.append(material("Porcelain", [0.64, 0.739, 0.83]))
    porcelain = floor.data.materials[0].node_tree.nodes["Principled BSDF"]
    porcelain.inputs["Emission Color"].default_value = (0.59, 0.71, 0.88, 1)
    porcelain.inputs["Emission Strength"].default_value = 0.73
    for pos, energy, size, color in [
        ((-3, -4, 4.4), 410, 4, (1, 0.94, 0.82)),
        ((3, -3, 1), 115, 3, (0.83, 0.92, 1)),
        ((1.5, 2.4, 3.2), 480, 2.4, (1, 0.93, 0.77)),
    ]:
        bpy.ops.object.light_add(type="AREA", location=pos)
        l = bpy.context.object
        l.rotation_euler = (
            (Vector((0, 0, -0.3)) - l.location).to_track_quat("-Z", "Y").to_euler()
        )
        l.data.energy = energy
        l.data.size = size
        l.data.color = color
    bpy.ops.object.camera_add()
    cam = bpy.context.object
    scene.camera = cam
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = 3.26
    return cam


def view(cam, a, name):
    cam.location = (-6 * np.sin(a), -6 * np.cos(a), 0.18)
    cam.rotation_euler = (
        (Vector((0, 0, -0.42)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    )
    scene.render.filepath = str((D / name).resolve())
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    D.mkdir(exist_ok=True, parents=True)
    skin = sculpt()
    cam = studio()
    view(cam, 0.52, "sculpt.png")
    bpy.ops.wm.save_as_mainfile(
        filepath=str((D / "Naiwa.blend").resolve()), compress=True
    )
