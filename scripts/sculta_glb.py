"""导出带顶点色与 11 根关节的二进制 glTF，供外部软件继续编辑。"""

import json
import struct
from pathlib import Path

import numpy as np

from core.sculpt import NAMES, REST


def export(source, output):
    with np.load(source) as data:
        p, f, c, w = [data[k] for k in ("p", "f", "c", "w")]
    flip = np.array([1.0, -1.0, 1.0])
    p = p * flip
    f = f[:, ::-1]
    a, b, d = p[f].transpose(1, 0, 2)
    normal = np.cross(b - a, d - a)
    normals = np.column_stack(
        [np.bincount(f.ravel(), np.repeat(k, 3), minlength=len(p)) for k in normal.T]
    )
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    ids = np.argsort(-w.astype(int), axis=1)[:, :4]
    weights = np.take_along_axis(w, ids, axis=1).astype("f")
    weights /= weights.sum(axis=1, keepdims=True)
    joints = REST[:, 0] * flip
    parents = [-1, 0, 1, 0, 3, 4, 0, 6, 0, 8, 9]
    nodes = [{"name": "Naiwa Sculta", "mesh": 0, "skin": 0}]
    inverse = np.tile(np.eye(4), (len(joints), 1, 1))
    for i, (name, pt, parent) in enumerate(zip(NAMES, joints, parents, strict=True)):
        node = {
            "name": name,
            "translation": (pt - joints[parent] if parent >= 0 else pt).tolist(),
        }
        nodes.append(node)
        if parent >= 0:
            nodes[parent + 1].setdefault("children", []).append(i + 1)
        inverse[i, 3, :3] = -pt
    views = []
    accessors = []
    blob = bytearray()

    def add(array, kind, fmt="f", extent=False):
        raw = np.asarray(array, dtype=fmt).tobytes()
        index = len(views)
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(raw)})
        blob.extend(raw)
        blob.extend(bytes(-len(blob) % 4))
        acc = {
            "bufferView": index,
            "count": len(array),
            "componentType": {"f": 5126, "B": 5121, "I": 5125}[fmt],
            "type": kind,
        }
        if extent:
            acc.update(min=array.min(0).tolist(), max=array.max(0).tolist())
        accessors.append(acc)
        return index

    attributes = {
        "POSITION": add(p.astype("f"), "VEC3", extent=True),
        "NORMAL": add(normals, "VEC3"),
        "COLOR_0": add((c / 255.0) ** 2.2, "VEC3"),
        "JOINTS_0": add(ids, "VEC4", "B"),
        "WEIGHTS_0": add(weights, "VEC4"),
    }
    primitive = {
        "attributes": attributes,
        "indices": add(f.ravel(), "SCALAR", "I"),
        "material": 0,
    }
    skin = {
        "inverseBindMatrices": add(inverse, "MAT4"),
        "joints": list(range(1, len(nodes))),
        "skeleton": 1,
    }
    doc = {
        "asset": {"version": "2.0", "generator": "Sculta-Pipe + Naiwa"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": nodes,
        "materials": [
            {"pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": 0.78}}
        ],
        "meshes": [{"primitives": [primitive]}],
        "skins": [skin],
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": views,
        "accessors": accessors,
    }
    meta = json.dumps(doc, separators=(",", ":")).encode()
    meta += b" " * (-len(meta) % 4)
    with Path(output).open("wb") as fp:
        fp.write(
            struct.pack(
                "<4sIII4s", b"glTF", 2, len(meta) + len(blob) + 28, len(meta), b"JSON"
            )
        )
        fp.write(meta)
        fp.write(struct.pack("<I4s", len(blob), b"BIN\0"))
        fp.write(blob)


if __name__ == "__main__":
    root = Path("assets/naiwa3d")
    export(root / "sculta.npz", root / "Naiwa-Sculta.glb")
