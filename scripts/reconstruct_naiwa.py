"""在独立的 TripoSR 环境运行。需把上游 tsr 加入 PYTHONPATH。"""

import argparse
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image
from tsr.system import TSR
from tsr.utils import resize_foreground


def rename(key):
    """兼容 Transformers 5 中 ViT 的新参数名。"""
    if key.startswith("image_tokenizer.model.encoder.layer."):
        for a, b in [
            ("encoder.layer.", "layers."),
            ("attention.attention.query", "attention.q_proj"),
            ("attention.attention.key", "attention.k_proj"),
            ("attention.attention.value", "attention.v_proj"),
            ("attention.output.dense", "attention.o_proj"),
            ("intermediate.dense", "mlp.fc1"),
            ("output.dense", "mlp.fc2"),
        ]:
            key = key.replace(a, b)
    return key


@torch.inference_mode()
def reconstruct(weights, source, output):
    cfg = OmegaConf.load(weights / "config.yaml")
    OmegaConf.resolve(cfg)
    model = TSR(cfg).eval()
    state = torch.load(weights / "model.ckpt", weights_only=True, map_location="cpu")
    if hasattr(model.image_tokenizer.model, "layers"):
        state = {rename(k): v for k, v in state.items()}
    model.load_state_dict(state)
    model.renderer.set_chunk_size(65536)
    rgba = np.array(resize_foreground(Image.open(source).convert("RGBA"), 0.85)) / 255.0
    im = Image.fromarray(
        np.uint8(255 * (rgba[:, :, :3] * rgba[:, :, 3:] + 0.5 * (1 - rgba[:, :, 3:])))
    )
    code = model([im], device="cpu")
    mesh = model.extract_mesh(code, True, resolution=192)[0]
    points = mesh.vertices[:, [1, 2, 0]].copy()
    points = (
        (points - points.min(0) - np.ptp(points, axis=0) * [0.5, 0, 0.5])
        * 2.704
        / np.ptp(points[:, 1])
    )
    points[:, 1] -= 1.784
    mesh.vertices = points
    if mesh.volume < 0:
        mesh.invert()
    mesh.visual.vertex_colors = np.uint8(
        (mesh.visual.vertex_colors[:, :3] / 255.0) ** 2.2 * 255
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    mesh.export(str(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--source", type=Path, default=Path("roles/dot-naiwa-0204.png"))
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/three/Naiwa-Tripo.glb")
    )
    args = parser.parse_args()
    torch.set_num_threads(8)
    reconstruct(args.weights, args.source, args.output)
