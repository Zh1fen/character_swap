"""将原版 sam3.pt 的图像和交互式分割权重离线导出为 Sam3TrackerModel。"""

import argparse
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file
from transformers import (
    Sam3ImageProcessor,
    Sam3TrackerConfig,
    Sam3TrackerModel,
    Sam3TrackerProcessor,
)


def tracker_weights(source):
    """跟踪器和检测器共用视觉主干，但使用各自的特征金字塔。"""
    trunk = "detector.backbone.vision_backbone.trunk."
    neck = "detector.backbone.vision_backbone.sam2_convs."
    weights = {}
    layers = ["proj_in", "layers.0", "proj_out"]
    for key, value in source.items():
        if key.startswith(trunk):
            suffix = key[len(trunk) :]
            if suffix.endswith("freqs_cis"):
                continue  # 旋转位置编码由 Transformers 根据配置生成。
            if suffix == "pos_embed":
                suffix = "embeddings.position_embeddings"
                value = value[:, 1:, :]  # 去掉分类标记。
            suffix = suffix.replace(
                "patch_embed.proj.", "embeddings.patch_embeddings.projection."
            )
            suffix = suffix.replace("ln_pre.", "layer_norm.").replace(
                "blocks.", "layers."
            )
            suffix = suffix.replace(".norm", ".layer_norm").replace(
                ".attn.", ".attention."
            )
            name = "vision_encoder.backbone." + suffix.replace(".proj.", ".o_proj.")
            if ".qkv." in name:
                for component, part in zip("qkv", value.chunk(3, dim=0), strict=True):
                    weights[name.replace(".qkv.", f".{component}_proj.")] = part
                continue
        elif key.startswith(neck):
            level, block, param = key[len(neck) :].split(".")
            if level == "3":
                continue  # 掩码解码器只使用 288、144、72 三个尺度。
            layer = {
                "dconv_2x2_0": "scale_layers.0",
                "dconv_2x2_1": "scale_layers.2",
                "dconv_2x2": "scale_layers.0",
                "conv_1x1": "proj1",
                "conv_3x3": "proj2",
            }[block]
            name = f"vision_encoder.neck.fpn_layers.{level}.{layer}.{param}"
        elif key == "tracker.no_mem_embed":
            name = "no_memory_embedding"
        elif key.startswith("tracker.sam_prompt_encoder."):
            suffix = key.removeprefix("tracker.sam_prompt_encoder.")
            if suffix.startswith("point_embeddings."):
                continue
            if suffix == "pe_layer.positional_encoding_gaussian_matrix":
                suffix = "shared_embedding.positional_embedding"
                weights["shared_image_embedding.positional_embedding"] = value.clone()
            if suffix.startswith("mask_downscaling."):
                _, index, param = suffix.split(".")
                layer = {
                    "0": "conv1",
                    "1": "layer_norm1",
                    "3": "conv2",
                    "4": "layer_norm2",
                    "6": "conv3",
                }[index]
                suffix = f"mask_embed.{layer}.{param}"
            name = "prompt_encoder." + suffix
        elif key.startswith("tracker.sam_mask_decoder."):
            name = (
                key.removeprefix("tracker.sam_")
                .replace(".norm", ".layer_norm")
                .replace(".out_proj.", ".o_proj.")
            )
            name = name.replace(".mlp.lin1.", ".mlp.proj_in.").replace(
                ".mlp.lin2.", ".mlp.proj_out."
            )
            if ".output_upscaling." in name:
                _, _, index, param = name.split(".")
                layer = {
                    "0": "upscale_conv1",
                    "1": "upscale_layer_norm",
                    "3": "upscale_conv2",
                }[index]
                name = f"mask_decoder.{layer}.{param}"
            if ".transformer." not in name:
                name = re.sub(
                    r"\.layers\.(\d)\.", lambda m: "." + layers[int(m[1])] + ".", name
                )
        else:
            continue
        weights[name] = value
    weights["prompt_encoder.point_embed.weight"] = torch.cat(
        [
            source[f"tracker.sam_prompt_encoder.point_embeddings.{i}.weight"]
            for i in range(4)
        ]
    )
    return weights


def convert(checkpoint, output):
    if output.exists():
        raise FileExistsError(output)
    data = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    weights = tracker_weights(data.get("model", data))
    config = Sam3TrackerConfig()
    config.vision_config.scale_factors = [4.0, 2.0, 1.0]
    config.architectures = ["Sam3TrackerModel"]
    with torch.device("meta"):
        model = Sam3TrackerModel(config)
    model.load_state_dict(weights, strict=True, assign=True)
    processor = Sam3TrackerProcessor(image_processor=Sam3ImageProcessor())
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        config.save_pretrained(tmp)
        processor.save_pretrained(tmp)
        save_file(
            {k: v.contiguous() for k, v in weights.items()},
            Path(tmp) / "model.safetensors",
            metadata={"format": "pt"},
        )
        Path(tmp).rename(output)
    print(f"已校验并保存 {len(weights)} 个张量至 {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert(args.checkpoint, args.output)
