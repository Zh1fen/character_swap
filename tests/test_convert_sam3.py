from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import torch

from scripts.convert_sam3 import convert, tracker_weights


class Sam3ConversionTests(TestCase):
    def test_tracker_branch_and_embedding_order(self):
        backbone = "detector.backbone.vision_backbone."
        source = {
            f"tracker.sam_prompt_encoder.point_embeddings.{i}.weight": torch.tensor(
                [[i]]
            )
            for i in reversed(range(4))
        }
        source.update(
            {
                backbone + "trunk.pos_embed": torch.arange(3).view(1, 3, 1),
                backbone + "trunk.blocks.0.attn.qkv.bias": torch.arange(6),
                backbone + "convs.0.conv_1x1.bias": torch.tensor([42]),
                backbone + "sam2_convs.0.conv_1x1.bias": torch.tensor([7]),
                "tracker.sam_mask_decoder.iou_prediction_head.layers.2.bias": torch.tensor(
                    [8]
                ),
            }
        )
        weights = tracker_weights(source)
        self.assertEqual(
            weights["prompt_encoder.point_embed.weight"].flatten().tolist(),
            [0, 1, 2, 3],
        )
        self.assertEqual(
            weights["vision_encoder.neck.fpn_layers.0.proj1.bias"].item(), 7
        )
        self.assertEqual(
            weights["mask_decoder.iou_prediction_head.proj_out.bias"].item(), 8
        )
        position = weights["vision_encoder.backbone.embeddings.position_embeddings"]
        self.assertEqual(position.flatten().tolist(), [1, 2])
        for i, key in enumerate("qkv"):
            bias = weights[
                f"vision_encoder.backbone.layers.0.attention.{key}_proj.bias"
            ]
            self.assertEqual(bias.tolist(), [2 * i, 2 * i + 1])

    def test_does_not_overwrite_existing_directory(self):
        with TemporaryDirectory() as folder, self.assertRaises(FileExistsError):
            convert(Path("missing.pt"), Path(folder))
