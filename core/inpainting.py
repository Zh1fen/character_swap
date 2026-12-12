"""用 Big LaMa 填补原人物遮住的背景。"""

from contextlib import nullcontext
from functools import lru_cache
from hashlib import file_digest
from pathlib import Path

import cv2
import numpy as np

from .vision import ROOT

MODEL_REPO = "signature-ai/big-lama"
MODEL_REVISION = "0c69ed801efa8bda408da0a9203da9800d0ea9e7"
# 与 IOPaint 上游发布的 TorchScript 权重逐字节校验。
MODEL_MD5 = "e3aa4aaa15225a33ec84f9f4bc47e500"


def _valid_model(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as weight:
        return file_digest(weight, "md5").hexdigest() == MODEL_MD5


@lru_cache(maxsize=1)
def _load(device: str):
    import torch
    from huggingface_hub import hf_hub_download

    path = ROOT / "models" / "big-lama.pt"
    if not _valid_model(path):
        path = Path(hf_hub_download(MODEL_REPO, "big-lama.pt", revision=MODEL_REVISION))
        if not _valid_model(path):
            raise RuntimeError("下载的 LaMa 权重校验失败。")
    return torch.jit.load(str(path), map_location=device).eval()


def inpaint_background(rgb: np.ndarray, removal: np.ndarray, device: str) -> np.ndarray:
    import torch

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    height, width = rgb.shape[:2]
    scale = min(1.0, (832 if device == "cpu" else 1100) / max(height, width))
    if scale < 1:
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        removal = cv2.resize(removal, size, interpolation=cv2.INTER_NEAREST)
    h, w = rgb.shape[:2]
    pad = (0, (-h) % 8, 0, (-w) % 8)
    rgb = cv2.copyMakeBorder(rgb, *pad, cv2.BORDER_REFLECT_101)
    removal = cv2.copyMakeBorder(removal, *pad, cv2.BORDER_REFLECT_101)
    image = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(device, dtype=torch.float32) / 255
    mask = torch.from_numpy(removal)[None, None].to(device, dtype=torch.float32)
    # CUDA 上跳过 TorchScript 首次图优化，避免短片在第二次补洞时等待数秒。
    execution = torch.jit.optimized_execution(False) if device.startswith("cuda") else nullcontext()
    with torch.inference_mode(), execution:
        output = _load(device)(image, mask)
    result = output[0, :, :h, :w].permute(1, 2, 0).float().cpu().numpy()
    result = np.uint8(np.rint(result.clip(0, 1) * 255))
    if scale < 1:
        result = cv2.resize(result, (width, height), interpolation=cv2.INTER_LINEAR)
    return result
