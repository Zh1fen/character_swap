"""MediaPipe 姿态估计与 SAM 3 提示分割。"""

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from urllib.request import urlopen

import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SAM_ID = "facebook/sam3"
POSE_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/1/pose_landmarker_full.task"
)
JOINTS = {
    "nose": 0,
    "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16,
    "left_hip": 23, "right_hip": 24,
    "left_knee": 25, "right_knee": 26,
    "left_ankle": 27, "right_ankle": 28,
}
EXTREMITIES = {"left_palm": (17, 19), "right_palm": (18, 20),
               "left_heel": (29,), "right_heel": (30,), "left_toe": (31,), "right_toe": (32,)}
SKELETON = (
    ("left_shoulder", "right_shoulder"), ("left_hip", "right_hip"),
    *(
        (f"{side}_{start}", f"{side}_{end}")
        for side in ("left", "right")
        for start, end in (
            ("shoulder", "hip"), ("shoulder", "elbow"), ("elbow", "wrist"),
            ("hip", "knee"), ("knee", "ankle"),
        )
    ),
)


@dataclass(frozen=True)
class Pose:
    xy: dict[str, np.ndarray]
    z: dict[str, float]

    def midpoint(self, part: str) -> np.ndarray:
        return (self.xy[f"left_{part}"] + self.xy[f"right_{part}"]) / 2

    @property
    def torso(self) -> float:
        return float(np.linalg.norm(self.midpoint("shoulder") - self.midpoint("hip")))


def image_array(image: Image.Image, mode: str = "RGB", long_side: int = 1100) -> np.ndarray:
    photo = ImageOps.exif_transpose(image).convert(mode)
    photo.thumbnail((long_side, long_side), Image.Resampling.LANCZOS)
    if min(photo.size) < 40:
        raise ValueError("照片的宽和高至少需要 40 像素。")
    return np.array(photo)


@lru_cache(maxsize=1)
def _pose_model():
    from mediapipe.tasks.python import BaseOptions, vision

    path = ROOT / "models" / "pose_landmarker_full.task"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
            download = Path(temporary.name)
            try:
                with urlopen(POSE_URL, timeout=45) as response:
                    temporary.write(response.read())
                temporary.flush()
                download.replace(path)
            finally:
                download.unlink(missing_ok=True)
    return vision.PoseLandmarker.create_from_options(
        vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(path)), num_poses=1)
    )


def estimate_pose(rgb: np.ndarray) -> tuple[Pose, np.ndarray]:
    import mediapipe as mp

    height, width = rgb.shape[:2]
    result = _pose_model().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not result.pose_landmarks:
        raise ValueError("没找到完整的人体姿态。请换一张单人正面或侧前方的全身图。")
    landmarks = np.array(
        [[joint.x * width, joint.y * height, joint.z, joint.visibility] for joint in result.pose_landmarks[0]],
        dtype=np.float32,
    )
    xy = {name: landmarks[index, :2] for name, index in JOINTS.items()}
    pose = Pose(xy, {name: float(landmarks[index, 2]) for name, index in JOINTS.items()})
    visible = landmarks[:, 3] >= 0.35
    if pose.torso < 12 or np.count_nonzero(visible[list(JOINTS.values())]) < 9:
        raise ValueError("可见关节太少。请使用四肢轮廓较清楚的全身照。")
    for name, indices in EXTREMITIES.items():
        if visible[list(indices)].all():
            xy[name] = landmarks[list(indices), :2].mean(axis=0)
    return pose, landmarks[visible, :2]


def segmentation_backend() -> str:
    from huggingface_hub import get_token, try_to_load_from_cache

    if os.environ.get("CHARACTER_SWAP_SAM3_PATH"):
        return "sam3"
    cached = try_to_load_from_cache(SAM_ID, "model.safetensors")
    token = get_token()
    if isinstance(cached, str) or (token and _authorized_checkpoint(token, int(monotonic() // 45))):
        return "sam3"
    return "maskrcnn"


@lru_cache(maxsize=1)
def _authorized_checkpoint(token, _interval):
    from huggingface_hub import get_hf_file_metadata, hf_hub_url
    from huggingface_hub.errors import HfHubHTTPError

    try:
        get_hf_file_metadata(hf_hub_url(SAM_ID, "config.json"), token=token, timeout=5)
    except HfHubHTTPError:
        return False
    return True


@lru_cache(maxsize=1)
def _sam(device: str):
    import torch
    from huggingface_hub.errors import GatedRepoError
    from transformers import Sam3TrackerModel, Sam3TrackerProcessor

    path = os.environ.get("CHARACTER_SWAP_SAM3_PATH", SAM_ID)
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    try:
        processor = Sam3TrackerProcessor.from_pretrained(path)
        model = Sam3TrackerModel.from_pretrained(path, dtype=dtype, attn_implementation="sdpa")
    except (GatedRepoError, OSError) as error:
        raise RuntimeError("SAM 3 权重加载失败。请确认 Hugging Face 账号已获 facebook/sam3 访问权限，"
                           "或检查服务器上的本地权重路径。") from error
    return processor, model.to(device).eval()


def segment(rgb: np.ndarray, pose: Pose, visible: np.ndarray, device: str) -> np.ndarray:
    import torch

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    height, width = rgb.shape[:2]
    low = np.maximum(visible.min(axis=0) - pose.torso * 0.36, 0)
    high = np.minimum(visible.max(axis=0) + pose.torso * 0.36, (width - 1, height - 1))
    chest = (pose.midpoint("shoulder") * 0.6 + pose.midpoint("hip") * 0.4).tolist()
    if segmentation_backend() != "sam3":
        # 只用于无透明通道的角色素材。全图真人备用路径使用 Mask R-CNN。
        seeds = np.full((height, width), cv2.GC_BGD, np.uint8)
        left, top = low.astype(int)
        right, bottom = high.astype(int)
        seeds[top:bottom + 1, left:right + 1] = cv2.GC_PR_BGD
        for joint in (chest, pose.xy["nose"]):
            cv2.circle(seeds, tuple(np.rint(joint).astype(int)), max(2, round(pose.torso * .06)), cv2.GC_FGD, -1)
        cv2.grabCut(rgb, seeds, None, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK)
        return (seeds == cv2.GC_FGD) | (seeds == cv2.GC_PR_FGD)
    processor, model = _sam(device)
    inputs = processor(
        images=Image.fromarray(rgb), input_boxes=[[[*low.tolist(), *high.tolist()]]],
        input_points=[[[chest, pose.xy["nose"].tolist()]]], input_labels=[[[1, 1]]],
        return_tensors="pt",
    ).to(device)
    inputs["pixel_values"] = inputs["pixel_values"].to(model.dtype)
    with torch.inference_mode():
        result = model(**inputs)
    masks = processor.post_process_masks(result.pred_masks.cpu(), inputs["original_sizes"].cpu())[0][0].numpy()
    predicted_iou = result.iou_scores[0, 0].float().cpu().numpy()
    # 用可见关键点的覆盖情况帮助选择 full-body 候选，避免只选中脸或衣服。
    sampled = np.rint(visible).astype(int)
    x = np.clip(sampled[:, 0], 0, width - 1)
    y = np.clip(sampled[:, 1], 0, height - 1)
    coverage = masks[:, y, x].mean(axis=1)
    mask = masks[int(np.argmax(predicted_iou + 0.35 * coverage))].astype(bool)
    if mask.shape != (height, width) or mask.sum() < 50 or mask.mean() > 0.9:
        raise ValueError("没有得到可用的人物轮廓。请换一张人物与背景更容易区分的照片。")
    return mask


def inspect_pose(rgb: np.ndarray, mask: np.ndarray, pose: Pose | None) -> np.ndarray:
    preview = rgb.copy()
    preview[mask] = np.uint8(preview[mask] * 0.65 + np.array([30, 198, 183]) * 0.35)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(preview, contours, -1, (60, 238, 203), 2)
    if pose is None:
        return preview
    for start, end in SKELETON:
        cv2.line(preview, tuple(pose.xy[start].astype(int)), tuple(pose.xy[end].astype(int)),
                 (245, 213, 92), 2, cv2.LINE_AA)
    for coordinate in pose.xy.values():
        cv2.circle(preview, tuple(coordinate.astype(int)), 3, (255, 251, 228), -1, cv2.LINE_AA)
    return preview
