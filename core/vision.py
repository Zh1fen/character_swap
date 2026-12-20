"""MediaPipe 姿态估计与 SAM 提示分割。"""

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock, local
from time import monotonic
from urllib.request import urlopen

import cv2
import numpy as np
from PIL import Image, ImageOps

from .softbody import Spring

ROOT = Path(__file__).resolve().parents[1]
SAM3_ID = "facebook/sam3"
SAM2_ID = "facebook/sam2.1-hiera-tiny"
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
    estimator: str = "mediapipe"
    back_facing: bool = False
    facing_hint: int | None = None  # 视频朝向，-1 向左，1 向右，0 保留素材原向。
    foot_heading: tuple[float | None, float | None] = (None, None)  # 左右脚的横向投影，按躯干长度归一化

    yaw_radians: float | None = None  # 视频轨迹上的连续朝向，供三维角色使用。

    spring: Spring | None = None

    def midpoint(self, part: str) -> np.ndarray:
        return (self.xy[f"left_{part}"] + self.xy[f"right_{part}"]) / 2

    @property
    def torso(self) -> float:
        return float(np.linalg.norm(self.midpoint("shoulder") - self.midpoint("hip")))

    @property
    def has_legs(self) -> bool:
        return all(f"{side}_{joint}" in self.xy for side in ("left", "right") for joint in ("knee", "ankle"))

    @property
    def inverted(self) -> bool:
        return bool(self.midpoint("shoulder")[1] - self.midpoint("hip")[1] > .58 * self.torso)


def facing_score(pose: Pose) -> float:
    """在躯干坐标系中判断侧向。脸接近正面时才参考双手同向伸出的动作。"""
    shoulder = pose.midpoint("shoulder")
    unit = max(pose.torso, 1.)
    down = (pose.midpoint("hip") - shoulder) / unit
    across = np.array([down[1], -down[0]])

    def offset(name):
        return float(np.dot(pose.xy[name] - shoulder, across) / unit)

    nose = offset("nose")
    score = nose
    if "left_ear" in pose.xy and "right_ear" in pose.xy:
        ears = (offset("left_ear") + offset("right_ear")) * .5
        score = .65 * nose + .85 * (nose - ears)
    if abs(score) < .14 and not pose.back_facing:
        left, right = offset("left_wrist"), offset("right_wrist")
        if left * right > 0:
            reach = np.clip((left + right) * 1.6, -1., 1.)
            score += .13 * reach * (1 - abs(score) / .14)
    return float(score)


def image_array(image: Image.Image, mode: str = "RGB", long_side: int = 1100) -> np.ndarray:
    photo = ImageOps.exif_transpose(image).convert(mode)
    photo.thumbnail((long_side, long_side), Image.Resampling.LANCZOS)
    if min(photo.size) < 40:
        raise ValueError("照片的宽和高至少需要 40 像素。")
    return np.array(photo)


_pose_context = local()
_pose_init = Lock()


def _pose_model():
    # 每个工作线程独享 MediaPipe 实例，首次下载模型和初始化时串行执行。
    if not hasattr(_pose_context, "model"):
        with _pose_init:
            _pose_context.model = _create_pose_model()
    return _pose_context.model


def _create_pose_model():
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
    from huggingface_hub.constants import HF_HUB_OFFLINE

    if os.environ.get("CHARACTER_SWAP_SAM3_PATH"):
        return "sam3"
    cached = try_to_load_from_cache(SAM3_ID, "model.safetensors")
    if isinstance(cached, str):
        return "sam3"
    if HF_HUB_OFFLINE:
        return "sam2"
    token = get_token()
    if token and _authorized_checkpoint(token, int(monotonic() // 45)):
        return "sam3"
    return "sam2"


@lru_cache(maxsize=1)
def _authorized_checkpoint(token, _interval):
    from huggingface_hub import get_hf_file_metadata, hf_hub_url
    from huggingface_hub.errors import HfHubHTTPError

    try:
        get_hf_file_metadata(hf_hub_url(SAM3_ID, "config.json"), token=token, timeout=5)
    except HfHubHTTPError:
        return False
    return True


@lru_cache(maxsize=1)
def _sam(device: str, backend: str):
    import torch
    from huggingface_hub.errors import GatedRepoError
    from transformers import (
        Sam2Model,
        Sam2Processor,
        Sam3TrackerModel,
        Sam3TrackerProcessor,
    )

    if backend == "sam3":
        path = os.environ.get("CHARACTER_SWAP_SAM3_PATH", SAM3_ID)
        processor_class, model_class = Sam3TrackerProcessor, Sam3TrackerModel
    else:
        path = SAM2_ID
        processor_class, model_class = Sam2Processor, Sam2Model
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    try:
        processor = processor_class.from_pretrained(path)
        model = model_class.from_pretrained(path, dtype=dtype, attn_implementation="sdpa")
    except (GatedRepoError, OSError) as error:
        raise RuntimeError(f"分割模型权重加载失败：{path}。请检查模型访问权限及本地缓存。") from error
    return processor, model.to(device).eval()


def segment(rgb: np.ndarray, pose: Pose, visible: np.ndarray, device: str) -> np.ndarray:
    import torch

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    height, width = rgb.shape[:2]
    low = np.maximum(visible.min(axis=0) - pose.torso * 0.36, 0)
    high = np.minimum(visible.max(axis=0) + pose.torso * 0.36, (width - 1, height - 1))
    chest = (pose.midpoint("shoulder") * 0.6 + pose.midpoint("hip") * 0.4).tolist()
    processor, model = _sam(device, segmentation_backend())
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
        if start not in pose.xy or end not in pose.xy:
            continue
        cv2.line(preview, tuple(pose.xy[start].astype(int)), tuple(pose.xy[end].astype(int)),
                 (245, 213, 92), 2, cv2.LINE_AA)
    for side in ("left", "right"):
        for a, b in (("wrist", "palm"), ("palm", "fingertip"), ("heel", "toe")):
            first, second = f"{side}_{a}", f"{side}_{b}"
            if first in pose.xy and second in pose.xy:
                cv2.line(preview, tuple(pose.xy[first].astype(int)), tuple(pose.xy[second].astype(int)),
                         (147, 222, 255), 2, cv2.LINE_AA)
    for name, coordinate in pose.xy.items():
        color, radius = ((255, 142, 177), 5) if name.endswith("_contact") else ((255, 251, 228), 3)
        cv2.circle(preview, tuple(coordinate.astype(int)), radius, color, -1, cv2.LINE_AA)
    return preview
