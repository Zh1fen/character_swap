"""在照片中检测、分割并估计每个人的姿态。"""

from dataclasses import dataclass, replace
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

from .vision import Pose, _sam, estimate_pose, inspect_pose, segment


@dataclass(frozen=True)
class Person:
    box: tuple[int, int, int, int]
    mask: np.ndarray
    pose: Pose | None

    @property
    def ground(self) -> int:
        return self.box[3]


@lru_cache(maxsize=1)
def _detector(device: str):
    from torchvision.models.detection import (
        FasterRCNN_MobileNet_V3_Large_FPN_Weights,
        fasterrcnn_mobilenet_v3_large_fpn,
    )

    weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
    model = fasterrcnn_mobilenet_v3_large_fpn(weights=weights, box_score_thresh=.38).to(device).eval()
    return weights.transforms(), model, weights.meta["categories"].index("person")


def _boxes(rgb: np.ndarray, device: str) -> list[tuple[int, int, int, int]]:
    import torch

    transform, model, label = _detector(device)
    with torch.inference_mode():
        prediction = model([transform(Image.fromarray(rgb)).to(device)])[0]
    rects = prediction["boxes"][prediction["labels"] == label].cpu().numpy()
    height, width = rgb.shape[:2]
    boxes = []
    for x0, y0, x1, y1 in rects:
        left, top = max(0, int(x0)), max(0, int(y0))
        right, bottom = min(width, int(np.ceil(x1))), min(height, int(np.ceil(y1)))
        if right - left >= 9 and bottom - top >= 13:
            boxes.append((left, top, right, bottom))
    return boxes


def _mask_prompts(rgb, boxes, device):
    import torch

    image = Image.fromarray(rgb)
    processor, model = _sam(device)
    image_embeddings = None
    for start in range(0, len(boxes), 8):
        batch = boxes[start:start + 8]
        inputs = processor(
            images=image, input_boxes=[[list(box) for box in batch]], return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            pixels = inputs.pop("pixel_values")
            if image_embeddings is None:
                image_embeddings = model.get_image_embeddings(pixels)
            result = model(**inputs, image_embeddings=image_embeddings, multimask_output=False)
        masks = processor.post_process_masks(result.pred_masks.cpu(), inputs["original_sizes"].cpu())[0]
        yield from masks[:, 0].numpy().astype(bool)


def _pad_box(box, shape, factor):
    left, top, right, bottom = box
    dy = max(2, round((bottom - top) * factor))
    dx = max(2, round((right - left) * factor))
    return (max(0, left - dx), max(0, top - dy), min(shape[1], right + dx), min(shape[0], bottom + dy))


def _local_pose(rgb: np.ndarray, mask: np.ndarray, box: tuple[int, int, int, int]) -> Pose | None:
    left, top, right, bottom = _pad_box(box, mask.shape, .12)
    cutout = rgb[top:bottom, left:right].copy()
    local_mask = mask[top:bottom, left:right]
    cutout[~cv2.dilate(local_mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)] = 127
    scale = max(1.0, 224 / max(cutout.shape[:2]))
    if scale > 1:
        cutout = cv2.resize(cutout, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    try:
        pose, _ = estimate_pose(cutout)
    except ValueError:
        return None
    xy = {name: pos / scale + (left, top) for name, pos in pose.xy.items()}
    if min(np.linalg.norm(xy["left_ankle"] - xy["left_hip"]),
           np.linalg.norm(xy["right_ankle"] - xy["right_hip"])) < 5:
        return None
    # 关键脚部位置应在检测框附近，避免把被遮住的腿想象到远处。
    for name in ("left_ankle", "right_ankle"):
        x, y = xy[name]
        if not (left - 3 <= x <= right + 3 and top - 3 <= y <= bottom + 3):
            return None
    return Pose(xy, pose.z)


def find_people(rgb: np.ndarray, device: str) -> tuple[tuple[Person, ...], int]:
    import torch

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    boxes = _boxes(rgb, device)
    if len(boxes) <= 1:
        # 复用单人路径的关节提示，在清晰的单人照片上保留已有分割效果。
        try:
            pose, visible = estimate_pose(rgb)
            mask = segment(rgb, pose, visible, device)
        except ValueError:
            pass
        else:
            x, y, width, height = cv2.boundingRect(mask.astype(np.uint8))
            return (Person((x, y, x + width, y + height), mask, pose),), 1
    if not boxes:
        raise ValueError("没有找到可替换的人物。")

    people = []
    for box, mask in zip(boxes, _mask_prompts(rgb, boxes, device), strict=True):
        left, top, right, bottom = _pad_box(box, mask.shape, .08)
        scoped = np.zeros(mask.shape, dtype=bool)
        scoped[top:bottom, left:right] = mask[top:bottom, left:right]
        area = int(scoped.sum())
        if area < max(12, (right - left) * (bottom - top) * .05):
            continue
        for index, person in enumerate(people):
            overlap = np.count_nonzero(scoped & person.mask)
            # 检测器有时会同时框住整个人和腿部，两块掩码绝大部分重叠时合并。
            if overlap > .84 * min(area, np.count_nonzero(person.mask)):
                people[index] = replace(person, mask=person.mask | scoped)
                break
        else:
            people.append(Person(box, scoped, _local_pose(rgb, scoped, box)))
    if not people:
        raise ValueError("检测到人物，但没有得到可用的分割轮廓。")
    return tuple(sorted(people, key=lambda person: person.ground)), len(boxes)


def inspect_people(rgb: np.ndarray, people: tuple[Person, ...]) -> np.ndarray:
    if len(people) == 1:
        person = people[0]
        return inspect_pose(rgb, person.mask, person.pose)
    preview = rgb
    for index, person in enumerate(people, start=1):
        preview = inspect_pose(preview, person.mask, person.pose)
        x, y, _, _ = person.box
        position = (x + 2, max(17, y + 15))
        cv2.putText(preview, str(index), position, cv2.FONT_HERSHEY_SIMPLEX, .55, (38, 46, 42), 4, cv2.LINE_AA)
        cv2.putText(preview, str(index), position, cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 247, 185), 1, cv2.LINE_AA)
    return preview
