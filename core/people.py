"""在照片中检测、分割并估计每个人的姿态。"""

import logging
from dataclasses import dataclass, replace
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

from .vision import (
    JOINTS,
    Pose,
    _sam,
    estimate_pose,
    inspect_pose,
    segmentation_backend,
)
from .wholebody import observations

LOG = logging.getLogger(__name__)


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
            area = (right - left) * (bottom - top)
            # 高置信度的大框完全包含的小框通常是同一人的局部。
            if any(
                l <= left and t <= top and r >= right and b >= bottom
                and area < (r - l) * (b - t) * .55
                for l, t, r, b in boxes
            ):
                continue
            boxes.append((left, top, right, bottom))
    return boxes


def _mask_prompts(rgb, boxes, device, backend):
    import torch

    image = Image.fromarray(rgb)
    processor, model = _sam(device, backend)
    image_embeddings = None
    for start in range(0, len(boxes), 8):
        batch = boxes[start:start + 8]
        inputs = processor(
            images=image, input_boxes=[[list(box) for box in batch]], return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            pixels = inputs.pop("pixel_values")
            if image_embeddings is None:
                image_embeddings = model.get_image_embeddings(pixels.to(model.dtype))
            result = model(**inputs, image_embeddings=image_embeddings, multimask_output=False)
        masks = processor.post_process_masks(result.pred_masks.cpu(), inputs["original_sizes"].cpu())[0]
        yield from masks[:, 0].numpy().astype(bool)


def _pad_box(box, shape, factor):
    left, top, right, bottom = box
    dy = max(2, round((bottom - top) * factor))
    dx = max(2, round((right - left) * factor))
    return (max(0, left - dx), max(0, top - dy), min(shape[1], right + dx), min(shape[0], bottom + dy))


def _mediapipe_pose(rgb, mask, box):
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


def _source_side(name):
    side, _, landmark = name.partition("_")
    if side not in ("left", "right"):
        return name
    return f"{'right' if side == 'left' else 'left'}_{landmark}"


def _merge_pose(primary, reference):
    """优先采用属于当前人物的 RTMW 点，用 MediaPipe 补漏点和相对深度。"""
    if not primary:
        return reference
    anchors = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
    if len(set(anchors) & primary.keys()) < 3:
        return reference
    use_opposite = False
    if reference is not None:
        common = [name for name in anchors if name in primary]
        direct = sum(np.linalg.norm(primary[name] - reference.xy[name]) for name in common)
        swapped = sum(np.linalg.norm(primary[name] - reference.xy[_source_side(name)]) for name in common)
        use_opposite = swapped + reference.torso * .20 < direct
        if min(direct, swapped) / len(common) > .40 * reference.torso:
            return reference
    depth = {}
    points = {}
    if reference is not None:
        points = {_source_side(name) if use_opposite else name: value for name, value in reference.xy.items()}
        depth = {_source_side(name) if use_opposite else name: value for name, value in reference.z.items()}
    points.update(primary)
    if not set(JOINTS) <= points.keys():
        return reference
    pose = Pose(points, {name: depth.get(name, 0.) for name in JOINTS}, "rtmw-l")
    if pose.torso < 8:
        return reference
    down = (pose.midpoint("hip") - pose.midpoint("shoulder")) / pose.torso
    across = np.array([down[1], -down[0]])
    shoulder = np.dot(points["left_shoulder"] - points["right_shoulder"], across)
    hip = np.dot(points["left_hip"] - points["right_hip"], across)
    # 背向镜头时，解剖学左肩投影到画面左侧。侧身时左右点靠近，保留原素材角度。
    rear = shoulder < -.23 * pose.torso and hip < -.10 * pose.torso
    return replace(pose, back_facing=bool(rear))


def _local_pose(rgb: np.ndarray, mask: np.ndarray, box: tuple[int, int, int, int]) -> Pose | None:
    reference = _mediapipe_pose(rgb, mask, box)
    try:
        points = observations(rgb, box, mask)
    except (OSError, ImportError) as error:
        LOG.warning("RTMW-L 暂不可用，使用 MediaPipe。%s", error)
        return reference
    return _merge_pose(points, reference)


def _foot_contacts(pose, mask):
    if pose is None:
        return None
    points = dict(pose.xy)
    height, width = mask.shape
    for side, other in (("left", "right"), ("right", "left")):
        ankle = points[f"{side}_ankle"]
        knee = points[f"{side}_knee"]
        if (points[f"{other}_ankle"][1] - ankle[1] > pose.torso * .36
                and ankle[1] - knee[1] < pose.torso * .32):
            continue  # 屈膝抬起的脚不吸附到地面。
        heel, toe = points.get(f"{side}_heel"), points.get(f"{side}_toe")
        if heel is None or toe is None or np.linalg.norm(toe - ankle) > .50 * pose.torso:
            continue
        center = (heel + toe) / 2
        radius = max(3, round(pose.torso * .12))
        x, y = np.rint(center).astype(int)
        x0, x1 = max(0, x - radius), min(width, x + radius + 1)
        y0, y1 = max(0, y - radius), min(height, y + radius + 1)
        yy, xx = np.nonzero(mask[y0:y1, x0:x1])
        ground = max(toe[1], heel[1])
        if len(yy) >= 5:
            sole_y = float(np.percentile(yy + y0, 93))
            if abs(sole_y - ground) <= .11 * pose.torso:
                ground = sole_y
                sole = abs(yy + y0 - sole_y) <= 3
                if sole.any():
                    center[0] = np.median(xx[sole] + x0)
        points[f"{side}_contact"] = np.array([center[0], ground])
    return replace(pose, xy=points)


def _cover_extremities(mask, pose):
    """小范围补上分割边界漏掉的指尖和脚尖，避免替换后留下旧像素。"""
    if pose is None:
        return mask
    height, width = mask.shape
    extension = mask.astype(np.uint8)
    distance = cv2.distanceTransform(1 - extension, cv2.DIST_L2, 3)
    for side in ("left", "right"):
        for end, anchor in (("palm", "wrist"), ("toe", "ankle")):
            name = f"{side}_{end}"
            if name not in pose.xy:
                continue
            x, y = np.rint(pose.xy[name]).astype(int)
            reach = max(3, round(pose.torso * (.10 if end == "toe" else .055)))
            if 0 <= x < width and 0 <= y < height and distance[y, x] <= reach * 1.4:
                start = tuple(np.rint(pose.xy[f"{side}_{anchor}"]).astype(int))
                cv2.line(extension, start, (x, y), 1, reach)
                cv2.circle(extension, (x, y), reach, 1, -1)
    return extension.astype(bool)


def find_people(rgb: np.ndarray, device: str, *, backend: str | None = None) -> tuple[tuple[Person, ...], int]:
    import torch

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    boxes = _boxes(rgb, device)
    if not boxes:
        raise ValueError("没有找到可替换的人物。")
    masks = _mask_prompts(rgb, boxes, device, backend or segmentation_backend())

    people = []
    for box, mask in zip(boxes, masks, strict=True):
        left, top, right, bottom = _pad_box(box, mask.shape, .08)
        scoped = np.zeros(mask.shape, dtype=bool)
        scoped[top:bottom, left:right] = mask[top:bottom, left:right]
        area = int(scoped.sum())
        if area < max(12, (right - left) * (bottom - top) * .05):
            continue
        for index, person in enumerate(people):
            overlap = np.count_nonzero(scoped & person.mask)
            # 检测器有时会同时框住整个人和腿部，两块掩码绝大部分重叠时合并。
            other_area = np.count_nonzero(person.mask)
            smaller = min(area, other_area)
            threshold = .66 if smaller < .4 * max(area, other_area) else .84
            if overlap > threshold * smaller:
                people[index] = replace(person, mask=person.mask | scoped)
                break
        else:
            people.append(Person(box, scoped, _local_pose(rgb, scoped, box)))
    if not people:
        raise ValueError("检测到人物，但没有得到可用的分割轮廓。")
    people = [
        replace(person, pose=_foot_contacts(person.pose, person.mask),
                mask=_cover_extremities(person.mask, person.pose))
        for person in people
    ]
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
