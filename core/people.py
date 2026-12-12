"""在照片中检测、分割并估计每个人的姿态。"""

import logging
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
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
# 仅并行 CPU 姿态估计，GPU 检测和分割仍按帧执行，避免并发占用多份显存。
_POSE_POOL = ThreadPoolExecutor(max_workers=min(6, os.cpu_count() or 1), thread_name_prefix="pose")


@dataclass(frozen=True)
class Person:
    box: tuple[int, int, int, int]
    mask: np.ndarray
    pose: Pose | None
    worn: np.ndarray | None = None

    @property
    def ground(self) -> int:
        return self.box[3]

    @property
    def removal(self) -> np.ndarray:
        return self.mask if self.worn is None else self.mask | self.worn


@lru_cache(maxsize=1)
def _detector(device: str):
    from torchvision.models.detection import (
        FasterRCNN_MobileNet_V3_Large_FPN_Weights,
        fasterrcnn_mobilenet_v3_large_fpn,
    )

    weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
    model = fasterrcnn_mobilenet_v3_large_fpn(weights=weights, box_score_thresh=.16).to(device).eval()
    categories = weights.meta["categories"]
    labels = {name: categories.index(name) for name in ("person", "backpack", "handbag")}
    return weights.transforms(), model, labels


def _boxes(rgb: np.ndarray, device: str):
    return _detect_batch([rgb], device)[0]


def _detect_batch(frames, device):
    import torch

    transform, model, ids = _detector(device)
    with torch.inference_mode():
        inputs = []
        try:
            inputs = [transform(Image.fromarray(rgb)).to(device) for rgb in frames]
            predictions = model(inputs)
        except torch.cuda.OutOfMemoryError:
            if len(frames) == 1:
                raise
        else:
            return [_filter_boxes(rgb, prediction, ids)
                    for rgb, prediction in zip(frames, predictions, strict=True)]
    # 其他任务占用显存时退回逐帧检测。先离开异常处理释放批量推理的中间张量。
    del inputs
    return [_boxes(rgb, device) for rgb in frames]


def _filter_boxes(rgb, prediction, ids):
    labels, scores = prediction["labels"], prediction["scores"]
    selected = (((labels == ids["person"]) | (labels == ids["backpack"])) & (scores >= .38))
    selected |= (labels == ids["handbag"]) & (scores >= .16)
    rects = prediction["boxes"][selected].cpu().numpy()
    labels = prediction["labels"][selected].cpu().numpy()
    height, width = rgb.shape[:2]
    boxes, accessories = [], []
    for (x0, y0, x1, y1), label in zip(rects, labels, strict=True):
        left, top = max(0, int(x0)), max(0, int(y0))
        right, bottom = min(width, int(np.ceil(x1))), min(height, int(np.ceil(y1)))
        if right - left >= 9 and bottom - top >= 13:
            box = (left, top, right, bottom)
            if label != ids["person"]:
                accessories.append(box)
                continue
            area = (right - left) * (bottom - top)
            # 高置信度的大框完全包含的小框通常是同一人的局部。
            if any(
                l <= left and t <= top and r >= right and b >= bottom
                and area < (r - l) * (b - t) * .55
                for l, t, r, b in boxes
            ):
                continue
            boxes.append(box)
    return boxes, accessories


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
    for side in ("left", "right"):
        wrist = f"{side}_wrist"
        if wrist in primary and wrist in points and np.linalg.norm(primary[wrist] - points[wrist]) > .33 * reference.torso:
            # 腕部换到另一处后，原来估计的手掌不能继续拿来定方向。
            for name in (f"{side}_palm", f"{side}_fingertip"):
                points.pop(name, None)
    points.update(primary)
    # 下半身被遮住时，只用已定位的上半身，保留抬手等实际可见的动作。
    upper_body = {name for name in JOINTS if not name.endswith(("knee", "ankle"))}
    if not upper_body <= points.keys():
        return reference
    pose = Pose(points, {name: depth.get(name, 0.) for name in JOINTS}, "rtmw-l")
    if pose.torso < 8:
        return reference
    if not pose.has_legs and pose.midpoint("hip")[1] - pose.midpoint("shoulder")[1] < .65 * pose.torso:
        return reference
    down = (pose.midpoint("hip") - pose.midpoint("shoulder")) / pose.torso
    across = np.array([down[1], -down[0]])
    shoulder = np.dot(points["left_shoulder"] - points["right_shoulder"], across)
    hip = np.dot(points["left_hip"] - points["right_hip"], across)
    # 背向镜头时，解剖学左肩投影到画面左侧。侧身时左右点靠近，保留原素材角度。
    rear = shoulder < -.23 * pose.torso and hip < -.10 * pose.torso
    eyes = [points.get(f"{side}_eye") for side in ("left", "right")]
    if all(point is not None for point in eyes):
        # 背身回头常看不清远侧眼睛，髋线也可能缩成一点。双眼几乎重合时提高肩线的权重。
        distant_eye = np.linalg.norm(eyes[0] - eyes[1]) < .065 * pose.torso
        rear |= distant_eye and shoulder < -.42 * pose.torso and hip < .045 * pose.torso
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
    if pose.inverted:
        return _hand_contacts(pose, mask)
    if not pose.has_legs:
        return pose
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


def _hand_contacts(pose, mask):
    """倒立时找手掌下沿，供接地和静态角色的摆放使用。"""
    points = dict(pose.xy)
    height, width = mask.shape
    for side in ("left", "right"):
        wrist = points[f"{side}_wrist"]
        palm = points.get(f"{side}_palm", points.get(f"{side}_fingertip"))
        if palm is None or wrist[1] < pose.midpoint("shoulder")[1] + .18 * pose.torso:
            continue
        finger = points.get(f"{side}_fingertip", palm)
        tip = palm * .45 + finger * .55
        part = np.vstack((wrist, tip))
        radius = max(3, round(pose.torso * .13))
        low = np.maximum(np.floor(part.min(axis=0) - radius), 0).astype(int)
        high = np.minimum(np.ceil(part.max(axis=0) + radius), (width, height)).astype(int)
        x0, y0 = low
        x1, y1 = high
        yy, xx = np.nonzero(mask[y0:y1, x0:x1])
        if not len(yy):
            continue
        yy, xx = yy + y0, xx + x0
        near = np.abs(xx - tip[0]) <= radius
        if np.count_nonzero(near) < 5:
            continue
        ground = float(np.percentile(yy[near], 94))
        if ground < wrist[1] or ground > tip[1] + radius:
            continue
        edge = near & (yy >= ground - max(2., .025 * pose.torso))
        points[f"{side}_hand_contact"] = np.array([np.median(xx[edge]), ground])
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
            if name not in pose.xy or f"{side}_{anchor}" not in pose.xy:
                continue
            x, y = np.rint(pose.xy[name]).astype(int)
            reach = max(3, round(pose.torso * (.10 if end == "toe" else .055)))
            if 0 <= x < width and 0 <= y < height and distance[y, x] <= reach * 1.4:
                start = tuple(np.rint(pose.xy[f"{side}_{anchor}"]).astype(int))
                cv2.line(extension, start, (x, y), 1, reach)
                cv2.circle(extension, (x, y), reach, 1, -1)
    return extension.astype(bool)


def _assign_accessory(people, mask, box):
    """只有和原人物轮廓相接的随身包，才随真人一起清除。"""
    left, top, right, bottom = _pad_box(box, mask.shape, .09)
    bag = np.zeros(mask.shape, bool)
    bag[top:bottom, left:right] = mask[top:bottom, left:right]
    pixels = np.count_nonzero(bag)
    if pixels < max(16, (right - left) * (bottom - top) * .09):
        return
    center_y = (box[1] + box[3]) / 2
    best, wearer = .13, None
    for index, person in enumerate(people):
        person_height = person.box[3] - person.box[1]
        if not person.box[1] + .14 * person_height <= center_y <= person.box[1] + .65 * person_height:
            continue
        radius = max(3, round(person_height * .032))
        near_body = cv2.dilate(person.mask.astype(np.uint8), cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1),
        )).astype(bool)
        score = np.count_nonzero(bag & near_body) / pixels
        if score > best:
            best, wearer = score, index
    if wearer is not None:
        person = people[wearer]
        people[wearer] = replace(person, worn=bag if person.worn is None else person.worn | bag)


def _raised_foot_prompts(people, shape):
    height, width = shape
    for index, person in enumerate(people):
        pose = person.pose
        if pose is None or not pose.has_legs:
            continue
        for side, other in (("left", "right"), ("right", "left")):
            ankle = pose.xy[f"{side}_ankle"]
            knee = pose.xy[f"{side}_knee"]
            if pose.xy[f"{other}_ankle"][1] - ankle[1] <= .40 * pose.torso or ankle[1] >= knee[1]:
                continue
            toe, heel = pose.xy.get(f"{side}_toe"), pose.xy.get(f"{side}_heel")
            if toe is None or heel is None or abs(toe[0] - ankle[0]) < .04 * pose.torso:
                continue
            direction = np.sign(toe[0] - ankle[0])
            edges = ankle[0] + np.array([-.14, .62]) * direction * pose.torso
            top = min(heel[1], ankle[1] - .42 * pose.torso)
            bottom = ankle[1] + .28 * pose.torso
            box = np.rint([edges.min(), top, edges.max(), bottom]).astype(int)
            box = np.clip(box, 0, [width, height, width, height])
            if box[2] - box[0] >= 10 and box[3] - box[1] >= 10:
                yield index, box.tolist(), heel


def _refine_raised_feet(people, rgb, device, backend):
    prompts = list(_raised_foot_prompts(people, rgb.shape[:2]))
    if not prompts:
        return
    masks = _mask_prompts(rgb, [box for _, box, _ in prompts], device, backend)
    for (index, (x0, y0, x1, y1), heel), mask in zip(prompts, masks, strict=True):
        person = people[index]
        shoe = mask[y0:y1, x0:x1]
        area = np.count_nonzero(shoe)
        if not 12 <= area <= .24 * person.pose.torso ** 2:
            continue
        current = person.mask[y0:y1, x0:x1]
        hx, hy = np.rint(heel - (x0, y0)).astype(int)
        if not (0 <= hx < shoe.shape[1] and 0 <= hy < shoe.shape[0] and shoe[hy, hx]):
            continue
        if np.count_nonzero(shoe & current) < .11 * area:
            continue
        expanded = person.mask.copy()
        expanded[y0:y1, x0:x1] |= shoe
        people[index] = replace(person, mask=expanded)


def find_people(rgb: np.ndarray, device: str, *, backend: str | None = None, allow_empty: bool = False) -> tuple[tuple[Person, ...], int]:
    import torch

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    boxes, accessories = _boxes(rgb, device)
    if not boxes:
        if allow_empty:
            return (), 0
        raise ValueError("没有找到可替换的人物。")
    backend = backend or segmentation_backend()
    people, poses = _start_poses(rgb, boxes, accessories, device, backend)
    if not people and not allow_empty:
        raise ValueError("检测到人物，但没有得到可用的分割轮廓。")
    return _finish_poses(rgb, people, poses, device, backend), len(boxes)


def video_people(frames, device, backend):
    """按输入顺序返回每帧的人物。检测和分割在调用线程执行，CPU 姿态最多预取三帧。"""
    import torch

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = 3 if device.startswith("cuda") else 1
    pending = deque()
    for start in range(0, len(frames), batch_size):
        batch = frames[start:start + batch_size]
        detections = _detect_batch(batch, device)
        for rgb, (boxes, accessories) in zip(batch, detections, strict=True):
            people, poses = _start_poses(rgb, boxes, accessories, device, backend) if boxes else ([], [])
            pending.append((rgb, people, poses))
            if len(pending) >= 3:
                yield _finish_poses(*pending.popleft(), device, backend)
    while pending:
        yield _finish_poses(*pending.popleft(), device, backend)


def _start_poses(rgb, boxes, accessories, device, backend):
    masks = iter(_mask_prompts(rgb, boxes + accessories, device, backend))

    people = []
    poses = []
    for box in boxes:
        mask = next(masks)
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
            # 保留合并前的实例掩码供姿态筛选。下面的合并会创建新数组。
            poses.append(_POSE_POOL.submit(_local_pose, rgb, scoped, box))
            people.append(Person(box, scoped, None))
    for box, mask in zip(accessories, masks, strict=True):
        _assign_accessory(people, mask, box)
    return people, poses


def _finish_poses(rgb, people, poses, device, backend):
    if not people:
        return ()
    # 按检测顺序取回结果，完成顺序不会改变人物与关节的对应关系。
    people = [replace(p, pose=f.result()) for p, f in zip(people, poses, strict=True)]
    _refine_raised_feet(people, rgb, device, backend)
    people = [
        replace(person, pose=_foot_contacts(person.pose, person.mask),
                mask=_cover_extremities(person.mask, person.pose))
        for person in people
    ]
    return tuple(sorted(people, key=lambda person: person.ground))


def inspect_people(rgb: np.ndarray, people: tuple[Person, ...]) -> np.ndarray:
    if len(people) == 1:
        person = people[0]
        return inspect_pose(rgb, person.removal, person.pose)
    preview = rgb
    for index, person in enumerate(people, start=1):
        preview = inspect_pose(preview, person.removal, person.pose)
        x, y, _, _ = person.box
        position = (x + 2, max(17, y + 15))
        cv2.putText(preview, str(index), position, cv2.FONT_HERSHEY_SIMPLEX, .55, (38, 46, 42), 4, cv2.LINE_AA)
        cv2.putText(preview, str(index), position, cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 247, 185), 1, cv2.LINE_AA)
    return preview
