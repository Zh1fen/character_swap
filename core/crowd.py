"""多人重叠时的前景补全和被挡住的支撑位置估计。"""

import logging
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image

LOG = logging.getLogger(__name__)


def _overlap(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    smaller = min((box[2] - box[0]) * (box[3] - box[1]) for box in (a, b))
    return width * height / max(1, smaller)


@lru_cache(maxsize=1)
def _semantic_model():
    from torchvision.models.segmentation import (
        LRASPP_MobileNet_V3_Large_Weights,
        lraspp_mobilenet_v3_large,
    )

    weights = LRASPP_MobileNet_V3_Large_Weights.DEFAULT
    model = lraspp_mobilenet_v3_large(weights=weights, progress=False).eval()
    return weights.transforms(), model, weights.meta["categories"].index("person")


def _probability(rgb):
    import torch
    from torch.nn.functional import interpolate

    transform, model, label = _semantic_model()
    with torch.inference_mode():
        prediction = model(transform(Image.fromarray(rgb))[None])["out"]
        person = prediction.softmax(dim=1)[:, label:label + 1]
        probability = interpolate(person, size=rgb.shape[:2], mode="bilinear", align_corners=False)
    return probability[0, 0].numpy()


def _merge_semantic(mask, probability, reach):
    """只接受与已检测人物相连的语义区域，限制填补边界漏失的范围。"""
    proposed = (probability >= .50).astype(np.uint8)
    _, labels = cv2.connectedComponents(proposed)
    covered = np.bincount(labels[mask], minlength=int(labels.max()) + 1)
    regions = np.bincount(labels.ravel(), minlength=len(covered))
    owned = covered >= np.maximum(4., regions * .16)
    owned[0] = False
    distance = cv2.distanceTransform(np.uint8(~mask), cv2.DIST_L2, 5)
    return mask | (owned[labels] & (distance <= reach))


def _recover_upper_edges(rgb, people, mask, device, backend):
    """轮廓碰到人物框顶部时，用扩大后的框回查举起的手或头部。"""
    import torch

    from .people import _mask_prompts

    height, width = mask.shape
    prompts = []
    for person in people:
        x0, y0, x1, y1 = person.box
        span = y1 - y0
        if y0 < 4 or span < 30:
            continue
        # 顶部没有前景时，原框一般已经留出足够余量。
        top_band = person.mask[max(0, y0 - 2):y0 + max(3, round(span * .045))]
        if not top_band.any():
            continue
        side = max(2, round((x1 - x0) * .07))
        box = (max(0, x0 - side), max(0, y0 - round(span * .24)), min(width, x1 + side), y1)
        prompts.append((person, box, min(height, y0 + round(.30 * span))))
    if not prompts:
        return mask
    device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    masks = _mask_prompts(rgb, [box for _, box, _ in prompts], device, backend)
    completed = mask.copy()
    for (person, (left, top, right, bottom), limit), candidate in zip(prompts, masks, strict=True):
        local = candidate[top:bottom, left:right]
        existing = person.mask[top:bottom, left:right]
        overlap = np.count_nonzero(local & existing)
        area = np.count_nonzero(existing)
        if overlap < .62 * area or np.count_nonzero(local) > 1.62 * area:
            continue
        completed[top:limit, left:right] |= candidate[top:limit, left:right]
    return completed


def complete_crowd_mask(rgb, people, mask, device, backend):
    if len(people) < 5:
        return mask
    crowded = sum(any(_overlap(person.box, other.box) >= .20 for other in people if other is not person)
                  for person in people)
    if crowded < max(3, len(people) * .55):
        return mask
    mask = _recover_upper_edges(rgb, people, mask, device, backend)
    try:
        probability = _probability(rgb)
    except (OSError, RuntimeError) as error:
        LOG.warning("语义分割暂不可用，继续使用人物实例掩码。%s", error)
        return mask
    # 语义模型的输出比较粗，用原照片的边缘引导分数过渡。
    radius = max(2, round(min(mask.shape) * .012))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    probability = cv2.ximgproc.guidedFilter(gray, probability, radius, 25.)
    expanded = _merge_semantic(mask, probability, max(8., min(mask.shape) * .062))
    # 前后排交叠时，漏分的衣物会在实例之间留下窄缝并成为补洞的错误参考。
    gap = min(12, max(4, round(min(mask.shape) * .033)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap * 2 + 1,) * 2)
    closed = cv2.morphologyEx(expanded.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    return expanded | closed.astype(bool)


def occluded_floor(person, people, shape):
    """仅在下半身确实被邻人挡住时，估计背景角色的摆放高度。"""
    left, _, right, bottom = person.box
    height = bottom - person.box[1]
    if left <= 2 or right >= shape[1] - 2 or bottom >= shape[0] - 2:
        return None
    pose = person.pose
    if pose is not None:
        hip = pose.midpoint("hip")
        if hip[1] - pose.midpoint("shoulder")[1] < .62 * pose.torso:
            return None
        if pose.has_legs:
            leg_span = max(np.linalg.norm(pose.xy[side + "_ankle"] - hip) for side in ("left", "right"))
            if leg_span >= .90 * pose.torso:
                return None
    elif height < (right - left) * 1.15:
        return None

    estimates = []
    for other in people:
        if other is person or _overlap(person.box, other.box) < .16:
            continue
        contacts = [other.pose.xy[name][1] for name in ("left_contact", "right_contact")
                    if other.pose is not None and name in other.pose.xy]
        if not contacts:
            continue
        ground = max(contacts)
        if ground < bottom + max(9., height * .14) or other.box[1] > bottom - .06 * height:
            continue
        other_height = other.box[3] - other.box[1]
        estimates.append(ground - max(5., other_height * .09))
    if not estimates:
        return None
    estimate = min(float(np.median(estimates)), bottom + .83 * height, shape[0] - 1.)
    return estimate if estimate > bottom + .09 * height else None
