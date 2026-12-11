"""将角色素材拆成可独立转动的部件，再投影到目标骨架。"""

from dataclasses import dataclass
from itertools import pairwise

import cv2
import numpy as np

from .composite import (
    paint_contact_shadow,
    prefilter_sprite,
    soften_outline,
    warp_sprite,
)
from .vision import Pose

ARMS = ("shoulder", "elbow", "wrist")
LEGS = ("hip", "knee", "ankle")
SIDES = ("left", "right")


@dataclass(frozen=True)
class Rig:
    torso: np.ndarray
    pose: Pose
    textures: dict
    radii: dict
    terminals: dict
    facing: int
    rear_torso: np.ndarray | None = None


def _unit(vector):
    return vector / max(float(np.linalg.norm(vector)), 1e-5)


def _cross(vector):
    return np.array([-vector[1], vector[0]])


def _smooth_step(value):
    t = np.clip(value, 0., 1.)
    return t * t * (3. - 2. * t)


def _premultiply(rgba):
    pixels = rgba.astype(np.float32) / 255
    pixels[:, :, :3] *= pixels[:, :, 3:4]
    return pixels


def _polygon(shape, points):
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.rint(points).astype(np.int32)], 255, cv2.LINE_AA)
    return mask


def _round_corners(points, radius):
    """用短的二次曲线连接躯干剪裁线，限制圆角对造型的影响。"""
    before = np.roll(points, 1, axis=0) - points
    after = np.roll(points, -1, axis=0) - points
    start = points + before * np.minimum(.44, radius / np.maximum(np.linalg.norm(before, axis=1), 1))[:, None]
    stop = points + after * np.minimum(.44, radius / np.maximum(np.linalg.norm(after, axis=1), 1))[:, None]
    t = np.linspace(0, 1, 8)[None, :, None]
    arcs = (1 - t) ** 2 * start[:, None] + 2 * t * (1 - t) * points[:, None] + t ** 2 * stop[:, None]
    return arcs.reshape(-1, 2)


def _local_rgb(rgba, position, radius):
    height, width = rgba.shape[:2]
    x, y = np.rint(position).astype(int)
    x0, x1 = np.clip([x - radius, x + radius + 1], 0, width)
    y0, y1 = np.clip([y - radius, y + radius + 1], 0, height)
    patch = rgba[y0:y1, x0:x1]
    opaque = patch[patch[:, :, 3] > 180, :3]
    return np.median(opaque, axis=0) if len(opaque) else np.median(rgba[rgba[:, :, 3] > 180, :3], axis=0)


def _texture(rgba, sections, radius):
    """把每段素材的实际横截面拉直成纹理条，接头共享同一横截面。"""
    centers = np.asarray(sections, dtype=np.float32)[:, :2]
    widths = np.asarray(sections, dtype=np.float32)[:, 2]
    tangents = np.vstack((centers[1] - centers[0], centers[2] - centers[0], centers[2] - centers[1]))
    sections = np.stack([
        point + _cross(_unit(tangent)) * width * np.linspace(-1, 1, 49)[:, None]
        for point, tangent, width in zip(centers, tangents, widths, strict=True)
    ])
    interpolation = np.linspace(0, 1, 40)[:, None, None]
    coordinates = np.vstack([a + (b - a) * interpolation for a, b in pairwise(sections)])
    texture = cv2.remap(rgba, coordinates[:, :, 0].astype(np.float32),
                        coordinates[:, :, 1].astype(np.float32), cv2.INTER_LINEAR)
    # 轮廓外的采样通常落在透明区，用同一行最近的真实纹理填满。
    for index, row in enumerate(texture):
        known = np.flatnonzero(row[:, 3] > 210)
        if len(known):
            nearest = np.argmin(np.abs(np.arange(len(row))[:, None] - known), axis=1)
            row[:, :3] = row[known[nearest], :3]
        else:
            row[:, :3] = _local_rgb(rgba, centers[min(index // 27, 2)], radius)
    return cv2.GaussianBlur(texture[:, :, :3], (5, 5), 1).astype(np.float32) / 255


def _generic_torso(rgba, pose):
    """普通素材用肩髋和脸部推断躯干范围，素材透明通道保留原轮廓。"""
    height, width = rgba.shape[:2]
    shoulder, hip = pose.midpoint("shoulder"), pose.midpoint("hip")
    down = _unit(hip - shoulder)
    across = _cross(down)
    yy, xx = np.indices((height, width), dtype=np.float32)
    dx, dy = xx - shoulder[0], yy - shoulder[1]
    lateral = np.abs(dx * across[0] + dy * across[1])
    axial = dx * down[0] + dy * down[1]
    span = np.linalg.norm(pose.xy["left_shoulder"] - pose.xy["right_shoulder"]) * .62
    head = pose.xy["nose"] - down * pose.torso * .13
    head_space = ((xx - head[0]) ** 2 + (yy - head[1]) ** 2) <= (pose.torso * .49) ** 2
    inside = (lateral <= max(span, pose.torso * .26)) & (axial >= -pose.torso * .24) & (axial <= pose.torso * 1.12)
    return np.uint8(inside | head_space) * 255


def _terminal(rgba, coordinates, unit):
    start, tip, points = coordinates
    mask = _polygon(rgba.shape[:2], points)
    part = rgba.copy()
    part[:, :, 3] = cv2.multiply(mask, rgba[:, :, 3], scale=1 / 255)
    x, y, width, height = cv2.boundingRect(part[:, :, 3])
    if not width or not height:
        return None
    offset = np.array([x, y])
    start, tip = np.array(start) - offset, np.array(tip) - offset
    sprite = _premultiply(part[y:y + height, x:x + width])
    yy, xx = np.indices((height, width), dtype=np.float32)
    axis = _unit(tip - start)
    along = (xx - start[0]) * axis[0] + (yy - start[1]) * axis[1]
    sprite *= _smooth_step(.82 + along / max(unit * .13, 1))[:, :, None]
    return sprite, start, tip, unit


def _restore_torso(rgba, mask, profile, scale):
    """用可见的同一区域颜色补被挡住的躯干，保留浅色肚皮的轮廓。"""
    shape = rgba.shape[:2]
    erased = np.maximum.reduce([
        _polygon(shape, np.array(contour) * scale) for contour in profile["remove"]
    ])
    missing = (erased > 0) & (mask > 0)
    known = (erased == 0) & (rgba[:, :, 3] > 235) & (mask > 240)
    belly = _polygon(shape, np.array(profile["belly"]) * scale)
    work_size = (max(1, shape[1] // 4), max(1, shape[0] // 4))
    rgb = rgba[:, :, :3].astype(np.float32)
    # 轮廓上重新区分肚皮和身体。只从同一侧借纹理，避免把深色手掌扩散成色斑。
    repair = np.zeros_like(rgb)
    for region in (belly, 255 - belly):
        weight = known.astype(np.float32) * (region / 255)
        pixels = cv2.resize(rgb * weight[:, :, None], work_size, interpolation=cv2.INTER_AREA)
        weights = cv2.resize(weight, work_size, interpolation=cv2.INTER_AREA)
        estimate = np.zeros_like(pixels)
        for sigma in (22, 11, 5, 2):
            normalizer = cv2.GaussianBlur(weights, (0, 0), sigma)
            color = cv2.GaussianBlur(pixels, (0, 0), sigma) / np.maximum(normalizer[:, :, None], 1e-6)
            if sigma == 22:
                prototype = np.median(rgb[weight > .7], axis=0) if np.any(weight > .7) else np.median(rgb[known], axis=0)
                estimate[:] = prototype
            trust = np.clip(normalizer * 11, 0, 1)[:, :, None]
            estimate = color * trust + estimate * (1 - trust)
        repair += cv2.resize(estimate, shape[::-1]) * (region[:, :, None] / 255)
    output = rgba.copy()
    output[missing, :3] = np.uint8(np.rint(repair[missing].clip(0, 255)))
    output[missing, 3] = 255
    return output


def _rear_surface(body, pose, profile, scale):
    """用素材的外侧皮肤颜色重建简化背面，去掉原贴图上的五官和肚皮。"""
    height, width = body.shape[:2]
    silhouette = body[:, :, 3] > 190
    belly = _polygon((height, width), np.array(profile["belly"]) * scale) > 0
    yy, xx = np.indices((height, width), dtype=np.float32)
    nose = pose.xy["nose"]
    face = np.hypot(xx - nose[0], yy - nose[1]) < .36 * pose.torso
    valid = silhouette & ~belly & ~face & (body[:, :, 0] > 130)
    if not valid.any():
        return None
    work_size = (max(1, width // 4), max(1, height // 4))
    rgb = body[:, :, :3].astype(np.float32)
    weight = cv2.resize(valid.astype(np.float32), work_size, interpolation=cv2.INTER_AREA)
    colors = cv2.resize(rgb * valid[:, :, None], work_size, interpolation=cv2.INTER_AREA)
    guess = np.broadcast_to(np.median(rgb[valid], axis=0), colors.shape).copy()
    for sigma in (22, 10, 4):
        count = cv2.GaussianBlur(weight, (0, 0), sigma)[:, :, None]
        mean = cv2.GaussianBlur(colors, (0, 0), sigma) / np.maximum(count, 1e-6)
        opacity = np.clip(count * 8, 0, 1)
        guess = guess * (1 - opacity) + mean * opacity
    rear = body.copy()
    distance = cv2.distanceTransform(silhouette.astype(np.uint8), cv2.DIST_L2, 5)
    shade = .91 + .10 * np.clip(distance / max(1, pose.torso * .25), 0, 1)
    rear[:, :, :3] = np.uint8(np.rint((cv2.resize(guess, (width, height)) * shade[:, :, None]).clip(0, 255)))
    return _premultiply(rear)


def build_rig(rgba: np.ndarray, pose: Pose, profile: dict | None = None) -> Rig:
    """重建不可见的躯干像素，并缓存手、脚、上臂、前臂、大腿和小腿纹理。"""
    body = rgba.copy()
    height, width = rgba.shape[:2]
    scale = None if profile is None else np.array([width, height]) / profile["reference"]
    if profile is None:
        mask = _generic_torso(rgba, pose)
    else:
        contour = _round_corners(np.array(profile["body"]) * scale, .082 * pose.torso)
        mask = _polygon((height, width), contour)
        body = _restore_torso(rgba, mask, profile, scale)
    body[:, :, 3] = cv2.multiply(body[:, :, 3], cv2.GaussianBlur(mask, (5, 5), .9), scale=1 / 255)

    textures, radii, terminals = {}, {}, {}
    for side in SIDES:
        for chain in (ARMS, LEGS):
            key = f"{side}_{chain[0]}"
            source = np.array([pose.xy[f"{side}_{joint}"] for joint in chain])
            if profile is None:
                sections = np.column_stack((source, pose.torso * np.array([.135, .092, .045])))
                start = source[-1]
                tip = start + _unit(start - source[1]) * pose.torso * .14
                normal = _cross(_unit(tip - start)) * pose.torso * .09
                polygon = [start - normal, tip - normal, tip + normal, start + normal]
            else:
                sections = np.array(profile["texture"][key]) * [*scale, scale.mean()]
                start, tip, polygon = (np.array(part) * scale for part in profile["ends"][key])
            textures[key] = _texture(rgba, sections, max(2, round(pose.torso * .045)))
            radii[key] = sections[:, 2] / pose.torso
            terminal = _terminal(rgba, (start, tip, polygon), pose.torso)
            if terminal is not None:
                terminals[key] = terminal
    rear = _rear_surface(body, pose, profile, scale) if profile is not None and profile.get("rear_view") else None
    return Rig(_premultiply(body), pose, textures, radii, terminals,
               0 if profile is None else profile.get("facing", 0), rear)


def _over(canvas, layer):
    canvas *= 1 - layer[:, :, 3:4]
    canvas += layer


def _affine(image, start, endpoint, new_start, new_endpoint, scale, size, *, mirror=False, length_scale=None):
    axis = _unit(endpoint - start)
    target = _unit(new_endpoint - new_start)
    normal = _cross(target) * (-1 if mirror else 1)
    along = scale if length_scale is None else length_scale
    matrix = np.column_stack((target * along, normal * scale)) @ np.column_stack((axis, _cross(axis))).T
    offset = new_start - matrix @ start
    return warp_sprite(image, np.column_stack((matrix, offset)), size)


def _body_layer(rig, target, size, mirror, scale):
    art = rig.pose
    src, dst = art.midpoint("shoulder"), target.midpoint("shoulder")
    source_down = _unit(art.midpoint("hip") - src)
    down = _unit(target.midpoint("hip") - dst)
    across = _cross(down) * (-1 if mirror else 1)
    spans = [np.linalg.norm(pose.xy["left_shoulder"] - pose.xy["right_shoulder"]) for pose in (art, target)]
    shape_scale = np.clip(.60 + .40 * spans[1] / max(spans[0] * scale, 1), .75, 1.13)
    basis = np.column_stack((source_down, _cross(source_down)))
    transform = np.column_stack((down * scale, across * scale * shape_scale)) @ basis.T
    inverse = np.linalg.inv(transform)
    plate = rig.rear_torso if target.back_facing and rig.rear_torso is not None else rig.torso
    head = target.xy["nose"]
    if plate is rig.rear_torso:
        # 背面用耳部位置稳定头饰，避免把不可见的鼻点当作可靠的定位。
        ears = [target.xy[name] for name in ("left_ear", "right_ear") if name in target.xy]
        if ears:
            head = np.mean(ears, axis=0)
    distance = head - (dst + transform @ (art.xy["nose"] - src))
    limit = .35 * target.torso
    shift = inverse @ (distance * min(1., limit / max(float(np.linalg.norm(distance)), 1.)))
    yy, xx = np.indices((size[1], size[0]), dtype=np.float32)
    sx = (xx - dst[0]) * inverse[0, 0] + (yy - dst[1]) * inverse[0, 1] + src[0]
    sy = (xx - dst[0]) * inverse[1, 0] + (yy - dst[1]) * inverse[1, 1] + src[1]
    # 肩以下留在人体骨架上。颈部用平滑过渡把头当成独立部件。
    along = (sx - src[0]) * source_down[0] + (sy - src[1]) * source_down[1]
    head_axis = min(-.12 * art.torso, np.dot(art.xy["nose"] - src, source_down) + .08 * art.torso)
    # 限制沿颈部轴向的位移，保证坐标变换连续单调，避免颈部折成尖角。
    axial_shift = float(np.dot(shift, source_down))
    axial_limit = abs(head_axis) * .52
    shift += source_down * (np.clip(axial_shift, -axial_limit, axial_limit) - axial_shift)
    axial_shift = float(np.dot(shift, source_down))
    point = along
    for _ in range(10):
        weight = _smooth_step(point / head_axis)
        point = along - axial_shift * weight
    map_x, map_y = sx - shift[0] * weight, sy - shift[1] * weight
    plate, ratio = prefilter_sprite(plate, scale * min(1., shape_scale))
    if ratio is not None:
        map_x = (map_x + .5) * ratio[0] - .5
        map_y = (map_y + .5) * ratio[1] - .5
    return cv2.remap(plate, map_x.astype(np.float32), map_y.astype(np.float32), cv2.INTER_LINEAR)


def _lock_contact(layer, contact, torso):
    """把渲染部件的支撑边对齐到照片里的接触位置。"""
    yy, xx = np.nonzero(layer[:, :, 3] > .45)
    if not len(yy):
        return layer, np.zeros(2)
    floor = np.percentile(yy, 97)
    near_floor = yy >= floor - max(2, .025 * torso)
    sole = np.array([np.median(xx[near_floor]), floor])
    shift = np.clip(contact - sole, -np.array([.07, .20]) * torso, np.array([.07, .20]) * torso)
    matrix = np.column_stack((np.eye(2), shift))
    return cv2.warpAffine(layer, matrix, layer.shape[1::-1]), shift


def _limb(canvas, joints, widths, texture, *, fade_root=False):
    """按像素到两段目标骨骼的距离渲染弯曲肢体，关节处平滑相接。"""
    height, width = canvas.shape[:2]
    directions = [_unit(b - a) for a, b in pairwise(joints)]
    bend = np.clip((1 - np.dot(*directions)) * .5, 0., 1.)
    blend_radius = max(1., widths[1] * (.32 + .80 * bend))
    radius = max(widths) + 2 + blend_radius * .25
    x0, y0 = np.maximum(np.floor(joints.min(axis=0) - radius), 0).astype(int)
    x1, y1 = np.minimum(np.ceil(joints.max(axis=0) + radius), (width, height)).astype(int)
    if x0 >= x1 or y0 >= y1:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    distances, longitudinal, transverse, opacity = [], [], [], []
    for index, (a, b) in enumerate(pairwise(joints)):
        delta = b - a
        length = max(float(np.linalg.norm(delta)), 1)
        vx, vy = delta / length
        along = (xx - a[0]) * vx + (yy - a[1]) * vy
        across = (yy - a[1]) * vx - (xx - a[0]) * vy
        t = (along / length).clip(0, 1)
        radial = np.hypot(across, along - t * length)
        tone = _smooth_step(t)
        w = widths[index] * (1 - tone) + widths[index + 1] * tone
        distances.append(radial - w)
        longitudinal.append((t + index) * (texture.shape[0] - 1) / 2)
        transverse.append((across / w * .5 + .5).clip(0, 1) * (texture.shape[1] - 1))
        opacity.append(_smooth_step((along + widths[0] * .35) / max(widths[0] * 1.66, 1))
                       if index == 0 and fade_root else np.ones_like(along))
    # 两段肢体的距离场做平滑并集，尤其去掉内肘、内膝相交的锐利凹角。
    difference = distances[0] - distances[1]
    overlap = np.maximum(blend_radius - np.abs(difference), 0) / blend_radius
    edge = np.minimum(*distances) - blend_radius * .25 * overlap ** 2
    blend = _smooth_step(.5 + difference / max(2, widths[1] * .78))
    data = [
        cv2.remap(texture, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR)
        for x, y in zip(transverse, longitudinal, strict=True)
    ]
    rgb = data[0] * (1 - blend[:, :, None]) + data[1] * blend[:, :, None]
    shade = .91 + .10 * np.clip(-edge / max(widths[1], 1), 0, 1)
    rgb *= shade[:, :, None]
    alpha = (_smooth_step(.54 - edge / 1.40) * (opacity[0] * (1 - blend) + opacity[1] * blend))[:, :, None]
    _over(canvas[y0:y1, x0:x1], np.concatenate((rgb * alpha, alpha), axis=2))


def render_rig(rig: Rig, target: Pose, size: tuple[int, int]) -> np.ndarray:
    body_scale = float(np.clip(target.torso / rig.pose.torso, .04, 6))
    canvas = np.zeros((size[1], size[0], 4), np.float32)
    down = _unit(target.midpoint("hip") - target.midpoint("shoulder"))
    lateral = float(np.dot(target.xy["nose"] - target.midpoint("shoulder"), -_cross(down)))
    # 照片里的脸明显偏向另一侧时，镜像素材并交换左右配件。
    mirror = bool(not (target.back_facing and rig.rear_torso is not None) and rig.facing * lateral < -.17 * target.torso)
    near, far = sorted(SIDES, key=lambda s: target.z[f"{s}_shoulder"] + target.z[f"{s}_hip"])

    def limb(side, chain, front=False):
        art_side = SIDES[1 - SIDES.index(side)] if mirror else side
        key = f"{art_side}_{chain[0]}"
        joints = np.array([target.xy[f"{side}_{joint}"] for joint in chain], dtype=np.float32)
        preset = np.array([.15, .114, .063] if chain == ARMS else [.207, .145, .066])
        # 素材截面决定粗细比例，混入解剖先验，限制遮挡处标注偏窄时的断缝。
        material = np.clip(rig.radii[key], preset * .55, preset * 1.40)
        widths = target.torso * (.55 * preset + .45 * material)
        texture = rig.textures[key][:, ::-1] if mirror else rig.textures[key]
        layer = None
        if key in rig.terminals:
            sprite, start, tip, unit = rig.terminals[key]
            end = joints[-1]
            length_scale = None
            scale = float(np.clip(target.torso / unit, .04, 6)) * (.85 if chain == LEGS else 1)
            contact_key = f"{side}_contact" if chain == LEGS else f"{side}_hand_contact"
            contact = target.xy.get(contact_key)
            if chain == ARMS:
                direction = target.xy.get(f"{side}_palm", end + joints[-1] - joints[-2]) - end
                fingertip = target.xy.get(f"{side}_fingertip")
                if fingertip is not None:
                    length = np.linalg.norm(fingertip - end)
                    if .07 * target.torso <= length <= .36 * target.torso:
                        direction = (fingertip - end) * .7 + direction * .3
                        length_scale = np.clip(length / max(np.linalg.norm(tip - start), 1), scale * .65, scale * 1.30)
                if contact is not None:
                    outward = np.sign(end[0] - target.midpoint("shoulder")[0])
                    spread = direction[0] if abs(direction[0]) >= .03 * target.torso else .12 * target.torso * outward
                    slope = abs(spread) * .45
                    direction = np.array([spread, np.clip(direction[1], -slope, slope)])
            else:
                toe = target.xy.get(f"{side}_toe")
                heel = target.xy.get(f"{side}_heel", end)
                grounded = f"{side}_contact" in target.xy
                default = np.array([-.17 if side == "right" else .17, .12]) * target.torso
                direction = toe - heel if toe is not None else default
                length = float(np.linalg.norm(toe - end)) if toe is not None else 0
                if toe is not None and .04 * target.torso <= length <= .45 * target.torso:
                    length_scale = float(np.clip(length / max(np.linalg.norm(tip - start), 1), scale * .65, scale * 1.45))
                    if abs(direction[1]) > abs(direction[0]) * 1.2:
                        # 脚尖朝镜头时二维连线可能近乎竖直。展宽脚掌，同时略下移保证仍贴近接触点。
                        lateral = direction[0] if abs(direction[0]) > .025 * target.torso else default[0]
                        direction = np.array([lateral, np.clip(direction[1], -abs(lateral), abs(lateral))])
                        end = end + [0, np.clip((toe[1] - end[1]) * .35, 0, .045 * target.torso)]
                    if grounded:
                        # 支撑脚的透视投影可以变短，但鞋掌不随关键点噪声竖起来。
                        stride = direction[0]
                        if abs(stride) < .045 * target.torso:
                            stride = default[0]
                        slope = abs(stride) * .58
                        direction = np.array([stride, np.clip(direction[1], -slope, slope)])
                else:
                    direction = default
            if np.linalg.norm(direction) < target.torso * .035:
                direction = joints[-1] - joints[-2] if chain == ARMS else down
            layer = _affine(sprite, start, tip, end, end + direction, scale, size,
                            mirror=mirror, length_scale=length_scale)
            if contact is not None:
                layer, shift = _lock_contact(layer, contact, target.torso)
                joints[-1] += shift
        _limb(canvas, joints, np.maximum(widths, 1.25), texture, fade_root=front)
        if layer is not None:
            _over(canvas, layer)

    # 用相对深度确定遮挡。腿在身体下方，伸到胸口前的手臂在躯干上方。
    for side in (far, near):
        limb(side, LEGS)
    forward = [side for side in (far, near)
               if side == near or target.z[f"{side}_wrist"] < target.z[f"{side}_shoulder"] - .035]
    for side in SIDES:
        if side not in forward:
            limb(side, ARMS)
    _over(canvas, _body_layer(rig, target, size, mirror, body_scale))
    for side in forward:
        limb(side, ARMS, front=True)
    attachment_points = [target.xy[f"{side}_{key}"] for side in SIDES for key in ("shoulder", "hip", "elbow", "knee")]
    soften_outline(canvas, float(np.clip(.46 + .0059 * target.torso, .57, 1.28)),
                    joints=attachment_points, extent=max(5., .15 * target.torso))
    contacts = [(target.xy[key], width) for side in SIDES
                for key, width in ((f"{side}_contact", 1.), (f"{side}_hand_contact", .6))
                if key in target.xy]
    if contacts:
        shadows = np.zeros_like(canvas)
        for point, width in contacts:
            paint_contact_shadow(shadows, point, target.torso * width)
        canvas += shadows * (1 - canvas[:, :, 3:4])
    canvas[:, :, :3] /= np.maximum(canvas[:, :, 3:4], 1e-6)
    return np.uint8(np.rint(canvas.clip(0, 1) * 255))
