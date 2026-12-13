"""将角色素材拆成可独立转动的部件，再投影到目标骨架。"""

from dataclasses import dataclass, replace
from itertools import pairwise

import cv2
import numpy as np

from .composite import (
    paint_contact_shadow,
    prefilter_sprite,
    soften_outline,
    warp_sprite,
)
from .lighting import ground_shadow, shade
from .skinning import limb_mesh, skin_limb
from .vision import Pose, facing_score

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
    fitted: bool = False
    panels: np.ndarray | None = None
    scene_light: bool = False
    steady_extremities: bool = False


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


def _strip_texture(rgba, lines, scale):
    """用人工截面的两侧端点展开袖口、护膝等有图案的肢体，避开邻近衣料。"""
    rows = np.asarray(lines, np.float32)
    if (rows.ndim != 2 or len(rows) < 2 or rows.shape[1] != 5 or not np.isfinite(rows).all()
            or rows[0, 0] != 0 or rows[-1, 0] != 2 or np.any(np.diff(rows[:, 0]) <= 0)):
        raise ValueError("纹理截面应按 0 至 2 递增，每项包括位置和两端的坐标。")
    t = np.linspace(0., 2., 257)
    edges = np.stack([np.interp(t, rows[:, 0], column) for column in rows[:, 1:].T], axis=1)
    start, end = np.split(edges, 2, axis=1)
    grid = start[:, None] + (end - start)[:, None] * np.linspace(0., 1., 81)[None, :, None]
    rgb = cv2.remap(rgba[:, :, :3], np.float32(grid * scale), None, cv2.INTER_LINEAR)
    return rgb.astype(np.float32) / 255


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
    if profile.get("scene_light"):
        # 背面的肩胛和腰部只有低频起伏，不复制肚皮或正面五官。
        axis = _unit(pose.midpoint("hip") - pose.midpoint("shoulder"))
        sx, sy = pose.midpoint("shoulder")
        x, y = (xx - sx) / pose.torso, (yy - sy) / pose.torso
        lateral, along = x * axis[1] - y * axis[0], x * axis[0] + y * axis[1]
        shoulders = np.exp(-((np.abs(lateral) - .23) / .22)**2 - ((along - .18) / .31)**2)
        waist = np.exp(-(lateral / .48)**2 - ((along - .90) / .30)**2)
        shade *= 1 + .065 * shoulders - .052 * waist
    rear[:, :, :3] = np.uint8(np.rint((cv2.resize(guess, (width, height)) * shade[:, :, None]).clip(0, 255)))
    return _premultiply(rear)


def _clean_plate(rgba, scale, regions, mask):
    """拆层时只在指定区域内用同层可见纹理补齐被遮挡部分。"""
    if not regions:
        return rgba
    erased = np.maximum.reduce([_polygon(mask.shape, np.array(p) * scale) for p in regions])
    valid = (mask > 200) & (erased == 0) & (rgba[:, :, 3] > 220)
    if not valid.any():
        raise ValueError("图层缺少可用于修补的纹理。")
    _, indices = cv2.distanceTransformWithLabels(np.uint8(~valid), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    estimate = rgba[valid, :3][indices - 1]
    result = rgba.copy()
    missing = (mask > 0) & (erased > 0)
    result[missing, :3] = cv2.GaussianBlur(estimate, (0, 0), 3.5)[missing]
    return result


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
        if profile.get("remove"):
            body = _restore_torso(rgba, mask, profile, scale)
    body[:, :, 3] = cv2.multiply(body[:, :, 3], cv2.GaussianBlur(mask, (5, 5), .9), scale=1 / 255)

    source_rgba = (_clean_plate(rgba, scale, profile.get("strip_cleanup"), rgba[:, :, 3])
                   if profile else rgba)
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
            lines = profile.get("strips", {}).get(key) if profile else None
            textures[key] = (_strip_texture(source_rgba, lines, scale) if lines is not None
                             else _texture(rgba, sections, max(2, round(pose.torso * .045))))
            radii[key] = sections[:, 2] / pose.torso
            terminal = _terminal(rgba, (start, tip, polygon), pose.torso)
            if terminal is not None:
                terminals[key] = terminal
    rear = _rear_surface(body, pose, profile, scale) if profile is not None and profile.get("rear_view") else None
    panels = None
    if profile and profile.get("back_panels"):
        masks = [_polygon((height, width), np.array(p) * scale) for p in profile["back_panels"]]
        panel_mask = np.maximum.reduce(masks)
        cloth = _clean_plate(rgba, scale, profile.get("panel_cleanup"), panel_mask)
        panels = _premultiply(cloth) * (panel_mask[:, :, None] / np.float32(255))
    return Rig(_premultiply(body), pose, textures, radii, terminals,
               0 if profile is None else profile.get("facing", 0), rear,
               fitted=bool(profile and profile.get("fitted")), panels=panels,
               scene_light=bool(profile and profile.get("scene_light")),
               steady_extremities=bool(profile and profile.get("steady_extremities")))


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


def _body_width(art, target, scale):
    spans = [np.linalg.norm(pose.xy["left_shoulder"] - pose.xy["right_shoulder"]) for pose in (art, target)]
    return float(np.clip(.55 + .45 * spans[1] / max(spans[0] * scale, 1), .71, 1.06))


def _joint_slope(target, part, down):
    """在躯干局部坐标中拟合肩线或髋线。侧身投影过短时减弱倾斜。"""
    span = (target.xy[f"left_{part}"] - target.xy[f"right_{part}"]) / max(target.torso, 1.)
    across = span @ _cross(down)
    slope = (span @ down) * across / (across**2 + .22**2)
    return float(np.clip(slope, -.35, .35))


def _body_layer(rig, target, size, mirror, scale):
    art = rig.pose
    src, dst = art.midpoint("shoulder"), target.midpoint("shoulder")
    source_down = _unit(art.midpoint("hip") - src)
    down = _unit(target.midpoint("hip") - dst)
    across = _cross(down) * (-1 if mirror else 1)
    shape_scale = _body_width(art, target, scale)
    basis = np.column_stack((source_down, _cross(source_down)))
    transform = np.column_stack((down, across)) @ basis.T * scale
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
    # 从上胸到下颌逐渐交给头部，限制侧移和挤压，肩线不再出现尖角。
    along = (sx - src[0]) * source_down[0] + (sy - src[1]) * source_down[1]
    lateral = (sx - src[0]) * basis[0, 1] + (sy - src[1]) * basis[1, 1]
    unit = art.torso
    neck = float(np.clip(-np.dot(art.xy["nose"] - src, source_down), .26 * unit, .65 * unit))
    axial_shift = float(np.clip(np.dot(shift, source_down), -.22 * neck, .22 * neck))
    side_shift = float(np.clip(np.dot(shift, basis[:, 1]), -.38 * neck, .38 * neck))
    weight = _smooth_step((.17 * unit - along) / (.17 * unit + .93 * neck - axial_shift))
    body_width = shape_scale + (1. - shape_scale) * weight
    lateral_shift = (lateral - side_shift * weight) / body_width - lateral
    # 肩与髋可以反向倾斜。颈部以上保留脸部轮廓，不把倾斜传到五官。
    roll = .63 * _joint_slope(target, "shoulder", down)
    hip_roll = .45 * _joint_slope(target, "hip", down)
    tilt = roll + (hip_roll - roll) * _smooth_step(along / unit)
    correction = axial_shift * weight + lateral * (1 - weight) * tilt * (-1 if mirror else 1)
    map_x = sx - source_down[0] * correction + basis[0, 1] * lateral_shift
    map_y = sy - source_down[1] * correction + basis[1, 1] * lateral_shift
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


def _limb(canvas, joints, widths, texture, *, fade_root=False, calf=False):
    """网格即将折叠时，在同一底图上分别渲染，按投影压缩程度平滑切换。"""
    mesh = limb_mesh(joints, widths, calf)
    if mesh is not None:
        if mesh.weight < 1:
            pad = 2 * max(widths) + 3
            x, y = np.maximum(np.floor(joints.min(axis=0) - pad), 0).astype(int)
            right, bottom = np.minimum(np.ceil(joints.max(axis=0) + pad), canvas.shape[1::-1]).astype(int)
            if right <= x or bottom <= y:
                return
            patch = canvas[y:bottom, x:right]
            fallback = patch.copy()
            _distance_limb(fallback, joints - np.array([x, y], np.float32), widths, texture, fade_root, calf)
        if skin_limb(canvas, mesh, widths, texture, calf=calf, fade_root=fade_root):
            if mesh.weight < 1:
                cv2.addWeighted(patch, mesh.weight, fallback, 1 - mesh.weight, 0, dst=patch)
            return
    _distance_limb(canvas, joints, widths, texture, fade_root, calf)


def _distance_limb(canvas, joints, widths, texture, fade_root, calf):
    """两段骨骼的距离场并集，适合远景、重叠和极短的投影。"""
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
        if calf and index == 1:
            # 小腿在靠膝侧有肌腹，宽度在踝部才回到素材的接头宽度。
            w += widths[index] * .16 * (27 / 4) * t * (1 - t) ** 2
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


def _over_raised_limb(canvas, layer, torso):
    """前臂和抬腿挡住身体时，在已有表面投下柔和的遮挡阴影。"""
    x, y, w, h = cv2.boundingRect(np.uint8(layer[:, :, 3] > 0))
    if not w or not h:
        return
    sigma = float(np.clip(.043 * torso, .8, 7.))
    pad, offset = int(np.ceil(4 * sigma)), max(1, round(.7 * sigma))
    region = np.s_[max(y - pad, 0):y + h + pad, max(x - pad, 0):x + w + pad]
    front, base = layer[region], canvas[region]
    shadow = cv2.GaussianBlur(front[:, :, 3], (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
    base[offset:, :, :3] *= 1 - .27 * shadow[:-offset, :, None]
    _over(base, front)


def _folded_across_body(target, side, down):
    other = "right" if side == "left" else "left"
    if f"{side}_contact" in target.xy or f"{other}_contact" not in target.xy or target.inverted:
        return False
    hip, knee, ankle = (target.xy[f"{side}_{joint}"] for joint in LEGS)
    partner = target.xy[f"{other}_hip"]
    across = _unit(partner - hip)
    return (
        np.dot(knee - hip, down) > .20 * target.torso
        and np.dot(knee - ankle, down) > .28 * target.torso
        and np.dot(ankle - hip, across) > .57 * np.linalg.norm(partner - hip)
        and np.dot(ankle - target.midpoint("hip"), down) < .49 * target.torso
    )


def _terminal_direction(toe, heel, ankle, scale, stance, default, heading=None):
    direction = toe - heel
    if stance:
        # 朝镜头的鞋不能直接把侧面贴图竖起来。压短鞋尖、加宽鞋面，
        # 由脚踝和鞋跟共同决定水平分量，近正面时保留双脚自然外展。
        stride = .65 * direction[0] + .35 * (toe[0] - ankle[0])
        if heading is not None:
            stride = heading * scale
        front = _smooth_step(1 - abs(stride) / max(.16 * scale, 1.))
        if heading is None and abs(stride) < .045 * scale:
            stride = default[0]
        span = max(abs(stride), .09 * scale)
        slope = .44 + .31 * front
        pitch = np.clip(.65 * direction[1] + .35 * (toe[1] - ankle[1]), -.24 * span, slope * span)
        return np.array([np.copysign(span, stride), pitch]), 1. - .36 * front
    else:
        # 悬空鞋的方向优先从踝到脚尖，避免近重合或误定位的脚跟翻转鞋面。
        direction = .4 * direction + .6 * (toe - ankle)
    return direction, 1.


def render_rig(rig: Rig, target: Pose, size: tuple[int, int], *, light=None) -> np.ndarray:
    """只在关节附近构造变形网格，按原坐标返回完整透明图层。"""
    width, height = size
    points = np.array(list(target.xy.values()))
    pad = max(12, int(np.ceil(target.torso * .9)) + 6)
    x0, y0 = np.maximum(0, np.floor(points.min(axis=0)).astype(int) - pad)
    x1, y1 = np.minimum(size, np.ceil(points.max(axis=0)).astype(int) + pad + 1)
    if x1 <= x0 or y1 <= y0 or (x1 - x0) * (y1 - y0) >= .8 * width * height:
        return _render_layer(rig, target, size, light=light)
    origin = np.array([x0, y0])
    local = replace(target, xy={name: point - origin for name, point in target.xy.items()})
    layer = _render_layer(rig, local, (x1 - x0, y1 - y0), light=light)
    # 对夸张比例的素材，若轮廓或阴影接近内部裁剪边界，退回整图渲染。
    alpha = layer[:, :, 3]
    if ((x0 and alpha[:, :4].any()) or (x1 < width and alpha[:, -4:].any())
            or (y0 and alpha[:4].any()) or (y1 < height and alpha[-4:].any())):
        return _render_layer(rig, target, size, light=light)
    canvas = np.zeros((height, width, 4), np.uint8)
    canvas[y0:y1, x0:x1] = layer
    return canvas


def _render_layer(rig: Rig, target: Pose, size: tuple[int, int], *, light=None) -> np.ndarray:
    body_scale = float(np.clip(target.torso / rig.pose.torso, .04, 6))
    canvas = np.zeros((size[1], size[0], 4), np.float32)
    down = _unit(target.midpoint("hip") - target.midpoint("shoulder"))
    direction = target.facing_hint if target.facing_hint is not None else facing_score(target)
    mirror = bool(not (target.back_facing and rig.rear_torso is not None) and rig.facing * direction < -.09)
    near, far = sorted(SIDES, key=lambda s: target.z[f"{s}_shoulder"] + target.z[f"{s}_hip"])

    width_scale = _body_width(rig.pose, target, body_scale)
    if rig.panels is not None:
        # 后摆固定在腰部，垂向部分受重力影响，先于双腿绘制。
        hip = target.midpoint("hip")
        fall = _unit(.85 * down + np.array([0., .15]))
        panel_width = body_scale * width_scale * .92
        _over(canvas, _affine(rig.panels, rig.pose.midpoint("shoulder"), rig.pose.midpoint("hip"),
                              hip - target.torso * fall, hip, panel_width, size, mirror=mirror))

    palm_tips = [target.xy.get(f"{side}_fingertip") for side in SIDES]
    palms = [target.xy.get(f"{side}_palm") for side in SIDES]
    wrists = [target.xy[f"{side}_wrist"] for side in SIDES]
    hands_together = (
        all(point is not None for point in (*palm_tips, *palms))
        and np.linalg.norm(palm_tips[0] - palm_tips[1]) < .10 * target.torso
        and np.linalg.norm(palms[0] - palms[1]) < .19 * target.torso
        and np.linalg.norm(wrists[0] - wrists[1]) < .42 * target.torso
        and np.dot(*[_unit(tip - wrist) for tip, wrist in zip(palm_tips, wrists, strict=True)]) > .6
    )

    open_hand = None
    if hands_together:
        # 两掌用同一展开素材互相镜像，手指指向照片里两只手的共同接触点。
        hands = [key for key in ("left_shoulder", "right_shoulder") if key in rig.terminals]
        if len(hands) == 2:
            open_hand = max(hands, key=lambda part: np.linalg.norm(
                rig.terminals[part][2] - rig.terminals[part][1]))
    raised = [side for side in (far, near) if target.has_legs and _folded_across_body(target, side, down)]

    def limb(side, chain, front=False):
        art_side = SIDES[1 - SIDES.index(side)] if mirror else side
        key = f"{art_side}_{chain[0]}"
        joints = np.array([target.xy[f"{side}_{joint}"] for joint in chain], dtype=np.float32)
        preset = np.array([.158, .122, .079] if chain == ARMS else [.224, .16, .091])
        # 素材截面决定粗细比例，混入解剖先验，限制遮挡处标注偏窄时的断缝。
        material = np.clip(rig.radii[key], preset * .55, preset * 1.40)
        widths = target.torso * (.55 * preset + .45 * material)
        if rig.fitted:
            # 窄身服装的肩、髋应连到躯干轮廓内，不能直接取真人的肩宽。
            axis = _cross(down)
            mid = target.midpoint(chain[0])
            offset = joints[0] - mid
            limit = (.265 if chain == ARMS else .17) * target.torso * width_scale
            joints[0] = (mid + axis * np.clip(offset @ axis, -limit, limit)
                         + down * np.clip(offset @ down, -.06 * target.torso, .06 * target.torso))
            widths = target.torso * (.24 * preset + .76 * material)
        texture = rig.textures[key][:, ::-1] if mirror else rig.textures[key]
        layer = None
        terminal_key = open_hand if chain == ARMS and open_hand is not None else key
        terminal_mirror = mirror ^ (terminal_key != key)
        if terminal_key in rig.terminals:
            sprite, start, tip, unit = rig.terminals[terminal_key]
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
                # 快速挥手时，模糊或出画的指尖偶尔会落到前臂后面。
                forearm = end - joints[-2]
                if contact is None and np.dot(_unit(direction), _unit(forearm)) < -.32:
                    direction = forearm
                    length_scale = None
                if rig.steady_extremities and contact is None and open_hand is None:
                    # 指尖模糊、掌心与腕点几乎重合时柔和地接回前臂方向。
                    confidence = _smooth_step((np.linalg.norm(direction) / target.torso - .035) / .065)
                    direction = _unit(forearm) * (1 - confidence) + _unit(direction) * confidence
                    direction *= target.torso * .15
                if open_hand is not None:
                    direction = np.mean(palm_tips, axis=0) - end
                    length_scale = np.clip(np.linalg.norm(direction) / max(np.linalg.norm(tip - start), 1),
                                           scale * .65, scale * 1.48)
                    scale *= .77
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
                    direction, foreshortening = _terminal_direction(
                        toe, heel, end, target.torso, grounded, default,
                        target.foot_heading[SIDES.index(side)] if rig.steady_extremities else None)
                    if grounded:
                        length_scale = max(.84 * scale, length_scale) * foreshortening
                        scale *= 1. + .48 * (1. - foreshortening)
                        # 脚尖横跨身体时，保持鞋底朝下，避免连着脚跟一起翻转。
                        if abs(tip[0] - start[0]) > .08 * unit:
                            terminal_mirror = bool((tip[0] - start[0]) * direction[0] < 0)
                    if side in raised:
                        # 屈膝交叉时脚掌略向脚尖延伸，读得出脚贴在另一侧大腿上。
                        direction = toe - end
                        length_scale = max(length_scale, scale * .97)
                else:
                    direction = default
                if grounded and rig.fitted:
                    # 正面靴子有较高的鞋面，只随脚尖有限地偏转。
                    sign = np.sign(direction[0]) or np.sign(default[0])
                    terminal_mirror = bool((tip[0] - start[0]) * sign < 0)
                    stride = np.clip(abs(direction[0]) / target.torso, .10, .23)
                    direction = target.torso * np.array([sign * stride, .21])
                    scale = body_scale
                    length_scale = scale * .88
            if np.linalg.norm(direction) < target.torso * .035:
                direction = joints[-1] - joints[-2] if chain == ARMS else down
            layer = _affine(sprite, start, tip, end, end + direction, scale, size,
                            mirror=terminal_mirror, length_scale=length_scale)
            if contact is not None:
                layer, shift = _lock_contact(layer, contact, target.torso)
                joints[-1] += shift
        surface = np.zeros_like(canvas) if front else canvas
        _limb(surface, joints, np.maximum(widths, 1.25), texture, fade_root=front and not rig.fitted, calf=chain == LEGS)
        if layer is not None:
            _over(surface, layer)
        if front:
            _over_raised_limb(canvas, surface, target.torso)

    # 抬脚贴到另一侧大腿时，弯腿和脚应遮住腹部下缘及支撑腿。
    leg_order = sorted((far, near), key=lambda side: target.z.get(f"{side}_knee", 0.), reverse=True)
    for side in leg_order:
        if target.has_legs and side not in raised:
            limb(side, LEGS)
    forward = [side for side in (far, near)
               if hands_together or side == near or target.z[f"{side}_wrist"] < target.z[f"{side}_shoulder"] - .035]
    for side in SIDES:
        if side not in forward:
            limb(side, ARMS)
    _over(canvas, _body_layer(rig, target, size, mirror, body_scale))
    for side in raised:
        limb(side, LEGS, front=True)
    for side in forward:
        limb(side, ARMS, front=True)
    attachment_points = [target.xy[name] for side in SIDES for joint in ("shoulder", "hip", "elbow", "knee")
                         if (name := f"{side}_{joint}") in target.xy]
    soften_outline(canvas, float(np.clip(.46 + .0059 * target.torso, .57, 1.28)),
                    joints=attachment_points, extent=max(5., .15 * target.torso))
    contacts = [(target.xy[key], width) for side in SIDES
                for key, width in ((f"{side}_contact", 1.), (f"{side}_hand_contact", .6))
                if key in target.xy]
    if light is not None:
        shade(canvas, target.torso, light)
        ground_shadow(canvas, contacts, target.torso, light)
    elif contacts:
        shadows = np.zeros_like(canvas)
        for point, width in contacts:
            paint_contact_shadow(shadows, point, target.torso * width)
        canvas += shadows * (1 - canvas[:, :, 3:4])
    canvas[:, :, :3] /= np.maximum(canvas[:, :, 3:4], 1e-6)
    return np.uint8(np.rint(canvas.clip(0, 1) * 255))
