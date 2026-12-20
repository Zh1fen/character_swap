"""对视频逐帧替换人物，按相邻画面稳定角色姿态和背景。"""

import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import chain, islice
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from . import naiwa3d
from .composite import render_swap
from .inpainting import inpaint_background
from .lighting import LightMeter
from .people import _foot_contacts, video_people
from .softbody import simulate
from .video_cache import VideoAnalysisCache
from .vision import facing_score, segmentation_backend
from .workbench import role_renderer


def decode(path, start, duration, fps=None, crop=None, *, long_side=720):
    capture = cv2.VideoCapture(str(path))
    try:
        src_fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(src_fps) or src_fps <= 0:
            raise ValueError(f"无法读取视频 {path}。")
        first = round(start * src_fps)
        # 工作台按解码顺序读到 EOF。只有离线对照脚本会显式指定采样帧率。
        total = max(1, round(duration * (fps or src_fps))) if duration is not None else None
        if first:
            capture.set(cv2.CAP_PROP_POS_FRAMES, first)
        index = first - 1
        frame_index = 0
        while total is None or frame_index < total:
            frame_number = first + frame_index if fps is None else round((start + frame_index / fps) * src_fps)
            frame_index += 1
            while index < frame_number:
                ok, frame = capture.read()
                if not ok:
                    return
                index += 1
            view = frame
            if crop is not None:
                x, y, width, height = crop
                if x + width > frame.shape[1] or y + height > frame.shape[0]:
                    raise ValueError("裁剪区域超出了视频画面。")
                view = frame[y:y + height, x:x + width]
            height, width = view.shape[:2]
            scale = min(1., long_side / max(height, width))
            size = (max(2, int(width * scale) // 2 * 2), max(2, int(height * scale) // 2 * 2))
            if size != (width, height):
                view = cv2.resize(view, size, interpolation=cv2.INTER_AREA)
            yield cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
    finally:
        capture.release()


def _window(index, count, radius):
    return np.arange(index - radius, index + radius + 1).clip(0, count - 1)


def _consistent_sides(poses):
    """用整段的连接长度和关键点位移，修正转身时左右肢体短暂互换。"""
    sides = ("left", "right")
    for root, joints, details in (
        ("shoulder", ("elbow", "wrist"), ("palm", "fingertip")),
        ("hip", ("knee", "ankle"), ("heel", "toe")),
    ):
        axes = np.array([[[pose.xy[f"{side}_{joint}"] for joint in joints]
                          for side in sides] for pose in poses])
        candidates = np.stack((axes, axes[:, ::-1]), axis=1)
        roots = np.array([[pose.xy[f"{side}_{root}"] for side in sides] for pose in poses])
        torso = np.array([pose.torso for pose in poses])
        length = np.linalg.norm(candidates[:, :, :, 0] - roots[:, None], axis=3) / torso[:, None, None]
        penalty = np.sum(np.maximum(length - .93, 0) ** 2, axis=2) + np.array([0., .032])
        choices = np.zeros((len(poses), 2), dtype=int)
        cost = penalty[0]
        for index in range(1, len(poses)):
            delta = (candidates[index, None] - candidates[index - 1, :, None]) / torso[index]
            move = np.linalg.norm(delta, axis=-1).mean(axis=(2, 3))
            total = cost[:, None] + move + np.array([[0., .06], [.06, 0.]])
            choices[index] = np.argmin(total, axis=0)
            cost = total[choices[index], np.arange(2)] + penalty[index]
        state = int(np.argmin(cost))
        for index in range(len(poses) - 1, -1, -1):
            if state:
                pose = poses[index]
                xy, z = pose.xy.copy(), pose.z.copy()
                for side, other in (sides, sides[::-1]):
                    for joint in (*joints, *details):
                        key, source = f"{side}_{joint}", f"{other}_{joint}"
                        xy.pop(key, None)
                        if source in pose.xy:
                            xy[key] = pose.xy[source]
                        if source in pose.z:
                            z[key] = pose.z[source]
                poses[index] = replace(pose, xy=xy, z=z)
            state = choices[index, state]
    return poses


def _smooth_yaw(poses):
    """在连续角度上平滑，背向跨越正负 π 时避免绕回正面。"""
    angles = np.clip([1.8 * facing_score(p) for p in poses], -1., 1.)
    rear = np.array([p.back_facing for p in poses])
    angles = np.unwrap(np.where(rear, np.pi - angles, angles))
    window = np.pad(angles, 3, mode="edge")
    return np.convolve(window, np.array([1, 3, 6, 8, 6, 3, 1]) / 28, mode="valid")


def _directions(poses):
    """多数帧支持转头才切换素材，避免朝向在阈值两侧反复翻转。"""
    scores = np.array([facing_score(pose) for pose in poses])
    initial = float(np.median(scores[:5]))
    direction = int(np.sign(initial)) if abs(initial) > .075 else 0
    directions = []
    for index, pose in enumerate(poses):
        score = float(np.median(scores[_window(index, len(poses), 2)]))
        if pose.facing_hint is not None:
            direction = pose.facing_hint
        elif score * scores[index] > 0 and abs(score) >= (.15 if direction else .09):
            direction = int(np.sign(score))
        directions.append(direction)
    return directions


def _repair_edge_wrists(poses, shape):
    """手腕在画面边缘突然缩到肘部时，只在前后都有外伸证据的短间隔内修复。"""
    height, width = shape
    result = list(poses)
    for side in ("left", "right"):
        wrist, elbow = f"{side}_wrist", f"{side}_elbow"
        last = None
        for i, pose in enumerate(poses):
            if np.linalg.norm(pose.xy[wrist] - pose.xy[elbow]) < .18 * pose.torso:
                continue
            start, last = last, i
            if start is None or not 2 <= i - start <= 4:
                continue
            a, b = poses[start], pose
            for j in range(start + 1, i):
                current = result[j]
                t = (j - start) / (i - start)
                point = (1 - t) * a.xy[wrist] + t * b.xy[wrist]
                x, y = point
                unit = current.torso
                if min(x, width - x, y, height - y) > .19 * unit:
                    continue
                # 边界法向上，两侧帧和插值位置都必须在肘部外侧。
                axis = int(min(x, width - x) > min(y, height - y))
                sign = -1 if point[axis] < (width, height)[axis] / 2 else 1
                if any((p.xy[wrist] - p.xy[elbow])[axis] * sign < .10 * unit for p in (a, b)):
                    continue
                length = np.linalg.norm(point - current.xy[elbow])
                if not .22 * unit < length < .72 * unit:
                    continue
                xy = current.xy.copy()
                xy[wrist] = point
                for hand in ("palm", "fingertip"):
                    xy.pop(f"{side}_{hand}", None)
                result[j] = replace(current, xy=xy)
    return result


def _cover_edge_hands(mask, pose):
    """画外手掌难以分割，只在靠近边缘且手臂伸出的地方扩充修补区。"""
    height, width = mask.shape
    unit = pose.torso
    for side in ("left", "right"):
        wrist, elbow = (pose.xy[f"{side}_{name}"] for name in ("wrist", "elbow"))
        x, y = wrist
        axis = int(min(x, width - x) > min(y, height - y))
        if min(x, width - x, y, height - y) > .25 * unit:
            continue
        sign = -1 if wrist[axis] < (width, height)[axis] / 2 else 1
        delta = wrist - elbow
        length = np.linalg.norm(delta)
        if length < .17 * unit or delta[axis] * sign < .08 * unit:
            continue
        end = wrist + delta * (.21 * unit / length)
        cv2.line(mask, tuple(np.rint(elbow).astype(int)), tuple(np.rint(end).astype(int)), 1,
                 max(3, round(.16 * unit)))


def _bridge_pose_gaps(analyses):
    """仅在单人连续镜头内，用前后可靠的骨架补一至两帧空缺。"""
    result = [list(group) for group in analyses]
    last = None
    for index, group in enumerate(analyses):
        if len(group) != 1:
            last = None
            continue
        if group[0].pose is None:
            continue
        if not group[0].pose.has_legs:
            last = None
            continue
        start, last = last, index
        if start is None or not 2 <= index - start <= 3:
            continue
        a, b = analyses[start][0].pose, group[0].pose
        if a.back_facing != b.back_facing or abs(a.torso - b.torso) > .3 * a.torso:
            continue
        names = [k for k in a.xy if k in b.xy and not k.endswith("_contact")]
        if max(np.linalg.norm(a.xy[k] - b.xy[k]) for k in names) > .95 * a.torso:
            continue
        for j in range(start + 1, index):
            person = analyses[j][0]
            t = (j - start) / (index - start)
            xy = {name: (1 - t) * a.xy[name] + t * b.xy[name] for name in names}
            # 预测的躯干中心必须在本帧真实掩码内，避免补到另一个人身上。
            x, y = np.rint(np.mean([xy[k] for k in ("left_shoulder", "right_shoulder",
                                                     "left_hip", "right_hip")], axis=0)).astype(int)
            h, w = person.mask.shape
            if 0 <= x < w and 0 <= y < h and person.mask[y, x]:
                z = {name: (1 - t) * v + t * b.z.get(name, v) for name, v in a.z.items()}
                result[j][0] = replace(person, pose=replace(a, xy=xy, z=z))
    return result


def _stabilize(poses):
    # 用中值抑制单帧跳点，再做短窗口加权。长窗口会把高抬手和落地的动作抹平。
    poses = _consistent_sides(list(poses))
    count = len(poses)
    torso = np.array([pose.torso for pose in poses])
    points = [{} for _ in poses]
    frames = np.arange(count)
    names = set.union(*(set(pose.xy) for pose in poses))
    # 末端关节用相对于腕、踝的偏移平滑。手指短暂丢失时，不把手掌钉在旧的屏幕位置。
    parents = {f"{side}_{detail}": f"{side}_{joint}" for side in ("left", "right")
               for detail, joint in (("palm", "wrist"), ("fingertip", "wrist"), ("toe", "ankle"), ("heel", "ankle"))}
    for name in sorted(names, key=lambda key: (key in parents, key)):
        if name.endswith("_contact"):
            continue
        parent = parents.get(name)
        valid = np.array([index for index, pose in enumerate(poses) if name in pose.xy])
        coordinates = np.array([poses[index].xy[name] for index in valid])
        if parent is not None:
            coordinates = coordinates - np.array([poses[index].xy[parent] for index in valid])
            reliable = np.linalg.norm(coordinates, axis=1) <= (.4 if parent.endswith("wrist") else .52) * torso[valid]
            if not reliable.any():
                continue
            valid, coordinates = valid[reliable], coordinates[reliable]
        filled = np.array([np.interp(frames, valid, axis) for axis in coordinates.T]).T
        median = np.array([np.median(filled[_window(index, count, 2)], axis=0) for index in frames])
        relative_error = np.linalg.norm(median - filled, axis=1) / torso
        corrected = np.where(relative_error[:, None] > .20, median, filled)
        for index in frames:
            if (parent is not None or name not in poses[index].xy) and np.min(np.abs(valid - index)) > 2:
                continue
            point = np.average(corrected[_window(index, count, 1)], axis=0, weights=[1, 2, 1])
            if parent is not None:
                point += points[index][parent]
            points[index][name] = point
    rear = np.array([pose.back_facing for pose in poses], dtype=float)
    keys = tuple(poses[0].z)
    result, weights = [], []
    for index, pose in enumerate(poses):
        near = _window(index, count, 2)
        depth_window = np.array([[poses[j].z.get(name, 0.) for name in keys] for j in near])
        result.append(replace(pose, xy=points[index], z=dict(zip(keys, np.median(depth_window, axis=0), strict=True))))
        weights.append(float(np.average(rear[near], weights=[1, 2, 4, 2, 1])))
    return result, weights


def _background(frames, masks):
    # 固定机位下，人物移开后的真实像素可用于重建这个位置的背景。
    clean = np.empty(frames[0].shape, np.uint8)
    observed = np.count_nonzero(~masks, axis=0)
    missing = np.uint8(observed < 2)
    # 分块限制临时浮点数组的大小。用上四分位数减弱地板移动反光的残影。
    for begin in range(0, clean.shape[0], 16):
        end = begin + 16
        band = np.stack([frame[begin:end] for frame in frames]).astype(np.uint16)
        band[masks[:, begin:end]] = 256
        band.sort(axis=0)
        ranks = np.maximum(0, ((observed[begin:end] - 1) * .75).astype(int))
        pixels = np.take_along_axis(band, ranks[None, :, :, None], axis=0)[0]
        clean[begin:end] = np.uint8(pixels.clip(0, 255))
    return cv2.inpaint(clean, missing, 5, cv2.INPAINT_TELEA)


def _recover_motion_edges(rgb, mask, background, torso):
    """固定镜头中，用背景差异找回与人物相连的运动模糊边缘。"""
    difference = np.max(cv2.absdiff(rgb, background), axis=2)
    reach = max(4, round(.64 * torso))
    distance = cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
    candidate = np.uint8(mask.astype(bool) | ((difference > 14) & (distance <= reach)))
    bridge = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    _, labels = cv2.connectedComponents(bridge | candidate)
    owned = np.unique(labels[mask.astype(bool)])
    return np.uint8(np.isin(labels, owned))


def encode(path, frames, fps, ffmpeg):
    first = next(frames)
    height, width = first.shape[:2]
    command = [
        ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", f"{width}x{height}", "-framerate", str(fps), "-i", "-",
        "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        try:
            for frame in chain([first], frames):
                encoder.stdin.write(frame.tobytes())
        finally:
            encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("FFmpeg 导出视频失败。")


BATCH_FRAMES = 24
TRACK_CONTEXT = 3


def _foot_headings(poses):
    """稳定接地时鞋头朝向。只在同一只脚连续可见的区间内取中值。"""
    headings = [[None, None] for _ in poses]
    for slot, side in enumerate(("left", "right")):
        key = f"{side}_contact"
        names = [f"{side}_{k}" for k in ("toe", "heel", "ankle")]
        values = np.full(len(poses), np.nan)
        for i, p in enumerate(poses):
            if key in p.xy and all(k in p.xy for k in names):
                toe, heel, ankle = (p.xy[k] for k in names)
                if .04 * p.torso <= np.linalg.norm(toe - ankle) <= .45 * p.torso:
                    values[i] = (toe[0] - .65 * heel[0] - .35 * ankle[0]) / p.torso
        outward = 1 if side == "left" else -1
        boundaries = np.flatnonzero(np.diff(np.r_[False, np.isfinite(values), False]))
        for start, end in boundaries.reshape(-1, 2):
            if end - start < 3:
                continue
            segment = values[start:end]
            previous = poses[start].foot_heading[slot]
            sign = np.sign(previous) if previous else outward
            for i in range(start, end):
                local = segment[_window(i - start, len(segment), 2)]
                projected = float(np.median(local))
                # 向内翻需要较强的证据。投影很短时沿用上一帧的方向。
                if projected * outward <= -.13 and values[i] * outward < -.035:
                    sign = -outward
                elif projected * outward > -.035 and values[i] * outward > -.13:
                    sign = outward
                headings[i][slot] = sign * max(.001, abs(projected))
    return [tuple(pair) for pair in headings]


def _steady_contacts(poses):
    """在同一人物连续着地的短窗口内抑制鞋底抖动，保留跨步和离地。"""
    result = list(poses)
    for side in ("left", "right"):
        contact, ankle = f"{side}_contact", f"{side}_ankle"
        for i in range(1, len(poses) - 1):
            pose = poses[i]
            near = poses[i - 1:i + 2]
            if any(contact not in p.xy or ankle not in p.xy or p.inverted for p in near):
                continue
            unit = max(1., pose.torso)
            steps = np.array([p.xy[ankle] for p in near])
            speed = np.linalg.norm(np.diff(steps, axis=0), axis=1).max() / unit
            if speed >= .065:
                continue
            points = np.array([p.xy[contact] for p in near])
            if np.linalg.norm(points[2] - points[0]) > .095 * unit:
                continue
            center = (points[0] + points[2]) * .5
            shift = np.clip(center - points[1], -.06 * unit, .06 * unit)
            gain = .65 * min(1., (.065 - speed) / .04)
            result[i] = replace(result[i], xy={**result[i].xy, contact: points[1] + gain * shift})
    return result


def _stabilize_frames(analyses, *, soft_fps=None):
    """在短窗口内用掩码或检测框的重合度关联人物，遮挡时跳过不完整骨架。"""
    analyses = _bridge_pose_gaps(analyses)
    tracks = []
    for index, people in enumerate(analyses):
        matches = []
        for track_index, track in enumerate(tracks):
            previous_index, _, previous = track[-1]
            if previous_index != index - 1:
                continue
            x0, y0, x1, y1 = previous.box
            for person_index, person in enumerate(people):
                if not person.pose or not person.pose.has_legs:
                    continue
                a0, b0, a1, b1 = person.box
                overlap = max(0, min(x1, a1) - max(x0, a0)) * max(0, min(y1, b1) - max(y0, b0))
                total = (x1 - x0) * (y1 - y0) + (a1 - a0) * (b1 - b0) - overlap
                if overlap > .22 * total:
                    masks_overlap = np.count_nonzero(previous.mask & person.mask)
                    score = overlap / total + masks_overlap / max(1, min(previous.mask.sum(), person.mask.sum()))
                    matches.append((score, track_index, person_index))
        used_people, used_tracks = set(), set()
        for _, track_index, person_index in sorted(matches, reverse=True):
            if person_index in used_people or track_index in used_tracks:
                continue
            tracks[track_index].append((index, person_index, people[person_index]))
            used_people.add(person_index)
            used_tracks.add(track_index)
        for person_index, person in enumerate(people):
            if person_index not in used_people and person.pose and person.pose.has_legs:
                tracks.append([(index, person_index, person)])

    smoothed = [list(people) for people in analyses]
    for track in tracks:
        if len(track) < 3:
            continue
        raw = [person.pose for _, _, person in track]
        if all(len(analyses[index]) == 1 for index, _, _ in track):
            raw = _repair_edge_wrists(raw, track[0][2].mask.shape)
        poses, rear = _stabilize(raw)
        grounded = [
            _foot_contacts(replace(pose, back_facing=facing >= .5, facing_hint=hint), person.mask)
            for (_, _, person), pose, facing, hint in zip(track, poses, rear, _directions(poses), strict=True)
        ]
        headings = _foot_headings(grounded)
        springs = simulate(grounded, soft_fps) if soft_fps else [None] * len(track)
        for (index, person_index, person), pose, feet, angle, spring in zip(
            track, _steady_contacts(grounded), headings, _smooth_yaw(grounded), springs, strict=True
        ):
            target = replace(pose, foot_heading=feet, yaw_radians=float(angle), spring=spring)
            smoothed[index][person_index] = replace(person, pose=target)
    return smoothed


def _shots(frames):
    """在硬切换处分段。每批留几帧重叠，保证分批处理时的关节连续。"""
    batch = []
    previous = None
    skip = 0
    for index, frame in enumerate(frames):
        reduced = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
        cut = previous is not None and np.mean(cv2.absdiff(reduced, previous)) > 42
        if cut and batch:
            yield batch, skip, len(batch)
            batch, skip = [], 0
        batch.append((index, frame))
        previous = reduced
        if len(batch) == BATCH_FRAMES + skip + TRACK_CONTEXT:
            end = len(batch) - TRACK_CONTEXT
            yield batch, skip, end
            batch = batch[end - TRACK_CONTEXT:]
            skip = TRACK_CONTEXT
    if len(batch) > skip:
        yield batch, skip, len(batch)


def _steady_camera(frames, masks):
    """以人物轮廓之外的像素判断相邻帧是否可共享背景。"""
    if len(frames) < 3:
        return False
    shape = (120, 68)
    sample = np.linspace(0, len(frames) - 1, min(5, len(frames)), dtype=int)
    small = [cv2.resize(frames[index], shape, interpolation=cv2.INTER_AREA) for index in sample]
    clean = [cv2.resize(masks[index], shape, interpolation=cv2.INTER_AREA) == 0 for index in sample]
    for image, available in zip(small[1:], clean[1:], strict=True):
        shared = clean[0] & available
        if shared.sum() < shared.size * .18 or np.quantile(cv2.absdiff(image, small[0])[shared], .80) > 18:
            return False
    return True


def _merge_audio(ffmpeg, original, silent, destination, *, start):
    # 人物替换不会改变时间轴。按同一起始时间截取音轨，输出网页可播放的 MP4。
    result = subprocess.run(
        [ffmpeg, "-v", "error", "-y", "-i", str(silent), "-ss", str(start), "-i", str(original),
         "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy", "-af", "apad", "-c:a", "aac",
         "-shortest", "-movflags", "+faststart", str(destination)],
        capture_output=True, check=False,
    )
    if result.returncode:
        raise RuntimeError("视频或音轨导出失败。")


def _analyze_frames(frames, device, backend, cache):
    if cache is None:
        for group in video_people(frames, device, backend):
            yield group, False
        return

    keys = [cache.key(frame, device, backend) for frame in frames]
    cached = [cache.get(key) for key in keys]
    missing = [frame for frame, group in zip(frames, cached, strict=True) if group is None]
    fresh = video_people(missing, device, backend)
    for key, group in zip(keys, cached, strict=True):
        if group is not None:
            yield group, True
        else:
            group = next(fresh)
            cache.put(key, group)
            yield group, False


def _render_frames(items, renderer_for, meter):
    """角色变形在 CPU 上并行执行。最多保留三帧图层，严格按输入顺序合成。"""
    def submit():
        for frame, group, mask in items:
            # 在提交线程惰性加载一次素材，各线程只读已构建的角色。
            future = None
            if group:
                draw = renderer_for(group)
                # 提交前按顺序测光，各线程只读取自己的照明参数。
                light = meter.sample(frame, mask) if draw.scene_light else None
                future = pool.submit(draw, group, frame.shape[:2], light)
            yield frame, group, mask, future

    with ThreadPoolExecutor(max_workers=3, thread_name_prefix="draw") as pool:
        tasks = submit()
        pending = list(islice(tasks, 3))
        while pending:
            frame, group, mask, future = pending.pop(0)
            layer = future.result() if future is not None else None
            pending.extend(islice(tasks, 1))
            yield frame, group, mask, layer


def replace_video(source, destination, role, device, *, follow, quality, start, duration, progress,
                  cache: VideoAnalysisCache | None = None):
    from imageio_ffmpeg import get_ffmpeg_exe

    ffmpeg = get_ffmpeg_exe()
    backend = segmentation_backend()
    capture = cv2.VideoCapture(str(source))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    finally:
        capture.release()
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("无法读取视频帧率。")
    # 容器标记的帧数有时只是估计值，仅用于进度显示，不能作为截断条件。
    total = max(0, round(frame_count) - round(start * fps)) if np.isfinite(frame_count) else 0
    if duration is not None:
        total = min(total, max(1, round(duration * fps)))
    progress(phase="analysis", total=total, fps=fps)
    frames = decode(source, start, duration, long_side=640)
    renderers = {}
    max_people = count = without_people = reused = 0
    previous = {}

    def renderer_for(group):
        use_pose = follow and any(p.pose is not None for p in group)
        if use_pose not in renderers:
            renderers[use_pose] = role_renderer(role, device, follow=use_pose)
        return renderers[use_pose]

    def compose():
        nonlocal max_people, count, without_people, previous, reused
        for shot, begin, end in _shots(frames):
            if begin == 0:
                meter = LightMeter(fps)
            # 重叠窗口的帧只分析一次，显示的进度也不会倒退。
            fresh = [(index, frame) for index, frame in shot if index not in previous]
            groups = _analyze_frames([frame for _, frame in fresh], device, backend, cache)
            for (index, _), (group, hit) in zip(fresh, groups, strict=True):
                reused += int(hit)
                previous[index] = group
                progress(analyzed=index + 1, reused_frames=reused)
            originals = [frame for _, frame in shot]
            people = [previous[index] for index, _ in shot]
            previous = {index: previous[index] for index, _ in shot[-2 * TRACK_CONTEXT:]}
            masks = np.stack([
                np.logical_or.reduce([person.removal for person in group]) if group else np.zeros(frame.shape[:2], bool)
                for frame, group in zip(originals, people, strict=True)
            ]).astype(np.uint8)
            if follow:
                people = _stabilize_frames(people, soft_fps=fps if role in {f"builtin:{name}" for name in naiwa3d.TITLES} else None)
            padded = np.stack([cv2.dilate(mask, np.ones((9, 9), np.uint8)) for mask in masks])
            steady = _steady_camera(originals, padded)
            background = _background(originals, padded.astype(bool)) if steady else None
            repair = None
            if background is not None:
                observed = (padded == 0).sum(axis=0) >= 2
                if quality and not observed.all():
                    background = inpaint_background(background, np.uint8(~observed), device)

                def repair(_, removal, *, plate=background):
                    return plate
            elif quality:
                def repair(image, removal):
                    return inpaint_background(image, removal, device)
            if follow:
                if background is None:
                    for mask, group in zip(masks, people, strict=True):
                        if len(group) == 1 and group[0].pose is not None:
                            _cover_edge_hands(mask, group[0].pose)
                # 把已输出帧的朝向和弹簧状态带入重叠窗口，保留原始关节，防止重复平滑。
                for index, _ in shot[max(0, end - TRACK_CONTEXT):end]:
                    original = previous.get(index)
                    if original:
                        group = people[index - shot[0][0]]
                        previous[index] = tuple(
                            replace(p, pose=replace(p.pose, facing_hint=q.pose.facing_hint,
                                                    foot_heading=q.pose.foot_heading, spring=q.pose.spring))
                            if p.pose and q.pose else p for p, q in zip(original, group, strict=True)
                        )
            items = islice(zip(originals, people, masks, strict=True), begin, end)
            for frame, group, mask, material in _render_frames(items, renderer_for, meter):
                count += 1
                max_people = max(max_people, len(group))
                if not group:
                    without_people += 1
                    yield frame
                    progress(processed=count)
                    continue
                if background is not None and len(group) <= 2:
                    torso = max((p.pose.torso for p in group if p.pose), default=8)
                    changes = _recover_motion_edges(frame, mask, background, torso)
                    mask |= changes & observed
                yield render_swap(frame, mask, material, margin=4, repair=repair).repaired
                progress(processed=count)
        if not max_people:
            raise ValueError("所选片段没有检测到可替换的人物。")

    with TemporaryDirectory(dir=destination.parent) as temporary:
        path = Path(temporary)
        silent = path / "silent.mp4"
        stream = compose()
        try:
            first = next(stream)
        except StopIteration as error:
            raise ValueError("无法读取视频，或选中的起点已超出视频时长。") from error
        encode(silent, chain((first,), stream), fps, ffmpeg)
        progress(phase="export")
        ready = path / "result.mp4"
        _merge_audio(ffmpeg, source, silent, ready, start=start)
        ready.replace(destination)
    return {
        "frames": count, "total": count, "fps": fps, "duration": count / fps, "people": max_people,
        "empty_frames": without_people, "segmenter": backend, "reused_frames": reused,
    }
