"""给固定机位的单人片段换角色，并导出原片与结果的对照视频。"""

import argparse
import shutil
import subprocess
import warnings
from dataclasses import replace
from itertools import chain
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from core.articulation import render_rig
from core.composite import render_swap
from core.materials import load_material, load_rig
from core.people import _foot_contacts, find_people
from core.vision import segmentation_backend


def decode(path, start, duration, fps, crop):
    capture = cv2.VideoCapture(str(path))
    try:
        src_fps = capture.get(cv2.CAP_PROP_FPS)
        if src_fps <= 0:
            raise ValueError(f"无法读取视频 {path}。")
        points = np.rint((start + np.arange(round(duration * fps)) / fps) * src_fps).astype(int)
        if points.size == 0:
            return
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(points[0]))
        index = int(points[0]) - 1
        for frame_number in points:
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
            scale = min(1., 720 / max(height, width))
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


def _stabilize(poses):
    # 用中值抑制单帧跳点，再做短窗口加权。长窗口会把高抬手和落地的动作抹平。
    poses = _consistent_sides(list(poses))
    count = len(poses)
    torso = np.array([pose.torso for pose in poses])
    points = [{} for _ in poses]
    frames = np.arange(count)
    names = set.union(*(set(pose.xy) for pose in poses))
    for name in sorted(names):
        if name.endswith("_contact"):
            continue
        valid = np.array([index for index, pose in enumerate(poses) if name in pose.xy])
        coordinates = np.array([poses[index].xy[name] for index in valid])
        filled = np.array([np.interp(frames, valid, axis) for axis in coordinates.T]).T
        median = np.array([np.median(filled[_window(index, count, 2)], axis=0) for index in frames])
        relative_error = np.linalg.norm(median - filled, axis=1) / torso
        corrected = np.where(relative_error[:, None] > .20, median, filled)
        for index in frames:
            if name not in poses[index].xy and np.min(np.abs(valid - index)) > 2:
                continue
            points[index][name] = np.average(corrected[_window(index, count, 1)], axis=0, weights=[1, 2, 1])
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
        band = np.stack([frame[begin:end] for frame in frames]).astype(np.float32)
        band[masks[:, begin:end]] = np.nan
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="All-NaN slice encountered", category=RuntimeWarning)
            estimate = np.nanpercentile(band, 75, axis=0)
        clean[begin:end] = np.uint8(np.nan_to_num(estimate, nan=0))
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


def _reflection(role, ground):
    height, width = role.shape[:2]
    # 镜像压缩后逐渐淡出，补回抛光地面上的反光。室外或哑光地面跳过这一步。
    scale = .56
    transform = np.array([[1., 0., 0.], [0., -scale, ground * (1 + scale)]])
    sprite = role.astype(np.float32) / 255
    sprite[:, :, :3] *= sprite[:, :, 3:4]
    layer = cv2.warpAffine(sprite, transform, (width, height))
    layer = cv2.GaussianBlur(layer, (0, 0), 2.4)
    distance = np.arange(height)[:, None] - ground
    opacity = np.where(distance > 0, .26 * np.exp(-np.maximum(distance, 0) / 34), 0.)
    return layer * opacity[:, :, None]


def _render(rig, pose, size, rear):
    if 0. < rear < 1. and rig.rear_torso is not None:
        plates = [render_rig(rig, replace(pose, back_facing=side), size).astype(np.float32)
                  for side in (False, True)]
        for plate in plates:
            plate[:, :, :3] *= plate[:, :, 3:4] / 255
        layer = plates[0] * (1 - rear) + plates[1] * rear
        layer[:, :, :3] *= 255 / np.maximum(layer[:, :, 3:4], 1e-6)
        return np.uint8(np.rint(layer.clip(0, 255)))
    return render_rig(rig, replace(pose, back_facing=rear >= .5), size)


def _compose(rgb, mask, pose, role, background, reflection):
    removal = _recover_motion_edges(rgb, mask, background, pose.torso)
    repaired = render_swap(rgb, removal, role, margin=4, repair=lambda *_: background).repaired
    if not reflection:
        return repaired
    # 只清理原人物脚下的反光走廊，地板上固定的背景倒影仍用原帧。
    _, columns = np.nonzero(mask)
    yy, xx = np.indices(mask.shape)
    ground = max(pose.xy[f"{side}_ankle"][1] for side in ("left", "right")) + .15 * pose.torso
    begin = columns.min() - .32 * pose.torso
    end = columns.max() + .32 * pose.torso
    edge = np.minimum(xx - begin, end - xx)
    floor = np.clip((yy - ground + 3) / 7, 0, 1) * np.clip(edge / 12, 0, 1)
    removes_reflection = floor[:, :, None] * (1 - role[:, :, 3:4] / 255)
    reflected = _reflection(role, ground)
    visible = (1 - role[:, :, 3:4] / 255) * floor[:, :, None]
    clean = repaired * (1 - removes_reflection) + background * removes_reflection
    clean = clean * (1 - reflected[:, :, 3:4] * visible) + reflected[:, :, :3] * visible * 255
    return np.uint8(np.rint(clean.clip(0, 255)))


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


def run(config):
    import torch

    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    frames = list(decode(config.video, config.start, config.duration, config.fps, config.crop))
    if len(frames) < 3:
        raise ValueError("选中的时间段至少需要三个可读视频帧。")
    backend = segmentation_backend()
    image, pose = load_material(config.role, config.device)
    rig = load_rig(config.role, image, pose)
    subjects = []
    for index, rgb in enumerate(frames):
        people, _ = find_people(rgb, config.device, backend=backend)
        subject = max(people, key=lambda person: np.count_nonzero(person.mask))
        if subject.pose is None or not subject.pose.has_legs:
            raise ValueError(f"第 {index + 1} 帧没有完整姿态。请选择全身可见的单人片段。")
        subjects.append(subject)
        if (index + 1) % 12 == 0 or index + 1 == len(frames):
            print(f"已分析 {index + 1}/{len(frames)} 帧", flush=True)

    masks = np.stack([subject.removal for subject in subjects]).astype(np.uint8)
    masked = np.stack([cv2.dilate(mask, np.ones((11, 11), np.uint8)) for mask in masks]).astype(bool)
    background = _background(frames, masked)
    poses, rear_weights = _stabilize([subject.pose for subject in subjects])
    size = frames[0].shape[1::-1]

    def comparisons():
        for rgb, mask, pose, rear in zip(frames, masks, poses, rear_weights, strict=True):
            pose = _foot_contacts(pose, mask.astype(bool))
            layer = _render(rig, pose, size, rear)
            result = _compose(rgb, mask, pose, layer, background, config.reflective_floor)
            yield np.hstack((rgb, result))

    config.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=config.output.parent, suffix=".mp4", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        encode(temporary, comparisons(), config.fps, config.ffmpeg)
        temporary.replace(config.output)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("role", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=float, default=0.)
    parser.add_argument("--duration", type=float, default=6.)
    parser.add_argument("--fps", type=float, default=12.)
    parser.add_argument("--crop", type=int, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT"))
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    parser.add_argument("--reflective-floor", action="store_true")
    config = parser.parse_args()
    if not np.isfinite(config.start) or config.start < 0 or not 0 < config.duration <= 15 or not 0 < config.fps <= 30:
        parser.error("起始时间须非负，时长最多 15 秒，帧率须在 (0, 30]。")
    if config.crop and (min(config.crop[:2]) < 0 or min(config.crop[2:]) < 40):
        parser.error("裁剪起点须非负，宽、高至少 40 像素。")
    if config.output.suffix.lower() != ".mp4" or config.output.resolve() == config.video.resolve():
        parser.error("请指定一个与原片不同的 MP4 输出路径。")
    if not config.ffmpeg:
        parser.error("请安装 FFmpeg 或通过 --ffmpeg 指定可执行文件。")
    try:
        run(config)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
