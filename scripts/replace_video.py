"""给固定机位的单人片段换角色，并导出原片与结果的对照视频。"""

import argparse
import shutil
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from core.articulation import render_rig
from core.composite import render_swap
from core.materials import load_material, load_rig
from core.people import _foot_contacts, find_people
from core.video import _background, _recover_motion_edges, _stabilize, decode, encode
from core.vision import segmentation_backend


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
