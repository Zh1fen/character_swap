"""为课堂演示的指定镜头离线合成双栏对照。画幅与标注对应原始剪辑。"""

import argparse
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe

from core.lighting import Light, measure
from core.people import Person
from core.video import _background, _stabilize_frames, decode, encode, video_people
from core.vision import Pose, segmentation_backend
from core.workbench import role_renderer


def complete(people, *, soft_fps=None):
    # 人走近相机后，脚踝会离开画面。沿小腿方向延伸到画外，保留仍可见的大腿。
    valid = [i for i, p in enumerate(people) if p.pose is not None]
    result = []
    for i, p in enumerate(people):
        pose = p.pose or people[min(valid, key=lambda j: abs(j - i))].pose
        xy = pose.xy.copy()
        z = pose.z.copy()
        for side in ("left", "right"):
            ankle = side + "_ankle"
            if ankle not in xy:
                knee = xy[side + "_knee"]
                delta = knee - xy[side + "_hip"]
                xy[ankle] = knee + np.array([delta[0] * 0.24, 0.85 * pose.torso])
                z[ankle] = z.get(side + "_knee", 0.0)
        result.append([replace(p, pose=replace(pose, xy=xy, z=z))])
    return [g[0] for g in _stabilize_frames(result, soft_fps=soft_fps)]


def dance(
    frames, people, device, *, step=False, three_d=False, carved=False, sculta=False
):
    three_d = three_d or carved or sculta
    poses = complete(people, soft_fps=(30 if step else 25) if three_d else None)
    mask = np.stack(
        [cv2.dilate(np.uint8(p.removal), np.ones((17, 17), np.uint8)) for p in people]
    )
    plate = _background(frames[::4], mask[::4].astype(bool))
    if not step:
        plate[:135, 500:] = frames[0][:135, 500:]
        plate[350:] = frames[120][350:]
    role = "builtin:奶娃 3D" if three_d else "dot-naiwa-0204.png"
    if carved:
        role = "builtin:奶娃 3D · 雕刻版"
    if sculta:
        role = "builtin:奶娃 3D · Sculta"
    draw = role_renderer(role, device, follow=True)
    light = measure(plate, np.zeros(plate.shape[:2]))
    bottoms = np.array([np.where(p.mask)[0].max() for p in people])
    floor = np.percentile(bottoms, 90)
    for i, (frame, p) in enumerate(zip(frames, poses, strict=True)):
        target = p.pose
        if step and not three_d:
            # 奶娃身长腿短，保持双脚不动，把髋关节下移，肩和手只跟随一部分。
            points = {}
            for name, point in target.xy.items():
                joint = name.split("_")[-1]
                dy = {
                    "hip": 0.32,
                    "knee": 0.14,
                    "ankle": 0,
                    "heel": 0,
                    "toe": 0,
                    "contact": 0,
                }.get(joint, 0.14)
                points[name] = point + np.array([0.0, dy * target.torso])
            target = replace(target, xy=points)
        xy = target.xy.copy()
        # 腾空时取消贴地约束和脚边阴影，按掩码底部估计离地距离。
        height = max(0, floor - np.median(bottoms[max(0, i - 1) : i + 2]))
        if height > 0.23 * target.torso:
            for side in ("left", "right"):
                xy.pop(side + "_contact", None)
            # 平滑收短夸张的上身比例，腾空时保留更多头部空间。
            hip = target.midpoint("hip")
            scale = 1 - 0.12 * np.clip((height - 30) / 95, 0, 1)
            target = replace(
                target, xy={k: hip + (v - hip) * scale for k, v in xy.items()}
            )
        layer = draw([replace(p, pose=target)], frame.shape[:2], light)
        shadow = np.zeros(frame.shape[:2], np.float32)
        cv2.ellipse(
            shadow,
            (round(target.midpoint("hip")[0]), round(floor - 9)),
            (69, 7),
            0,
            0,
            360,
            0.32 / (1 + height / 140),
            -1,
        )
        bg = plate * (1 - cv2.GaussianBlur(shadow, (45, 21), 10)[:, :, None])
        a = layer[:, :, 3:] / 255.0
        if step:
            # 以支撑脚为轴，把角色的倒影衰减到画面下沿。
            base = min(round(bottoms[i]), frame.shape[0] - 1)
            depth = min(frame.shape[0] - base, base)
            reflection = cv2.GaussianBlur(layer[base - depth : base][::-1], (9, 5), 2)
            weight = (
                0.27
                * reflection[:, :, 3:]
                / 255
                * np.exp(-np.arange(depth)[:, None, None] / 32)
            )
            bg[base : base + depth] = (1 - weight) * bg[
                base : base + depth
            ] + weight * reflection[:, :, :3]
        yield np.hstack([frame, np.uint8(a * layer[:, :, :3] + (1 - a) * bg)])


# 裁切后按 320×240 标注肩中心、脸、画面左腕和右腕、躯干投影长度。
KEYS = np.array(
    [
        [2420, 119, 169, 133, 126, -45, 29, 269, 165, 77],
        [2445, 122, 158, 135, 125, -17, 23, 245, 171, 71],
        [2470, 126, 152, 145, 122, 21, 48, 237, 172, 64],
        [2495, 133, 149, 151, 121, 46, 49, 229, 171, 60],
        [2520, 151, 144, 168, 121, 68, 51, 239, 172, 56],
        [2545, 171, 143, 188, 121, 99, 59, 257, 172, 53],
        [2570, 184, 147, 199, 128, 116, 67, 270, 185, 50],
        [2595, 196, 151, 211, 131, 128, 76, 280, 190, 47],
        [2620, 203, 151, 219, 130, 140, 78, 281, 177, 45],
        [2645, 205, 145, 219, 122, 148, 67, 277, 165, 43],
        [2670, 205, 142, 219, 120, 149, 73, 271, 163, 41],
        [2692, 205, 146, 219, 126, 150, 76, 281, 170, 40],
    ]
)


def rig_at(index):
    x, y, nx, ny, lx, ly, rx, ry, u = [
        2 * np.interp(index, KEYS[:, 0], col) for col in KEYS.T[1:]
    ]
    center = np.array([x, y])
    down = np.array([-0.36, 0.933])
    across = np.array([down[1], -down[0]])
    xy = {"nose": np.array([nx, ny])}
    for side, w, sign in [
        ("left", np.array([rx, ry]), 1),
        ("right", np.array([lx, ly]), -1),
    ]:
        w = center + 0.88 * (w - center)
        shoulder = center + sign * across * u * 0.48
        hip = center + u * (down * 1.05 + sign * across * 0.27)
        knee = hip + u * np.array([0.16 + 0.09 * sign, 0.36])
        xy[side + "_knee"] = knee
        xy[side + "_ankle"] = knee + u * np.array([0.30, 0.26])
        xy[side + "_heel"] = xy[side + "_ankle"] + u * np.array([-0.04, 0.01])
        xy[side + "_toe"] = xy[side + "_ankle"] + u * np.array([-0.26, 0.09])
        xy.update(
            {
                side + "_shoulder": shoulder,
                side + "_hip": hip,
                side + "_wrist": w,
                side + "_elbow": (shoulder + w) / 2 + np.array([0, 0.12 * u]),
                side + "_palm": w + 0.13 * (w - shoulder),
                side + "_fingertip": w + 0.25 * (w - shoulder),
            }
        )
    return Pose(xy, {k: 0.0 for k in xy}, facing_hint=-1), center, u


def render(frame, i, draw):
    pose, c, u = rig_at(i)
    m = np.zeros(frame.shape[:2], np.uint8)

    def pt(p):
        return tuple(np.rint(p).astype(int))

    for s in ("left", "right"):
        w = pose.xy[s + "_wrist"]
        cv2.polylines(
            m,
            [np.int32([c, pose.xy[s + "_shoulder"], pose.xy[s + "_elbow"], w])],
            False,
            255,
            int(0.91 * u),
        )
        cv2.circle(m, pt(c + 1.34 * (w - c)), int(0.72 * u), 255, -1)
    cv2.ellipse(
        m, pt(c + [0, 0.22 * u]), (int(1.04 * u), int(1.58 * u)), 25, 0, 360, 255, -1
    )
    # 从原画面上部的空白雨幕取样，用羽化边缘接回周围环境。
    tile = frame[:150, 365:635]
    bg = cv2.copyMakeBorder(tile, 0, 330, 0, 370, cv2.BORDER_REFLECT)
    alpha = cv2.GaussianBlur(m, (23, 23), 5)[:, :, None] / 255.0
    # 用未遮挡区域的局部均值匹配雨幕亮度，避免手腕附近出现暗斑。
    weight = 1 - alpha[:, :, 0]

    def blur(a):
        return cv2.resize(
            cv2.GaussianBlur(
                cv2.resize(a, (40, 30), interpolation=cv2.INTER_AREA), (17, 17), 3
            ),
            (640, 480),
        )

    support = blur(weight)[:, :, None]
    mean = blur(frame * weight[:, :, None]) / np.maximum(support, 0.001)
    bg = np.clip(
        bg + (mean - blur(bg.astype(np.float32))) * np.clip(support * 3, 0, 1), 0, 255
    ).astype(np.uint8)
    plate = frame * (1 - alpha) + bg * alpha
    power = np.clip(np.mean(tile) / 73, 0, 1.2)
    light = Light(np.float32([0.89, 0.92, 1.05]), 0.75, 1.0)
    shadow = np.zeros(m.shape, np.float32)
    cv2.ellipse(
        shadow,
        pt(c + [0.20 * u, 1.68 * u]),
        (int(0.84 * u), int(0.46 * u)),
        24,
        0,
        360,
        0.62,
        -1,
    )
    plate *= 1 - cv2.GaussianBlur(shadow, (45, 45), 11)[:, :, None]
    layer = draw([Person((0, 0, 640, 480), m, pose)], m.shape, light)
    a = layer[:, :, 3:] / 255.0
    edge = a - cv2.erode(a[:, :, 0], np.ones((7, 7), np.uint8))[:, :, None]
    color = layer[:, :, :3] * (0.20 + 0.66 * power) + np.array([1, 6, 19]) * (
        0.3 + power
    )
    color += edge * np.array([6, 11, 18]) * (0.4 + power)
    grain = bg.astype(np.float32) - cv2.GaussianBlur(bg, (7, 7), 2)
    color += np.clip(grain, -12, 55) * 0.52
    a = cv2.GaussianBlur(a[:, :, 0], (5, 5), 0.85)[:, :, None]
    return np.uint8(np.clip(plate * (1 - a) + a * color, 0, 255))


def make_comparison(
    scene, source, output, device, *, three_d=False, carved=False, sculta=False
):
    if source.resolve() == output.resolve():
        raise ValueError("输出文件不能与源视频相同")
    output.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = get_ffmpeg_exe()
    with TemporaryDirectory(dir=output.parent) as tmp:
        result = Path(tmp) / "comparison.mp4"
        if scene == "step":
            frames = list(
                decode(
                    source, 82 / 30, 96 / 30, crop=(80, 110, 800, 600), long_side=640
                )
            )
            if len(frames) != 96:
                raise ValueError("需要完整的 30 fps 闪身步教学片段")
        elif scene == "dance":
            cut = Path(tmp) / "cut.mp4"
            encode(
                cut,
                (v[:, 160:1120] for v in decode(source, 24.4, 14.2, long_side=1280)),
                25,
                ffmpeg,
            )
            frames = list(decode(cut, 0, None, long_side=640))
            if len(frames) != 355 or frames[0].shape != (480, 640, 3):
                raise ValueError("需要 25 fps 的 1280×720 练习室原片")
        if scene in ("dance", "step"):
            people = []
            for group in video_people(frames, device, segmentation_backend()):
                if len(group) != 1:
                    raise ValueError(
                        f"第 {len(people) + 1} 帧没有检测到唯一舞者，请核对模型与原片"
                    )
                people.append(group[0])
            encode(
                result,
                dance(
                    frames,
                    people,
                    device,
                    step=scene == "step",
                    three_d=three_d,
                    carved=carved,
                    sculta=sculta,
                ),
                30 if scene == "step" else 25,
                ffmpeg,
            )
        else:
            draw = role_renderer(
                "builtin:奶娃 3D" if three_d else "dot-naiwa-0204.png",
                "cpu",
                follow=True,
            )
            frames = list(
                decode(
                    source, 2420 / 30, 273 / 30, crop=(180, 0, 920, 692), long_side=640
                )
            )
            if len(frames) != 273:
                raise ValueError("需要完整的 30 fps 雨中片段")
            encode(
                result,
                (
                    np.hstack([f, render(f, i, draw)])
                    for i, f in enumerate(frames, 2420)
                ),
                30,
                ffmpeg,
            )
        result.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=["dance", "step", "rain"])
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--three-d", action="store_true", help="使用奶娃 3D 网格角色")
    parser.add_argument(
        "--carved", action="store_true", help="使用 Blender 雕刻版全身角色"
    )
    parser.add_argument("--sculta", action="store_true", help="使用 Sculta 版奶娃")
    args = parser.parse_args()
    if (args.carved or args.sculta) and args.scene == "rain":
        parser.error("该模型仅用于全身片段")
    make_comparison(
        args.scene,
        args.source,
        args.output,
        args.device,
        three_d=args.three_d,
        carved=args.carved,
        sculta=args.sculta,
    )
