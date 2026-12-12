"""OpenMMLab RTMW-L 的 COCO-WholeBody 关键点推理和实例归属筛选。"""

import os
from functools import lru_cache
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from threading import Lock
from urllib.request import urlopen
from zipfile import ZipFile

import cv2
import numpy as np

from .vision import JOINTS, ROOT

MODEL_URL = (
    'https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/'
    'rtmw-dw-x-l_simcc-cocktail14_270e-256x192_20231122.zip'
)
MODEL_PATH = ROOT / 'models' / 'rtmw-l-256.onnx'
BODY = dict(zip(JOINTS, (0, *range(5, 17)), strict=True))
DETAILS = {
    'left_eye': (1,), 'right_eye': (2,), 'left_ear': (3,), 'right_ear': (4,),
    'left_toe': (17, 18), 'left_heel': (19,), 'right_toe': (20, 21), 'right_heel': (22,),
    'left_palm': (96, 100, 104, 108), 'right_palm': (117, 121, 125, 129),
    'left_fingertip': (103,), 'right_fingertip': (124,),
}
MIN_SCORE = .28


def _ensure_model(path: Path) -> None:
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as archive:
        with urlopen(MODEL_URL, timeout=60) as response:
            copyfileobj(response, archive)
        archive.flush()
        with ZipFile(archive.name) as package, NamedTemporaryFile(dir=path.parent, delete=False) as model:
            temporary = Path(model.name)
            try:
                name, = [name for name in package.namelist() if Path(name).name == 'end2end.onnx']
                with package.open(name) as weights:
                    copyfileobj(weights, model)
                model.flush()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)


@lru_cache(maxsize=1)
def _session():
    import onnxruntime as ort

    _ensure_model(MODEL_PATH)
    options = ort.SessionOptions()
    # 多个人并发使用同一会话。在多核服务器上共享线程池，限制活跃等待。
    options.intra_op_num_threads = min(12, max(1, (os.cpu_count() or 1) // 2))
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(MODEL_PATH), sess_options=options, providers=['CPUExecutionProvider'])


_session_init = Lock()


def _predict(rgb, box):
    # lru_cache 允许并发首次调用。只锁定模型获取，共享会话可以并发推理。
    with _session_init:
        session = _session()
    spec = session.get_inputs()[0]
    height, width = spec.shape[-2:]
    x0, y0, x1, y1 = box
    center = np.array([(x0 + x1) / 2, (y0 + y1) / 2], np.float32)
    height_on_source = 1.25 * max(y1 - y0, (x1 - x0) * height / width)
    scale = height / height_on_source
    matrix = np.array([[scale, 0, width / 2 - center[0] * scale],
                       [0, scale, height / 2 - center[1] * scale]], np.float32)
    patch = cv2.warpAffine(rgb, matrix, (width, height))
    mean = np.array([123.675, 116.28, 103.53], np.float32)
    std = np.array([58.395, 57.12, 57.375], np.float32)
    tensor = np.ascontiguousarray(((patch - mean) / std).transpose(2, 0, 1)[None])
    x, y = (array[0] for array in session.run(None, {spec.name: tensor}))
    # SimCC 为 x、y 各输出一维分布，解码后把位置从裁图坐标还原到整图。
    locations = np.stack([x.argmax(axis=1) / (x.shape[1] / width),
                          y.argmax(axis=1) / (y.shape[1] / height)], axis=1)
    scores = np.minimum(x.max(axis=1), y.max(axis=1))
    return (locations - matrix[:, 2]) / scale, scores


def observations(rgb, box, mask):
    """在原图裁剪上估计关节，掩码用于拒绝落到相邻人物的高分点。"""
    locations, scores = _predict(rgb, box)
    distance = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
    height, width = distance.shape
    xx, yy = np.rint(locations).astype(int).T
    margin = max(3., .055 * (box[3] - box[1]))
    inside = (xx >= 0) & (xx < width) & (yy >= 0) & (yy < height)
    nearby = distance[yy.clip(0, height - 1), xx.clip(0, width - 1)] <= margin
    reliable = inside & nearby & (scores >= MIN_SCORE)
    # 掩码被袖口或另一只手切断时，仍可依靠同一条手臂的连续轨迹补回高置信点。
    shoulders = locations[[BODY["left_shoulder"], BODY["right_shoulder"]]].mean(axis=0)
    hips = locations[[BODY["left_hip"], BODY["right_hip"]]].mean(axis=0)
    torso = np.linalg.norm(hips - shoulders)
    if torso >= 12 and hips[1] - shoulders[1] >= .55 * torso:
        for side in ("left", "right"):
            shoulder, elbow, wrist = (BODY[f"{side}_{joint}"] for joint in ("shoulder", "elbow", "wrist"))
            arm = [shoulder, elbow, wrist]
            if reliable[arm].all() or not reliable[shoulder] or not inside[arm].all():
                continue
            start, middle, end = locations[arm]
            if not (end[1] < start[1] - .42 * torso and np.min(scores[arm]) >= .49):
                continue
            lengths = np.linalg.norm(np.diff(locations[arm], axis=0), axis=1)
            if np.any((lengths < .17 * torso) | (lengths > .86 * torso)):
                continue
            path = np.vstack((np.linspace(start, middle, 12), np.linspace(middle, end, 12)))
            x, y = np.rint(path).astype(int).T
            path_distance = distance[y, x]
            if path_distance[-1] <= .23 * torso and np.mean(path_distance <= .085 * torso) >= .68:
                reliable[arm] = True
    points = {name: locations[index] for name, index in BODY.items() if reliable[index]}
    # 只在已有大部分上身锚点、且下半身确实缺失时，容许髋点落到前排的窄遮挡带。
    upper = [index for name, index in BODY.items() if name.endswith(("shoulder", "elbow", "wrist"))]
    lower = [index for name, index in BODY.items() if name.endswith(("knee", "ankle"))]
    if torso >= 12 and reliable[upper].all() and np.count_nonzero(reliable[lower]) < 2:
        for side in ("left", "right"):
            name = f"{side}_hip"
            index = BODY[name]
            if inside[index] and scores[index] >= .50 and distance[yy[index], xx[index]] <= .16 * torso:
                points[name] = locations[index]
    for name, indices in DETAILS.items():
        good = [index for index in indices if reliable[index]]
        if good:
            points[name] = np.average(locations[good], axis=0, weights=scores[good])
    return points
