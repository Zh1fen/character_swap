"""OpenMMLab RTMW-L 的 COCO-WholeBody 关键点推理和实例归属筛选。"""

from functools import lru_cache
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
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
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(MODEL_PATH), sess_options=options, providers=['CPUExecutionProvider'])


def _predict(rgb, box):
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
    points = {name: locations[index] for name, index in BODY.items() if reliable[index]}
    for name, indices in DETAILS.items():
        good = [index for index in indices if reliable[index]]
        if good:
            points[name] = np.average(locations[good], axis=0, weights=scores[good])
    return points
