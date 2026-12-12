"""复用近期视频的逐帧分析。只保存关键点和压缩掩码，不保存原画面或角色。"""

import zlib
from collections import OrderedDict
from hashlib import sha256

import numpy as np

from .people import Person


def _pack(mask):
    return zlib.compress(np.packbits(mask), level=1)


def _unpack(data, shape):
    packed = np.frombuffer(zlib.decompress(data), dtype=np.uint8)
    return np.unpackbits(packed, count=shape[0] * shape[1]).view(bool).reshape(shape)


class VideoAnalysisCache:
    """调用方按任务串行访问。按帧数和估计的内存开销淘汰最久未使用的帧。"""

    def __init__(self, max_frames=4096, budget=192 << 20):
        self.entries = OrderedDict()
        self.max_frames = max_frames
        self.budget = budget
        self.used = 0

    @staticmethod
    def key(frame, device, backend):
        return device, backend, frame.shape, sha256(np.ascontiguousarray(frame)).digest()

    def get(self, key):
        if key not in self.entries:
            return None
        self.entries.move_to_end(key)
        _, packed = self.entries[key]
        shape = key[2][:2]
        return tuple(
            Person(box, _unpack(mask, shape), pose, _unpack(worn, shape) if worn else None)
            for box, pose, mask, worn in packed
        )

    def put(self, key, people):
        if key in self.entries:
            self.entries.move_to_end(key)
            return
        packed = tuple(
            (p.box, p.pose, _pack(p.mask), _pack(p.worn) if p.worn is not None else b"")
            for p in people
        )
        # 留出关键点字典、NumPy 小数组和索引的空间。
        size = 512 + sum(8192 + len(mask) + len(worn) for _, _, mask, worn in packed)
        if size > self.budget:
            return
        self.entries[key] = size, packed
        self.used += size
        while self.used > self.budget or len(self.entries) > self.max_frames:
            _, (removed, _) = self.entries.popitem(last=False)
            self.used -= removed
