"""视频读取与窗口切分。

性能要点(实测 782 -> 286 ms/窗口,输出逐位相同):
窗口有 60 帧(30fps)但模型只用 16 帧。原实现把 60 帧全部转成 ndarray 再 np.stack
成一个 346MB 数组,然后抽 16 帧 —— 其中 44 帧的内存分配与拷贝是纯浪费。
这里只对需要的 16 帧做转换与 stack。

那 44 帧仍必须解码:视频有帧间依赖(P 帧需靠前序帧重建),所以"只解码 16 帧"
做不到;省掉的是转换与拷贝,不是解码本身(纯解码约 265ms,是不可压缩的底线)。
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import av
import numpy as np

from gazepipe.config import N_INPUT_FRAMES, WINDOW_SEC


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    n_frames: int

    @property
    def crop(self) -> int:
        """中心裁剪的方形边长。"""
        return min(self.width, self.height)

    @property
    def crop_offset(self) -> np.ndarray:
        return np.array([(self.width - self.crop) // 2,
                         (self.height - self.crop) // 2])

    @property
    def window_frames(self) -> int:
        """窗口帧数 —— 按时长算,30fps 得 60 帧、60fps 得 120 帧,均为 2 秒。"""
        return max(int(round(WINDOW_SEC * self.fps)), N_INPUT_FRAMES)


def probe(path: str) -> VideoInfo:
    """读取视频元信息。mkv 常缺 stream.frames/duration,逐级回退。"""
    with av.open(path) as c:
        s = c.streams.video[0]
        fps = float(s.average_rate)
        n = s.frames or 0
        if not n and s.duration is not None:
            n = int(float(s.duration * s.time_base) * fps)
        if not n and c.duration is not None:
            n = round(c.duration / av.time_base * fps)
        return VideoInfo(path, s.width, s.height, fps, n)


def sub_indices(window_frames: int) -> np.ndarray:
    """窗口内均匀取 N_INPUT_FRAMES 帧的下标。"""
    return np.round(np.linspace(0, window_frames - 1, N_INPUT_FRAMES)).astype(int)


def read_sequential(info: VideoInfo, starts):
    """Decode once, retaining sampled RGB frames needed by an overlapping tail."""
    width = info.window_frames
    indices = sub_indices(width)
    wanted = {start + int(i) for start in starts for i in indices}
    cache = {}
    last = -1
    with av.open(info.path) as container:
        stream = container.streams.video[0]
        tb = float(stream.time_base)
        frames = container.decode(video=0)
        for start in starts:
            cache = {k: v for k, v in cache.items() if k >= start}
            end = start + width - 1
            while last < end:
                frame = next(frames, None)
                if frame is None or frame.pts is None:
                    raise RuntimeError(f'Incomplete window @{start}: {info.path}')
                index = round(frame.pts * tb * info.fps)
                if index != last + 1:
                    raise RuntimeError(f'Unexpected video frame {index} after {last}: {info.path}')
                if index in wanted:
                    cache[index] = frame.to_ndarray(format='rgb24')
                last = index
            yield np.stack([cache[start + int(i)] for i in indices])


def read_window(info: VideoInfo, f0: int) -> np.ndarray | None:
    """读取从 f0 开始的一个窗口,返回 (16,H,W,3) uint8;窗口不完整返回 None。

    seek 后按 PTS 还原全局帧号,避免关键帧对齐导致的帧号错位。
    """
    n = info.window_frames
    want = {int(k): i for i, k in enumerate(sub_indices(n))}
    out: list[np.ndarray | None] = [None] * N_INPUT_FRAMES
    seen = 0
    try:
        with av.open(info.path) as c:
            st = c.streams.video[0]
            tb = float(st.time_base)
            c.seek(max(int(f0 / info.fps / tb) - 1, 0), stream=st, backward=True)
            for fr in c.decode(video=0):
                g = round(fr.pts * tb * info.fps)
                k = g - f0
                if 0 <= k < n:
                    seen += 1
                    i = want.get(k)
                    if i is not None and out[i] is None:
                        out[i] = fr.to_ndarray(format='rgb24')
                if g >= f0 + n - 1:
                    break
    except Exception:
        return None
    if seen < n or any(x is None for x in out):
        return None
    return np.stack(out)


def iter_windows(info: VideoInfo, stride: int | None = None, limit: int = 0):
    """生成窗口起始帧号。stride 默认为窗口长度(不重叠)。"""
    n = info.window_frames
    stride = stride or n
    total = info.n_frames if limit <= 0 else min(limit, info.n_frames)
    for s in range(0, max(total - n + 1, 1), stride):
        if s + n <= total:
            yield s
