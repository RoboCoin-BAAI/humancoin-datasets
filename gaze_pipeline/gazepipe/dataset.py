"""LeRobot 格式数据集读取 —— 眼动真值与视频的时间戳对齐。

真值 observation.eye_gaze 是 200Hz 像素坐标,视频是 30fps,必须按时间戳做
最近邻重采样才能逐帧比对(实测对齐误差 <5ms)。直接按索引对应会错位。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
import pyarrow.parquet as pq

EYE_RGB_KEY = 'observation.images.eye_rgb'
ALIGN_TOLERANCE_S = 0.05


@dataclass
class Episode:
    root: str
    index: int
    length: int
    task: str

    @property
    def data_dir(self) -> str:
        return os.path.join(self.root, 'data', 'chunk-000',
                            f'episode_{self.index:06d}')

    @property
    def video_path(self) -> str:
        return os.path.join(self.root, 'videos', 'chunk-000', EYE_RGB_KEY,
                            f'episode_{self.index:06d}.mp4')

    @property
    def has_gaze(self) -> bool:
        return os.path.exists(os.path.join(self.data_dir,
                                           'observation.eye_gaze.parquet'))


def list_episodes(root: str) -> list[Episode]:
    meta = os.path.join(root, 'meta', 'episodes.jsonl')
    if not os.path.exists(meta):
        return []
    eps = []
    for line in open(meta):
        d = json.loads(line)
        tasks = d.get('tasks') or ['']
        eps.append(Episode(root, d['episode_index'], d['length'], tasks[0]))
    return eps


def load_gaze(ep: Episode) -> tuple[np.ndarray, np.ndarray]:
    """返回 (timestamps, xy_pixels),200Hz 原始采样。"""
    t = pq.read_table(os.path.join(ep.data_dir, 'observation.eye_gaze.parquet'))
    return (t.column('timestamp').to_numpy().astype(np.float64),
            np.stack([t.column('x').to_numpy().astype(np.float32),
                      t.column('y').to_numpy().astype(np.float32)], 1))


def load_frame_timestamps(ep: Episode) -> np.ndarray:
    t = pq.read_table(os.path.join(ep.data_dir, 'master_index.parquet'))
    return t.column('timestamp').to_numpy().astype(np.float64)


def gaze_at_frames(ep: Episode, f0: int, n: int) -> np.ndarray | None:
    """取窗口 [f0, f0+n) 对应的真值像素坐标;对齐误差超限返回 None。"""
    g_ts, g_px = load_gaze(ep)
    v_ts = load_frame_timestamps(ep)[f0:f0 + n]
    if len(v_ts) < n:
        return None
    j = np.clip(np.searchsorted(g_ts, v_ts), 1, len(g_ts) - 1)
    j = np.where(np.abs(g_ts[j] - v_ts) < np.abs(g_ts[j - 1] - v_ts), j, j - 1)
    if np.abs(g_ts[j] - v_ts).max() > ALIGN_TOLERANCE_S:
        return None
    return g_px[j]


def to_normalized(gaze_px: np.ndarray, crop: int,
                  crop_offset: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """像素 -> [0,1]@中心裁剪方形,并返回有效掩码(容忍 5% 越界)。"""
    xy = (gaze_px - crop_offset) / crop
    valid = (np.isfinite(xy).all(-1) & (xy >= -0.05).all(-1)
             & (xy <= 1.05).all(-1))
    return xy.astype(np.float32), valid
