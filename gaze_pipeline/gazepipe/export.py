"""按 L3 数据集 observation.eye_gaze.parquet 的格式写出预测结果。

参考格式(来自 L3-002-2026-09-23-18-54-38):
    timestamp      float64   秒,从 0 起
    episode_index  int64     episode 序号
    x              float32   像素横坐标
    y              float32   像素纵坐标
    压缩: SNAPPY,单 row group

两处需要注意的差异:

1. 采样率。真值是 200Hz(间隔 5ms),而模型原生输出 30Hz(见 config.OUTPUT_FPS)。
   默认按原生 30Hz 写出,行数会少于同时长的真值文件。若下游必须 200Hz,
   用 resample_hz=200 做线性插值 —— 但那只是改采样率,不增加任何信息,
   两个真实预测点之间全是直线。

2. 坐标系。模型输出是中心裁剪方形内的 [0,1] 归一化坐标,这里换算回原图像素:
       px = xy * crop + crop_offset
   超出画面宽高的点收到最近边缘,仍在画面内但超出正方形的点保持不动。
   若输入视频不是真值所在的那路相机(如用 headband 预测、真值在 eye_rgb 平面),
   写出的像素坐标与真值不在同一平面,不可直接比对。
"""
from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA = pa.schema([
    ('timestamp', pa.float64()),
    ('episode_index', pa.int64()),
    ('x', pa.float32()),
    ('y', pa.float32()),
])


def clip_to_frame(x: np.ndarray, y: np.ndarray, width: int, height: int
                  ) -> tuple[np.ndarray, np.ndarray]:
    """把像素收到 [0, width-1] × [0, height-1]。NaN 保持 NaN。"""
    if width <= 0 or height <= 0:
        raise ValueError(f'画面宽高必须为正: {width}x{height}')
    return (
        np.clip(np.asarray(x, dtype=np.float64), 0, width - 1),
        np.clip(np.asarray(y, dtype=np.float64), 0, height - 1),
    )


def _resample(traj: np.ndarray, ts: np.ndarray, hz: float
              ) -> tuple[np.ndarray, np.ndarray]:
    """按目标频率线性插值。NaN 段不参与插值,保持为 NaN。"""
    ok = np.isfinite(traj[:, 0]) & np.isfinite(traj[:, 1])
    if ok.sum() < 2:
        return traj, ts
    new_ts = np.arange(ts[ok][0], ts[ok][-1] + 1e-9, 1.0 / hz)
    out = np.stack([np.interp(new_ts, ts[ok], traj[ok, k]) for k in range(2)], 1)
    return out.astype(np.float32), new_ts


def to_table(traj_norm: np.ndarray, crop: int, crop_offset: np.ndarray,
             fps: float, width: int, height: int, episode_index: int = 0,
             resample_hz: float | None = None,
             t0: float = 0.0, drop_invalid: bool = True) -> pa.Table:
    """归一化轨迹 -> 参考格式的 Arrow Table。

    traj_norm: (N,2) 归一化坐标,缺失帧可为 NaN
    crop / crop_offset: 来自 VideoInfo,用于换算回像素
    width / height: 画面像素。超出该范围的点收到最近边缘
    fps: 轨迹本身的帧率(通常等于源视频帧率)
    resample_hz: 指定则插值到该频率(如 200.0);None 表示保持原生
    """
    traj = np.asarray(traj_norm, dtype=np.float64)
    ts = t0 + np.arange(len(traj)) / fps

    if resample_hz:
        traj, ts = _resample(traj, ts, resample_hz)

    px = traj * crop + np.asarray(crop_offset, dtype=np.float64)
    px[:, 0], px[:, 1] = clip_to_frame(px[:, 0], px[:, 1], width, height)

    if drop_invalid:
        keep = np.isfinite(px).all(1)
        px, ts = px[keep], ts[keep]

    return pa.Table.from_arrays([
        pa.array(ts, type=pa.float64()),
        pa.array(np.full(len(ts), episode_index), type=pa.int64()),
        pa.array(px[:, 0], type=pa.float32()),
        pa.array(px[:, 1], type=pa.float32()),
    ], schema=SCHEMA)


def pixels_to_table(ts: np.ndarray, x: np.ndarray, y: np.ndarray,
                    episode_index: int = 0) -> pa.Table:
    """已是像素坐标的列 -> 参考格式 Arrow Table。保留原值，不做重算。"""
    ts = np.asarray(ts, dtype=np.float64)
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    if not (len(ts) == len(x) == len(y)):
        raise ValueError(f'列长不一致: ts={len(ts)} x={len(x)} y={len(y)}')
    return pa.Table.from_arrays([
        pa.array(ts, type=pa.float64()),
        pa.array(np.full(len(ts), episode_index), type=pa.int64()),
        pa.array(x, type=pa.float32()),
        pa.array(y, type=pa.float32()),
    ], schema=SCHEMA)


def write_pixel_table(path: str, ts: np.ndarray, x: np.ndarray, y: np.ndarray,
                      episode_index: int = 0) -> int:
    """按像素列写出 parquet，返回行数。用于末窗拼接，避免已有行二次量化。"""
    table = pixels_to_table(ts, x, y, episode_index=episode_index)
    pq.write_table(table, path, compression='snappy', version='2.6')
    return table.num_rows


def write_parquet(path: str, traj_norm: np.ndarray, crop: int,
                  crop_offset: np.ndarray, fps: float,
                  width: int, height: int, **kw) -> int:
    """写出 parquet,返回行数。压缩与参考文件一致(SNAPPY,单 row group)。"""
    table = to_table(traj_norm, crop, crop_offset, fps, width, height, **kw)
    pq.write_table(table, path, compression='snappy', version='2.6')
    return table.num_rows
