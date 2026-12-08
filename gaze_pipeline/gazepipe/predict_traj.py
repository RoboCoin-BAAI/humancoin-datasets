"""眼动轨迹预测：不重叠整窗 + 对齐视频末尾的补窗。

写出长度始终等于视频帧数。已有整窗结果但缺尾帧时，只跑末窗并
在像素域拼接，重合段保留原结果。
"""
from __future__ import annotations

import numpy as np
import pyarrow.parquet as pq

from gazepipe.export import clip_to_frame, write_parquet, write_pixel_table
from gazepipe.video import VideoInfo, iter_windows, read_window

MODE_FULL = 'full'
MODE_FILL_TAIL = 'fill_tail'
MODE_COMPLETE = 'complete'


def body_frames(info: VideoInfo) -> int:
    """不重叠整窗覆盖的帧数。"""
    w = info.window_frames
    if info.n_frames < w or w <= 0:
        return 0
    return (info.n_frames // w) * w


def body_starts(info: VideoInfo) -> list[int]:
    return list(iter_windows(info, None, 0))


def classify_output(path: str | None, info: VideoInfo) -> str:
    """根据已有 parquet 行数决定 full / fill_tail / complete。"""
    body = body_frames(info)
    n = int(info.n_frames)
    if not path:
        return MODE_FULL
    try:
        import os
        if not os.path.isfile(path) or os.path.getsize(path) < 64:
            return MODE_FULL
        rows = int(pq.read_metadata(path).num_rows)
    except Exception:
        return MODE_FULL
    if rows <= 0:
        return MODE_FULL
    if rows == n:
        return MODE_COMPLETE
    if body > 0 and rows == body and n > body:
        return MODE_FILL_TAIL
    return MODE_FULL


def _run_window(pred, info: VideoInfo, f0: int) -> np.ndarray:
    frames = read_window(info, f0)
    if frames is None:
        raise RuntimeError(f'窗口 @{f0} 解码不完整: {info.path}')
    return pred.predict_window(frames, info)


def _fill_tail_norm(pred, info: VideoInfo, traj: np.ndarray) -> int:
    """对 traj 中仍为 NaN 的尾段，用对齐视频末尾的窗填补。返回补写帧数。"""
    n = int(info.n_frames)
    w = info.window_frames
    if n <= 0 or w <= 0 or n < w:
        return 0
    missing = ~np.isfinite(traj[:n]).all(axis=1)
    if not missing.any():
        return 0
    tail0 = n - w
    pred_win = _run_window(pred, info, tail0)
    filled = 0
    for i in range(w):
        g = tail0 + i
        if missing[g]:
            traj[g] = pred_win[i]
            filled += 1
    return filled


def predict_full(pred, info: VideoInfo) -> tuple[np.ndarray, dict]:
    """全量：不重叠整窗 + 末窗补缺口。返回 (norm traj, stats)。"""
    starts = body_starts(info)
    if not starts:
        raise RuntimeError(f'视频短于一个 2 秒窗口: {info.path}')
    n = int(info.n_frames)
    w = info.window_frames
    traj = np.full((n, 2), np.nan, np.float32)
    for f0 in starts:
        traj[f0:f0 + w] = _run_window(pred, info, f0)
    tail_filled = _fill_tail_norm(pred, info, traj)
    return traj, {
        'mode': MODE_FULL,
        'windows': len(starts) + (1 if tail_filled else 0),
        'body_windows': len(starts),
        'tail_filled': int(tail_filled),
    }


def _load_pixel_xy(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    table = pq.read_table(path, columns=['timestamp', 'x', 'y'])
    ts = np.asarray(table.column('timestamp').to_numpy(), dtype=np.float64)
    x = np.asarray(table.column('x').to_numpy(), dtype=np.float32)
    y = np.asarray(table.column('y').to_numpy(), dtype=np.float32)
    return ts, x, y


def predict_fill_tail_pixels(pred, info: VideoInfo, parquet_path: str
                             ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """只跑末窗，像素域拼接。返回 (ts, x, y, stats)，长度 = n_frames。"""
    body = body_frames(info)
    n = int(info.n_frames)
    w = info.window_frames
    if body <= 0 or n <= body:
        raise RuntimeError(f'无需补末窗: body={body} n={n} path={info.path}')
    ts_old, x_old, y_old = _load_pixel_xy(parquet_path)
    if len(ts_old) != body:
        raise RuntimeError(
            f'fill_tail 期望已有 {body} 行，实际 {len(ts_old)}: {parquet_path}')

    tail0 = n - w
    pred_win = _run_window(pred, info, tail0)
    # 归一化 -> 像素
    px = pred_win * float(info.crop) + np.asarray(info.crop_offset, dtype=np.float64)
    px = px.astype(np.float32)

    need = n - body
    ts = np.empty(n, dtype=np.float64)
    x = np.empty(n, dtype=np.float32)
    y = np.empty(n, dtype=np.float32)
    ts[:body] = ts_old
    x[:body] = x_old
    y[:body] = y_old
    for k in range(need):
        g = body + k
        local = g - tail0
        ts[g] = g / float(info.fps)
        x[g] = px[local, 0]
        y[g] = px[local, 1]

    x, y = clip_to_frame(x, y, int(info.width), int(info.height))
    x = x.astype(np.float32)
    y = y.astype(np.float32)
    return ts, x, y, {
        'mode': MODE_FILL_TAIL,
        'windows': 1,
        'body_windows': 0,
        'tail_filled': int(need),
    }


def write_prediction(path: str, pred, info: VideoInfo, mode: str,
                     episode_index: int = 0,
                     existing_parquet: str | None = None) -> dict:
    """按 mode 预测并写出 parquet。返回含 rows/windows/... 的 stats。"""
    if mode == MODE_FILL_TAIL:
        src = existing_parquet or path
        ts, x, y, stats = predict_fill_tail_pixels(pred, info, src)
        rows = write_pixel_table(path, ts, x, y, episode_index=episode_index)
    else:
        traj, stats = predict_full(pred, info)
        rows = write_parquet(
            path, traj, int(info.crop), info.crop_offset, float(info.fps),
            int(info.width), int(info.height),
            episode_index=int(episode_index))
    if rows <= 0:
        raise RuntimeError('预测结果为空')
    if rows != int(info.n_frames):
        raise RuntimeError(
            f'写出行数 {rows} != 视频帧数 {info.n_frames}: {info.path}')
    stats = dict(stats)
    stats['rows'] = int(rows)
    return stats
