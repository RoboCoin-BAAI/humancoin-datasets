#!/usr/bin/env python
"""对一个视频做眼动预测,输出逐帧注视坐标。

用法:
    python scripts/predict.py --video a.mp4 --out pred.npz
    python scripts/predict.py --video a.mp4 --steps 3        # 更快,精度经检验未变差
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gazepipe import GazePredictor, load_models, probe, write_parquet
from gazepipe.config import DEFAULT_CFG, DEFAULT_STEPS, OUTPUT_FPS
from gazepipe.predict_traj import MODE_FULL, predict_full
from gazepipe.video import iter_windows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', required=True)
    ap.add_argument('--out', help='输出 npz;省略则只打印统计')
    ap.add_argument('--out_parquet', help='按 L3 eye_gaze 格式输出 parquet')
    ap.add_argument('--resample_hz', type=float, default=0,
                    help='插值到指定频率(如 200);0=保持原生 30Hz')
    ap.add_argument('--episode_index', type=int, default=0)
    ap.add_argument('--ckpt_dir', default='ckpt')
    ap.add_argument('--steps', type=int, default=DEFAULT_STEPS)
    ap.add_argument('--cfg', type=float, default=DEFAULT_CFG)
    ap.add_argument('--stride', type=int, default=0,
                    help='0=不重叠整窗+末窗补齐;>0 时沿用旧的滑动窗口(不对齐尾帧)')
    ap.add_argument('--limit', type=int, default=0, help='只处理前 N 帧')
    a = ap.parse_args()

    info = probe(a.video)
    print(f'{os.path.basename(a.video)}: {info.width}x{info.height} @{info.fps:.2f}fps '
          f'{info.n_frames} 帧 -> 裁剪 {info.crop}² · 窗口 {info.window_frames} 帧')

    models = load_models(a.ckpt_dir)
    pred = GazePredictor(models, steps=a.steps, cfg=a.cfg)

    t0 = time.time()
    if a.stride or a.limit:
        # 兼容旧滑动窗口调试路径
        from gazepipe.video import read_window
        starts = list(iter_windows(info, a.stride or None, a.limit))
        total = (starts[-1] + info.window_frames) if starts else 0
        traj = np.full((total, 2), np.nan, np.float32)
        done = 0
        for f0 in starts:
            frames = read_window(info, f0)
            if frames is None:
                print(f'  窗口 @{f0} 解码不完整,跳过')
                continue
            traj[f0:f0 + info.window_frames] = pred.predict_window(frames, info)
            done += 1
        stats = {'windows': done, 'tail_filled': 0, 'mode': 'legacy'}
    else:
        traj, stats = predict_full(pred, info)
        done = int(stats['windows'])
    el = time.time() - t0

    ok = np.isfinite(traj[:, 0])
    total = len(traj)
    print(f'完成 {done} 窗口 · {el:.1f}s '
          f'({el/max(done,1)*1000:.0f} ms/窗口 · {done*2.0/el:.2f}x 实时)'
          f'  mode={stats.get("mode", MODE_FULL)}'
          f'  tail_filled={stats.get("tail_filled", 0)}')
    print(f'轨迹 {int(ok.sum())}/{total} 帧有效 @ {info.fps:.0f}fps'
          f' (视频 {info.n_frames} 帧)')
    if ok.any():
        print(f'均值 {traj[ok].mean(0).round(3)} · 标准差 {traj[ok].std(0).round(3)}')

    if a.out:
        np.savez_compressed(a.out, traj=traj, fps=info.fps,
                            crop=info.crop, crop_offset=info.crop_offset,
                            steps=a.steps, video=a.video)
        print(f'saved -> {a.out}')

    if a.out_parquet:
        n = write_parquet(a.out_parquet, traj, info.crop, info.crop_offset,
                          info.fps, info.width, info.height,
                          episode_index=a.episode_index,
                          resample_hz=a.resample_hz or None)
        hz = a.resample_hz or info.fps
        print(f'saved -> {a.out_parquet}  ({n} 行 @ {hz:.0f}Hz, 像素坐标)')
        if a.resample_hz:
            print('  注意:插值只改采样率,两个真实预测点之间为直线,不增加信息')


if __name__ == '__main__':
    main()
