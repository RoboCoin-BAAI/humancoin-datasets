#!/usr/bin/env python
"""把眼动预测叠加到视频上,导出 MP4。

两种模式:
    --dataset 指定 LeRobot 数据集 -> 同时画真值(黑)与预测(红),并显示逐帧 L2
    不指定                        -> 只画预测(红)

用法:
    python scripts/render.py --video a.mp4 --out vis.mp4
    python scripts/render.py --video eye.mp4 --dataset /path/to/L3-001-... --out cmp.mp4
"""
import argparse
import os
import sys

import av
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gazepipe import GazePredictor, iter_windows, load_models, probe, read_window
from gazepipe.config import DEFAULT_STEPS
from gazepipe.dataset import gaze_at_frames, list_episodes, to_normalized

C_GT = (20, 20, 20)        # BGR 黑 = 真值
C_PRED = (60, 60, 240)     # BGR 红 = 预测
C_LINK = (160, 160, 160)


def draw_trail(img, seq, i, color, sc, trail):
    pts = seq[max(i - trail, 0):i + 1]
    pts = pts[np.isfinite(pts[:, 0])]
    if len(pts) < 2:
        return
    xy = (pts * sc).astype(np.int32)
    for k in range(1, len(xy)):
        al = k / len(xy)
        cv2.line(img, tuple(xy[k - 1]), tuple(xy[k]),
                 tuple(int(255 - (255 - v) * al) for v in color), 2, cv2.LINE_AA)


def draw_point(img, p, color, sc, r=12):
    if not np.isfinite(p).all():
        return
    q = (p * sc).astype(int)
    cv2.circle(img, tuple(q), r, color, 2, cv2.LINE_AA)
    cv2.circle(img, tuple(q), 3, color, -1, cv2.LINE_AA)


def put(img, txt, xy, col, scale=0.45):
    cv2.putText(img, txt, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(img, txt, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--dataset', help='LeRobot 数据集目录(提供真值对照)')
    ap.add_argument('--episode', type=int, default=0)
    ap.add_argument('--ckpt_dir', default='ckpt')
    ap.add_argument('--steps', type=int, default=DEFAULT_STEPS)
    ap.add_argument('--out_size', type=int, default=600)
    ap.add_argument('--trail', type=int, default=12)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--crf', type=int, default=20)
    a = ap.parse_args()

    info = probe(a.video)
    nw = info.window_frames
    print(f'{info.width}x{info.height} @{info.fps:.2f}fps {info.n_frames} 帧 '
          f'-> 裁剪 {info.crop}² · 窗口 {nw} 帧')

    models = load_models(a.ckpt_dir)
    predictor = GazePredictor(models, steps=a.steps)

    starts = list(iter_windows(info, None, a.limit))
    total = (starts[-1] + nw) if starts else 0
    pred = np.full((total, 2), np.nan, np.float32)
    gt = np.full((total, 2), np.nan, np.float32)

    ep = None
    if a.dataset:
        eps = [e for e in list_episodes(a.dataset) if e.index == a.episode]
        ep = eps[0] if eps and eps[0].has_gaze else None
        if ep is None:
            print('  未找到真值,仅渲染预测')

    print('推理中...')
    for f0 in starts:
        frames = read_window(info, f0)
        if frames is None:
            continue
        pred[f0:f0 + nw] = predictor.predict_window(frames, info)
        if ep is not None:
            g_px = gaze_at_frames(ep, f0, nw)
            if g_px is not None:
                gt[f0:f0 + nw] = to_normalized(g_px, info.crop, info.crop_offset)[0]

    sz = a.out_size
    sc = float(sz)              # 归一化坐标 [0,1] -> 输出像素
    off = info.crop_offset

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or '.', exist_ok=True)
    cont = av.open(a.out, 'w')
    stream = cont.add_stream('libx264', rate=int(round(info.fps)))
    stream.width, stream.height = sz, sz
    stream.pix_fmt = 'yuv420p'
    stream.options = {'crf': str(a.crf), 'preset': 'medium'}

    errs, written = [], 0
    print(f'渲染 -> {a.out}')
    with av.open(a.video) as c:
        st = c.streams.video[0]
        tb = float(st.time_base)
        for fr in c.decode(video=0):
            gi = round(fr.pts * tb * info.fps)
            if gi >= total:
                break
            if gi < 0:
                continue
            img = fr.to_ndarray(format='bgr24')[off[1]:off[1] + info.crop,
                                                off[0]:off[0] + info.crop]
            img = cv2.resize(img, (sz, sz), interpolation=cv2.INTER_AREA)

            if ep is not None:
                draw_trail(img, gt, gi, C_GT, sc, a.trail)
            draw_trail(img, pred, gi, C_PRED, sc, a.trail)

            p, g = pred[gi], gt[gi]
            if np.isfinite(p).all() and np.isfinite(g).all():
                cv2.line(img, tuple((g * sc).astype(int)), tuple((p * sc).astype(int)),
                         C_LINK, 1, cv2.LINE_AA)
                e = float(np.linalg.norm(p - g) * info.crop)
                errs.append(e)
            else:
                e = float('nan')
            if ep is not None:
                draw_point(img, g, C_GT, sc)
            draw_point(img, p, C_PRED, sc)

            put(img, f't={gi/info.fps:5.2f}s  f{gi:04d}', (10, 24), (240, 240, 240))
            put(img, f'steps={a.steps}', (10, 46), C_PRED)
            put(img, 'o pred (EgoM2P)', (10, 68), C_PRED, 0.42)
            if ep is not None:
                put(img, 'o GT (eye_gaze)', (10, 88), (40, 40, 40), 0.42)
                if np.isfinite(e):
                    put(img, f'L2 = {e:4.0f} px', (10, 110), (60, 200, 220), 0.42)

            for pk in stream.encode(av.VideoFrame.from_ndarray(img, format='bgr24')):
                cont.mux(pk)
            written += 1
    for pk in stream.encode():
        cont.mux(pk)
    cont.close()

    print(f'完成 {written} 帧 @{info.fps:.0f}fps')
    if errs:
        print(f'渲染区间 mean L2 = {np.mean(errs):.0f} px · median {np.median(errs):.0f} px')


if __name__ == '__main__':
    main()
