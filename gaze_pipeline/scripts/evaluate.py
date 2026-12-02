#!/usr/bin/env python
"""在带真值的 LeRobot 数据集上评测眼动预测,并与无信息基线对比。

用法:
    python scripts/evaluate.py --dataset /path/to/L3-001-... --steps 5
    python scripts/evaluate.py --dataset_root /path/to/L3 --n_sessions 12
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gazepipe import GazePredictor, load_models, probe, read_window
from gazepipe.config import DEFAULT_CFG, DEFAULT_STEPS
from gazepipe.dataset import gaze_at_frames, list_episodes, to_normalized
from gazepipe.metrics import center_prior, constant_prior, l2_errors, summarize


def collect(roots, models, args):
    P, G, V, SID = [], [], [], []
    pred = GazePredictor(models, steps=args.steps, cfg=args.cfg)
    t0 = time.time()
    for si, root in enumerate(roots):
        n_win = 0
        for ep in list_episodes(root):
            if not ep.has_gaze or not os.path.exists(ep.video_path):
                continue
            info = probe(ep.video_path)
            nw = info.window_frames
            for f0 in range(0, ep.length - nw + 1, args.stride or nw):
                if n_win >= args.max_win:
                    break
                g_px = gaze_at_frames(ep, f0, nw)
                if g_px is None:
                    continue
                gt, valid = to_normalized(g_px, info.crop, info.crop_offset)
                if valid.sum() < nw // 2:
                    continue
                frames = read_window(info, f0)
                if frames is None:
                    continue
                P.append(pred.predict_window(frames, info))
                G.append(gt)
                V.append(valid)
                SID.append(si)
                n_win += 1
        print(f'[{si+1}/{len(roots)}] {os.path.basename(root)[:30]} '
              f'累计 {len(P)} 窗口 ({time.time()-t0:.0f}s)', flush=True)
    return (np.stack(P), np.stack(G), np.stack(V), np.array(SID))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', help='单个 session 目录')
    ap.add_argument('--dataset_root', help='包含多个 session 的父目录')
    ap.add_argument('--n_sessions', type=int, default=12)
    ap.add_argument('--ckpt_dir', default='ckpt')
    ap.add_argument('--steps', type=int, default=DEFAULT_STEPS)
    ap.add_argument('--cfg', type=float, default=DEFAULT_CFG)
    ap.add_argument('--stride', type=int, default=0)
    ap.add_argument('--max_win', type=int, default=12, help='每 session 窗口上限')
    ap.add_argument('--out', default='eval.json')
    a = ap.parse_args()

    if a.dataset:
        roots = [a.dataset.rstrip('/')]
    elif a.dataset_root:
        roots = [p.rstrip('/') for p in
                 sorted(glob.glob(os.path.join(a.dataset_root, '*/')))][:a.n_sessions]
    else:
        ap.error('需指定 --dataset 或 --dataset_root')

    models = load_models(a.ckpt_dir)
    P, G, V, SID = collect(roots, models, a)
    print(f'\n窗口 {len(P)} · session {len(np.unique(SID))} · 有效帧 {int(V.sum())}')

    err = l2_errors(P, G, V)
    cen = center_prior(G, V)

    # 常量基线必须用独立拟合集,否则是用答案预测答案
    uq = np.unique(SID)
    res = {'model': summarize(err), 'center_prior': summarize(cen)}
    if len(uq) >= 2:
        half = len(uq) // 2
        fit, test = np.isin(SID, uq[:half]), np.isin(SID, uq[half:])
        pt = G[fit][V[fit]].mean(0)
        e_m = l2_errors(P[test], G[test], V[test])
        e_c = constant_prior(G[test], pt, V[test])
        res['holdout'] = {'model': summarize(e_m), 'constant_prior': summarize(e_c),
                          'constant_point': pt.tolist(),
                          'n_fit_sessions': half, 'n_test_sessions': len(uq) - half}

    print(f"\n{'方案':<22}{'mean px':>10}{'median':>9}{'hit@120':>10}")
    print(f"{'模型 steps=' + str(a.steps):<22}{res['model']['mean_px']:>10.1f}"
          f"{res['model']['median_px']:>9.1f}{res['model']['hit_120px']*100:>9.1f}%")
    print(f"{'画面中心(无信息)':<22}{res['center_prior']['mean_px']:>10.1f}"
          f"{res['center_prior']['median_px']:>9.1f}{res['center_prior']['hit_120px']*100:>9.1f}%")
    if 'holdout' in res:
        h = res['holdout']
        print(f"\n留出集({h['n_test_sessions']} session):")
        print(f"  模型 {h['model']['mean_px']:.1f} px · "
              f"常量基线 {h['constant_prior']['mean_px']:.1f} px")
        better = h['model']['mean_px'] < h['constant_prior']['mean_px']
        print(f"  -> 模型{'优于' if better else '劣于'}无信息基线")

    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(dict(datasets=roots, steps=a.steps, cfg=a.cfg, n_windows=len(P),
                   results=res), open(a.out, 'w'), indent=2, ensure_ascii=False)
    print(f'\nsaved -> {a.out}')


if __name__ == '__main__':
    main()
