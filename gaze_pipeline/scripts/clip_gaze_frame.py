#!/usr/bin/env python
"""把已有 eye_gaze_predict.parquet 中超出画面的点收到画面边缘。

按 session 的 meta/info.json 里矫正画面宽高裁剪 x、y。
时间戳、episode_index 和行数不变。没有任何点越界的文件不重写。

    python scripts/clip_gaze_frame.py --root /path/to/L1_lerobot_wait_publish
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from gazepipe.export import SCHEMA, clip_to_frame
from gazepipe.layout import image_size

OUT_NAME = 'eye_gaze_predict.parquet'


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description='把已有注视点收到画面内')
    ap.add_argument('--root', required=True, help='含 batch_* 的数据集根目录')
    return ap.parse_args(argv)


def session_info_path(parquet_path: str) -> str | None:
    directory = os.path.dirname(parquet_path)
    for _ in range(6):
        path = os.path.join(directory, 'meta', 'info.json')
        if os.path.isfile(path):
            return path
        parent = os.path.dirname(directory)
        if parent == directory:
            break
        directory = parent
    return None


def iter_parquets(root: str):
    for dirpath, _dirnames, filenames in os.walk(root):
        if OUT_NAME in filenames:
            yield os.path.join(dirpath, OUT_NAME)


def clip_file(path: str) -> tuple[str, int]:
    """返回 (status, clipped_points)。status 为 rewritten / unchanged / skipped。"""
    info_path = session_info_path(path)
    if info_path is None:
        print(f'跳过 {path}: 找不到 meta/info.json', flush=True)
        return 'skipped', 0
    try:
        with open(info_path, encoding='utf-8') as f:
            info = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f'跳过 {path}: 无法读取 info.json: {e}', flush=True)
        return 'skipped', 0
    size = image_size(info)
    if size is None:
        print(f'跳过 {path}: info.json 没有矫正画面宽高', flush=True)
        return 'skipped', 0
    height, width = size
    try:
        table = pq.read_table(path, columns=['timestamp', 'episode_index', 'x', 'y'])
    except Exception as e:
        print(f'跳过 {path}: 无法读取 parquet: {e}', flush=True)
        return 'skipped', 0
    x = table.column('x').to_numpy().astype(np.float64)
    y = table.column('y').to_numpy().astype(np.float64)
    outside = (np.isfinite(x) & ((x < 0) | (x > width - 1))) | (
        np.isfinite(y) & ((y < 0) | (y > height - 1))
    )
    n_out = int(outside.sum())
    if n_out == 0:
        return 'unchanged', 0
    xc, yc = clip_to_frame(x, y, width, height)
    ts = table.column('timestamp').to_numpy()
    episode = table.column('episode_index').to_numpy()
    out = pa.Table.from_arrays([
        pa.array(ts, type=pa.float64()),
        pa.array(episode, type=pa.int64()),
        pa.array(xc, type=pa.float32()),
        pa.array(yc, type=pa.float32()),
    ], schema=SCHEMA)
    if out.num_rows != table.num_rows:
        print(f'跳过 {path}: 行数变化 {table.num_rows} -> {out.num_rows}', flush=True)
        return 'skipped', 0
    pq.write_table(out, path, compression='snappy', version='2.6')
    return 'rewritten', n_out


def main(argv=None) -> int:
    args = parse_args(argv)
    root = os.path.abspath(args.root)
    scanned = rewritten = unchanged = skipped = points = 0
    for path in iter_parquets(root):
        scanned += 1
        status, n_out = clip_file(path)
        if status == 'rewritten':
            rewritten += 1
            points += n_out
            print(f'改写 {path}: {n_out} 点收到画面内', flush=True)
        elif status == 'unchanged':
            unchanged += 1
        else:
            skipped += 1
    print(
        f'扫描 {scanned}，改写 {rewritten}，未改 {unchanged}，跳过 {skipped}，'
        f'共 {points} 点收到画面内',
        flush=True,
    )
    return 0 if skipped == 0 else 1


if __name__ == '__main__':
    raise SystemExit(main())
