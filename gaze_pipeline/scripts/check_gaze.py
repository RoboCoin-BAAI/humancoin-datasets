#!/usr/bin/env python
"""检查 eye_gaze_predict.parquet 的缺帧、越界、静止和跳变。

不改数据，也不加载模型。输出应与视频帧数对齐；末尾相对 total_frames
仍有缺口则判失败（应用末窗补齐后不应再缺）。

    python scripts/check_gaze.py --batch batch_0000001
    python scripts/check_gaze.py --session /path/to/cp_0001_session_...
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import deque

import numpy as np
import pyarrow.parquet as pq

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from gazepipe.layout import is_dataset, image_size, iter_episode_videos, missing_video_reason

DEFAULT_ROOT = '/share/project/liuyou/humancoin/data/L1_lerobot'
OUT_NAME = 'eye_gaze_predict.parquet'
FEATURE_KEY = 'eye_gaze_predict'
QC_NAME = 'gaze_qc.json'
WINDOW_SEC = 2.0
COLUMNS = ('timestamp', 'episode_index', 'x', 'y')


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description='质检 eye_gaze_predict.parquet',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument('--root', default=DEFAULT_ROOT, help='L1_lerobot 根目录')
    ap.add_argument('--batch', nargs='+', default=None,
                    help='一个或多个 batch。可重复传入、逗号分隔，或只写序号如 1')
    ap.add_argument('--session', default=None, help='单个 session 目录')
    ap.add_argument('--out', default=None, help='报告路径。省略则写到 batch 的 _batch_logs 或 session 目录')
    ap.add_argument('--still-sec', type=float, default=WINDOW_SEC,
                    help='连续这么久、位移极差低于 --still-px 则判为静止')
    ap.add_argument('--still-px', type=float, default=3.0, help='静止判定的像素极差')
    ap.add_argument('--jump-px', type=float, default=400.0,
                    help='相邻帧位移超过该值记一条警告，不影响通过')
    ap.add_argument('--oob-max', type=int, default=50,
                    help='超出画面的点数不超过该值则通过')
    args = ap.parse_args(argv)
    if bool(args.batch) == bool(args.session):
        ap.error('请指定 --batch 或 --session 之一')
    if args.still_sec <= 0 or args.still_px < 0 or args.jump_px <= 0 or args.oob_max < 0:
        ap.error('阈值必须为正，--still-px 和 --oob-max 可以为 0')
    return args


def normalize_batches(root: str, tokens: list[str]) -> list[str]:
    found = []
    seen = set()
    for token in tokens:
        for part in token.split(','):
            name = part.strip().rstrip('/')
            if not name:
                continue
            if os.path.isabs(name):
                name = os.path.basename(name)
            if re.fullmatch(r'\d+', name):
                name = f'batch_{int(name):07d}'
            if not name.startswith('batch_'):
                raise SystemExit(f'无法识别的 batch: {part.strip()}')
            path = os.path.join(root, name)
            if not os.path.isdir(path):
                raise SystemExit(f'batch 不存在: {path}')
            if name not in seen:
                seen.add(name)
                found.append(name)
    if not found:
        raise SystemExit('没有有效的 batch')
    return found


def atomic_write_json(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    tmp = f'{path}.partial.{os.getpid()}'
    try:
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise


def find_episodes(session_dir: str, batch: str) -> list[dict]:
    """有矫正视频的 episode。没有视频的 session 由调用方跳过。"""
    session = os.path.basename(session_dir.rstrip('/'))
    found = []
    for _video, chunk, episode, episode_index, video_key in iter_episode_videos(session_dir):
        found.append({
            'batch': batch,
            'session': session,
            'session_dir': session_dir,
            'chunk': chunk,
            'episode': episode,
            'episode_index': episode_index,
            'video_key': video_key,
            'path': os.path.join(session_dir, 'data', chunk, episode, OUT_NAME),
        })
    return found


def discover_batch(root: str, batch: str) -> tuple[list[dict], list[dict]]:
    batch_dir = os.path.join(root, batch)
    episodes = []
    skipped = []
    try:
        names = sorted(os.listdir(batch_dir))
    except OSError as e:
        raise SystemExit(f'无法读取 {batch_dir}: {e}') from e
    for session in names:
        if not is_dataset(os.path.join(batch_dir, session)):
            continue
        session_dir = os.path.join(batch_dir, session)
        if not os.path.isdir(session_dir):
            continue
        found = find_episodes(session_dir, batch)
        if not found:
            skipped.append({'session': session, 'reason': missing_video_reason()})
            continue
        episodes.extend(found)
    return episodes, skipped


def load_info(session_dir: str) -> tuple[dict | None, str | None]:
    path = os.path.join(session_dir, 'meta', 'info.json')
    if not os.path.isfile(path):
        return None, f'缺少 meta/info.json: {path}'
    try:
        with open(path, encoding='utf-8') as f:
            info = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        return None, f'无法读取 {path}: {e}'
    if not isinstance(info, dict):
        return None, f'info.json 不是对象: {path}'
    return info, None


def fps_of(info: dict | None) -> float:
    if not info:
        return 30.0
    try:
        gaze = (info.get('features') or {}).get(FEATURE_KEY) or {}
        fps = float(gaze.get('fps', info.get('fps', 30.0)))
    except (TypeError, ValueError):
        return 30.0
    return fps if fps > 0 else 30.0


def longest_still(x: np.ndarray, y: np.ndarray, limit: float) -> tuple[int, int]:
    """最长一段里 x、y 极差都小于 limit 的样本数和起点。"""
    n = len(x)
    if n == 0:
        return 0, 0
    max_x, min_x = deque(), deque()
    max_y, min_y = deque(), deque()
    left = 0
    best = 1
    best_i = 0

    def push(dq, values, right, keep_greater: bool) -> None:
        while dq and ((values[dq[-1]] <= values[right]) if keep_greater
                      else (values[dq[-1]] >= values[right])):
            dq.pop()
        dq.append(right)

    def pop(dq, left_i: int) -> None:
        if dq and dq[0] == left_i:
            dq.popleft()

    for right in range(n):
        push(max_x, x, right, True)
        push(min_x, x, right, False)
        push(max_y, y, right, True)
        push(min_y, y, right, False)
        while left <= right and (
            x[max_x[0]] - x[min_x[0]] >= limit
            or y[max_y[0]] - y[min_y[0]] >= limit
        ):
            pop(max_x, left)
            pop(min_x, left)
            pop(max_y, left)
            pop(min_y, left)
            left += 1
        span = right - left + 1
        if span > best:
            best = span
            best_i = left
    return best, best_i


def issue(code: str, level: str, message: str, **extra) -> dict:
    item = {'code': code, 'level': level, 'message': message}
    item.update(extra)
    return item


def check_episode(ep: dict, still_sec: float, still_px: float, jump_px: float,
                   oob_max: int) -> dict:
    info, info_err = load_info(ep['session_dir'])
    fps = fps_of(info)
    step = 1.0 / fps
    gap_limit = 1.5 * step
    issues = []
    notes = []
    rows = 0

    if info_err:
        issues.append(issue('info', 'fail', info_err))
    elif FEATURE_KEY not in (info.get('features') or {}):
        issues.append(issue(
            'feature', 'fail',
            f'meta/info.json 未登记 {FEATURE_KEY}',
        ))

    path = ep['path']
    if not os.path.isfile(path):
        issues.append(issue('missing', 'fail', f'缺少 {OUT_NAME}'))
        return _result(ep, rows, fps, issues, notes)

    try:
        table = pq.read_table(path)
    except Exception as e:
        issues.append(issue('read', 'fail', f'无法读取 parquet: {type(e).__name__}: {e}'))
        return _result(ep, rows, fps, issues, notes)

    missing_cols = [c for c in COLUMNS if c not in table.column_names]
    if missing_cols:
        issues.append(issue('schema', 'fail', f"缺少列 {', '.join(missing_cols)}"))
        return _result(ep, table.num_rows, fps, issues, notes)

    ts = np.asarray(table.column('timestamp').to_numpy(), dtype=np.float64)
    episode_index = np.asarray(table.column('episode_index').to_numpy())
    x = np.asarray(table.column('x').to_numpy(), dtype=np.float64)
    y = np.asarray(table.column('y').to_numpy(), dtype=np.float64)
    rows = int(len(ts))
    if rows == 0:
        issues.append(issue('empty', 'fail', '行数为 0'))
        return _result(ep, rows, fps, issues, notes)

    finite = np.isfinite(ts) & np.isfinite(x) & np.isfinite(y)
    if not finite.all():
        issues.append(issue(
            'nan', 'fail', f'{int((~finite).sum())} 行含 NaN 或 Inf',
            count=int((~finite).sum()),
        ))

    if not np.all(episode_index == ep['episode_index']):
        issues.append(issue(
            'episode_index', 'fail',
            f"episode_index 与文件名 {ep['episode_index']} 不一致",
        ))

    if finite.all() and rows >= 2:
        dt = np.diff(ts)
        backward = dt <= 1e-9
        if backward.any():
            issues.append(issue(
                'time', 'fail',
                f'{int(backward.sum())} 处时间戳不递增',
                count=int(backward.sum()),
            ))
        holes = dt > gap_limit
        if holes.any():
            issues.append(issue(
                'gap', 'fail',
                f'{int(holes.sum())} 处间隔超过 {gap_limit:.4f}s，最大 {float(dt.max()):.4f}s',
                count=int(holes.sum()),
                max_s=round(float(dt.max()), 6),
            ))
        disp = np.hypot(np.diff(x), np.diff(y))
        n_jump = int((disp > jump_px).sum())
        if n_jump:
            notes.append(issue(
                'jump', 'warn',
                f'{n_jump} 处相邻帧位移超过 {jump_px:g} px，最大 {float(disp.max()):.1f} px',
                count=n_jump,
                max_px=round(float(disp.max()), 3),
            ))

    if finite.all() and ts[0] > gap_limit:
        issues.append(issue(
            'lead', 'fail',
            f'起始时间 {float(ts[0]):.4f}s，开头缺帧',
            start_s=round(float(ts[0]), 6),
        ))

    if finite.all() and info and isinstance(info.get('total_frames'), (int, float)) and info['total_frames'] > 0:
        video_s = float(info['total_frames']) / fps
        uncovered = video_s - (float(ts[-1]) + step)
        if uncovered > gap_limit:
            issues.append(issue(
                'tail', 'fail',
                f'末尾 {uncovered:.2f}s 没有预测，应与视频帧数对齐',
                uncovered_s=round(uncovered, 4),
            ))
        elif uncovered < -step:
            issues.append(issue(
                'overlong', 'fail',
                f'轨迹比 total_frames 长 {-uncovered:.2f}s',
                extra_s=round(-uncovered, 4),
            ))

    video_key = ep.get('video_key')
    size = image_size(info, video_key) if info else None
    if size is None:
        notes.append(issue(
            'bounds', 'info',
            f'没有 {video_key or "矫正视频"} 的宽高，跳过越界检查',
        ))
    elif finite.all():
        height, width = size
        excess_x = np.maximum(np.maximum(-x, x - (width - 1)), 0)
        excess_y = np.maximum(np.maximum(-y, y - (height - 1)), 0)
        excess = np.maximum(excess_x, excess_y)
        n_out = int((excess > 0).sum())
        if n_out > oob_max:
            issues.append(issue(
                'oob', 'fail',
                f'{n_out} 点超出 {width}x{height}（允许 {oob_max} 点），最大超出 {float(excess.max()):.1f} px',
                count=n_out,
                max_px=round(float(excess.max()), 3),
                allowed=oob_max,
                width=width,
                height=height,
            ))
        elif n_out:
            notes.append(issue(
                'oob', 'info',
                f'{n_out} 点超出 {width}x{height}，未超过允许的 {oob_max} 点',
                count=n_out,
                max_px=round(float(excess.max()), 3),
                allowed=oob_max,
                width=width,
                height=height,
            ))

    if finite.all():
        span, start = longest_still(x, y, still_px)
        duration = (span - 1) / fps if span >= 2 else 0.0
    else:
        span, start, duration = 0, 0, 0.0
    if duration + 1e-9 >= still_sec:
        issues.append(issue(
            'still', 'fail',
            f'从 {float(ts[start]):.2f}s 起有 {duration:.2f}s 位移极差小于 {still_px:g} px',
            start_s=round(float(ts[start]), 6),
            duration_s=round(duration, 4),
        ))

    return _result(ep, rows, fps, issues, notes)


def _result(ep: dict, rows: int, fps: float, issues: list[dict], notes: list[dict]) -> dict:
    return {
        'session': ep['session'],
        'chunk': ep['chunk'],
        'episode': ep['episode'],
        'episode_index': ep['episode_index'],
        'path': ep['path'],
        'rows': rows,
        'fps': fps,
        'ok': not issues,
        'issues': issues,
        'notes': notes,
    }


def check_episodes(episodes: list[dict], still_sec: float, still_px: float,
                   jump_px: float, oob_max: int) -> list[dict]:
    results = []
    for ep in episodes:
        results.append(check_episode(ep, still_sec, still_px, jump_px, oob_max))
    return results


def summarize(results: list[dict], skipped: list[dict]) -> dict:
    failed = [r for r in results if not r['ok']]
    return {
        'episodes': len(results),
        'failed': len(failed),
        'ok': len(results) - len(failed),
        'skipped': len(skipped),
    }


def print_results(title: str, results: list[dict], skipped: list[dict]) -> None:
    summary = summarize(results, skipped)
    print(
        f"{title}: episode {summary['episodes']}，失败 {summary['failed']}，"
        f"通过 {summary['ok']}，无矫正视频 {summary['skipped']}",
        flush=True,
    )
    if skipped:
        shown = ', '.join(item['session'] for item in skipped[:8])
        more = '' if len(skipped) <= 8 else f' 等 {len(skipped)} 个'
        print(f'  跳过: {shown}{more}', flush=True)
    for row in results:
        if row['ok']:
            continue
        detail = '；'.join(item['message'] for item in row['issues'])
        print(f"  {row['session']}/{row['chunk']}/{row['episode']}  {detail}", flush=True)


def report_payload(batch: str, root: str, results: list[dict], skipped: list[dict],
                   args) -> dict:
    return {
        'batch': batch,
        'root': root,
        'still_sec': args.still_sec,
        'still_px': args.still_px,
        'jump_px': args.jump_px,
        'oob_max': args.oob_max,
        'summary': summarize(results, skipped),
        'skipped': skipped,
        'episodes': results,
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    root = os.path.abspath(args.root)
    groups = []
    if args.session:
        session_dir = os.path.abspath(args.session)
        if not os.path.isdir(session_dir):
            raise SystemExit(f'session 不存在: {session_dir}')
        parent = os.path.basename(os.path.dirname(session_dir))
        batch = parent if parent.startswith('batch_') else ''
        episodes = find_episodes(session_dir, batch)
        skipped = []
        if not episodes:
            skipped.append({
                'session': os.path.basename(session_dir),
                'reason': missing_video_reason(),
            })
        groups.append((batch or os.path.basename(session_dir), episodes, skipped, session_dir))
    else:
        if not os.path.isdir(root):
            raise SystemExit(f'数据根目录不存在: {root}')
        for batch in normalize_batches(root, args.batch):
            episodes, skipped = discover_batch(root, batch)
            groups.append((batch, episodes, skipped, os.path.join(root, batch)))

    failed = 0
    combined = []
    for batch, episodes, skipped, base in groups:
        results = check_episodes(
            episodes, args.still_sec, args.still_px, args.jump_px, args.oob_max,
        )
        print_results(batch, results, skipped)
        payload = report_payload(batch, root, results, skipped, args)
        combined.append(payload)
        failed += payload['summary']['failed']
        if args.out is None:
            if args.session:
                path = os.path.join(base, QC_NAME)
            else:
                path = os.path.join(base, '_batch_logs', QC_NAME)
            atomic_write_json(path, payload)
            print(f'报告 {path}', flush=True)

    if args.out:
        body = combined[0] if len(combined) == 1 else {'root': root, 'batches': combined}
        atomic_write_json(os.path.abspath(args.out), body)
        print(f'报告 {os.path.abspath(args.out)}', flush=True)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
