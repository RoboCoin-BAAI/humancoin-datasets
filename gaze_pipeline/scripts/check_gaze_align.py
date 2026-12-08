#!/usr/bin/env python
"""检查 eye_gaze_predict 与 info.json fps、输入视频帧数是否对齐。

对照三项:
  1. meta/info.json 里 features.eye_gaze_predict.fps
  2. 第一视角矫正视频的帧率与帧数（L1: head_left_rectified，L2: headband_left_rgb_rectified）
  3. data/.../eye_gaze_predict.parquet 的行数与时间戳间隔

默认要求 parquet 行数等于视频帧数(末窗补齐后)。旧数据若只有整窗覆盖、
缺尾帧,加 --allow-body-only 按 body_frames 判定。

用法:
    python scripts/check_gaze_align.py \\
        --session /share/project/liuyou/humancoin/data/guanglun_depth/batch_0000100/fe36673c...
    python scripts/check_gaze_align.py --batch batch_0000100 \\
        --root /share/project/liuyou/humancoin/data/guanglun_depth
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import av
import numpy as np
import pyarrow.parquet as pq

# 与 gazepipe.config.WINDOW_SEC 一致。只引用 gazepipe.layout，不加载模型。
WINDOW_SEC = 2.0

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from gazepipe.layout import is_dataset, iter_episode_videos, missing_video_reason

DEFAULT_ROOT = '/share/project/liuyou/humancoin/data/guanglun_depth'
OUT_NAME = 'eye_gaze_predict.parquet'
FEATURE_KEY = 'eye_gaze_predict'
COLUMNS = ('timestamp', 'episode_index', 'x', 'y')
FPS_ATOL = 1e-3
DT_RTOL = 1e-3
DT_ATOL = 1e-4


def probe_video(path: str) -> tuple[float, int]:
    """返回 (fps, n_frames)。逻辑对齐 gazepipe.video.probe。"""
    with av.open(path) as c:
        s = c.streams.video[0]
        fps = float(s.average_rate)
        n = int(s.frames or 0)
        if not n and s.duration is not None:
            n = int(float(s.duration * s.time_base) * fps)
        if not n and c.duration is not None:
            n = int(round(c.duration / av.time_base * fps))
        return fps, n


def window_frames_of(fps: float) -> int:
    # 与 gazepipe.video.VideoInfo.window_frames 一致 (N_INPUT_FRAMES=16)
    return max(int(round(WINDOW_SEC * fps)), 16)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description='检查 eye_gaze_predict 与 fps / 视频帧数对齐',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument('--root', default=DEFAULT_ROOT, help='数据根目录')
    ap.add_argument('--batch', nargs='+', default=None,
                    help='一个或多个 batch。可写序号如 100')
    ap.add_argument('--session', default=None, help='单个 session / 样本目录')
    ap.add_argument('--allow-body-only', action='store_true',
                    help='兼容旧结果:行数等于整窗覆盖帧数即可(允许末尾缺窗)')
    ap.add_argument('--out', default=None, help='可选 JSON 报告路径')
    args = ap.parse_args(argv)
    if bool(args.batch) == bool(args.session):
        ap.error('请指定 --batch 或 --session 之一')
    return args


def normalize_batches(root: str, tokens: list[str]) -> list[str]:
    found, seen = [], set()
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


def find_episodes(session_dir: str, batch: str = '') -> list[dict]:
    session = os.path.basename(session_dir.rstrip('/'))
    found = []
    for video, chunk, episode, episode_index, video_key in iter_episode_videos(session_dir):
        found.append({
            'batch': batch,
            'session': session,
            'session_dir': session_dir,
            'chunk': chunk,
            'episode': episode,
            'episode_index': episode_index,
            'video': video,
            'video_key': video_key,
            'parquet': os.path.join(
                session_dir, 'data', chunk, episode, OUT_NAME),
        })
    return found


def discover_batch(root: str, batch: str) -> list[dict]:
    batch_dir = os.path.join(root, batch)
    episodes = []
    try:
        names = sorted(os.listdir(batch_dir))
    except OSError as e:
        raise SystemExit(f'无法读取 {batch_dir}: {e}') from e
    for name in names:
        if not is_dataset(os.path.join(batch_dir, name)):
            continue
        session_dir = os.path.join(batch_dir, name)
        if os.path.isdir(session_dir):
            episodes.extend(find_episodes(session_dir, batch))
    return episodes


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


def feature_fps(info: dict | None, key: str) -> float | None:
    if not info:
        return None
    features = info.get('features')
    if not isinstance(features, dict):
        return None
    spec = features.get(key)
    if not isinstance(spec, dict) or 'fps' not in spec:
        return None
    try:
        fps = float(spec['fps'])
    except (TypeError, ValueError):
        return None
    return fps if fps > 0 else None


def expected_covered_frames(video_frames: int, window_frames: int) -> int:
    """与 predict_l1 不重叠整窗写出一致的覆盖帧数。"""
    if video_frames < window_frames or window_frames <= 0:
        return 0
    return (video_frames // window_frames) * window_frames


def issue(code: str, message: str, **extra) -> dict:
    item = {'code': code, 'message': message}
    item.update(extra)
    return item


def check_episode(ep: dict, allow_body_only: bool) -> dict:
    issues: list[dict] = []
    notes: list[dict] = []
    detail: dict = {
        'video_fps': None,
        'video_frames': None,
        'info_gaze_fps': None,
        'info_video_fps': None,
        'info_top_fps': None,
        'parquet_rows': None,
        'parquet_dt_mean': None,
        'parquet_implied_fps': None,
        'window_frames': None,
        'expected_rows': None,
        'body_frames': None,
        'uncovered_frames': None,
    }

    info, info_err = load_info(ep['session_dir'])
    if info_err:
        issues.append(issue('info', info_err))
    else:
        gaze_fps = feature_fps(info, FEATURE_KEY)
        video_key = ep.get('video_key')
        video_feat_fps = feature_fps(info, video_key) if video_key else None
        top_fps = None
        try:
            top_fps = float(info.get('fps')) if info.get('fps') is not None else None
        except (TypeError, ValueError):
            top_fps = None
        detail['info_gaze_fps'] = gaze_fps
        detail['info_video_fps'] = video_feat_fps
        detail['info_top_fps'] = top_fps
        if gaze_fps is None:
            issues.append(issue(
                'feature_fps',
                f'meta/info.json 缺少 features.{FEATURE_KEY}.fps',
            ))

    try:
        video_fps, video_frames = probe_video(ep['video'])
    except Exception as e:
        issues.append(issue(
            'video', f'无法读取视频: {type(e).__name__}: {e}', path=ep['video']))
        return _result(ep, False, issues, notes, detail)

    window_frames = window_frames_of(video_fps)
    body = expected_covered_frames(int(video_frames), int(window_frames))
    detail['video_fps'] = float(video_fps)
    detail['video_frames'] = int(video_frames)
    detail['window_frames'] = int(window_frames)
    detail['body_frames'] = body
    detail['expected_rows'] = body if allow_body_only else int(video_frames)
    detail['uncovered_frames'] = int(video_frames) - body

    if detail['info_gaze_fps'] is not None:
        if abs(detail['info_gaze_fps'] - detail['video_fps']) > FPS_ATOL:
            issues.append(issue(
                'fps_mismatch',
                f'info {FEATURE_KEY}.fps={detail["info_gaze_fps"]} '
                f'与视频 fps={detail["video_fps"]} 不一致',
                info_fps=detail['info_gaze_fps'],
                video_fps=detail['video_fps'],
            ))
        if detail['info_video_fps'] is not None and (
            abs(detail['info_gaze_fps'] - detail['info_video_fps']) > FPS_ATOL
        ):
            issues.append(issue(
                'fps_feature',
                f'info {FEATURE_KEY}.fps={detail["info_gaze_fps"]} '
                f'与 {ep.get("video_key")}.fps={detail["info_video_fps"]} 不一致',
            ))

    path = ep['parquet']
    if not os.path.isfile(path):
        issues.append(issue('missing', f'缺少 {OUT_NAME}', path=path))
        return _result(ep, False, issues, notes, detail)

    try:
        table = pq.read_table(path)
    except Exception as e:
        issues.append(issue('read', f'无法读取 parquet: {type(e).__name__}: {e}'))
        return _result(ep, False, issues, notes, detail)

    missing_cols = [c for c in COLUMNS if c not in table.column_names]
    if missing_cols:
        issues.append(issue('schema', f"缺少列 {', '.join(missing_cols)}"))
        return _result(ep, False, issues, notes, detail)

    ts = np.asarray(table.column('timestamp').to_numpy(), dtype=np.float64)
    rows = int(len(ts))
    detail['parquet_rows'] = rows
    if rows == 0:
        issues.append(issue('empty', 'parquet 行数为 0'))
        return _result(ep, False, issues, notes, detail)

    if rows >= 2 and np.isfinite(ts).all():
        dt = np.diff(ts)
        dt_mean = float(dt.mean())
        detail['parquet_dt_mean'] = dt_mean
        if dt_mean > 0:
            detail['parquet_implied_fps'] = 1.0 / dt_mean
        ref_fps = detail['info_gaze_fps'] or detail['video_fps']
        if ref_fps and dt_mean > 0:
            expect_dt = 1.0 / float(ref_fps)
            if not np.isclose(dt_mean, expect_dt, rtol=DT_RTOL, atol=DT_ATOL):
                issues.append(issue(
                    'dt',
                    f'时间戳平均间隔 {dt_mean:.6f}s 与 1/fps={expect_dt:.6f}s 不一致',
                    dt_mean=dt_mean,
                    expect_dt=expect_dt,
                ))
            bad = ~np.isclose(dt, expect_dt, rtol=DT_RTOL, atol=DT_ATOL)
            if bad.any():
                issues.append(issue(
                    'dt_jitter',
                    f'{int(bad.sum())} 处相邻时间戳偏离 1/fps',
                    count=int(bad.sum()),
                    max_dt=float(dt.max()),
                    min_dt=float(dt.min()),
                ))
        if (dt <= 0).any():
            issues.append(issue('time', '时间戳存在非递增'))

    expected = detail['expected_rows']
    if expected == 0 or (body == 0 and detail['video_frames'] > 0):
        issues.append(issue(
            'short',
            f'视频仅 {detail["video_frames"]} 帧，短于一个 '
            f'{WINDOW_SEC:g}s 窗口 ({detail["window_frames"]} 帧)',
        ))
    elif rows != expected:
        issues.append(issue(
            'frames',
            f'parquet 行数 {rows} != 预期 {expected} '
            f'(视频 {detail["video_frames"]} 帧，整窗覆盖 {body})',
            parquet_rows=rows,
            expected_rows=expected,
            video_frames=detail['video_frames'],
            body_frames=body,
            window_frames=detail['window_frames'],
        ))
    elif allow_body_only and detail['uncovered_frames']:
        notes.append(issue(
            'tail',
            f'末尾 {detail["uncovered_frames"]} 帧未写入(allow-body-only)',
            uncovered_frames=detail['uncovered_frames'],
            window_sec=WINDOW_SEC,
        ))

    return _result(ep, not issues, issues, notes, detail)


def _result(ep: dict, ok: bool, issues: list[dict], notes: list[dict],
            detail: dict) -> dict:
    return {
        'batch': ep.get('batch', ''),
        'session': ep['session'],
        'chunk': ep['chunk'],
        'episode': ep['episode'],
        'episode_index': ep['episode_index'],
        'video': ep['video'],
        'parquet': ep['parquet'],
        'ok': ok,
        'issues': issues,
        'notes': notes,
        **detail,
    }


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


def print_result(row: dict) -> None:
    tag = 'OK' if row['ok'] else 'FAIL'
    print(
        f"[{tag}] {row['session']}/{row['chunk']}/{row['episode']}  "
        f"video_frames={row['video_frames']} parquet_rows={row['parquet_rows']} "
        f"expected={row['expected_rows']}  "
        f"info_fps={row['info_gaze_fps']} video_fps={row['video_fps']} "
        f"implied_fps={row['parquet_implied_fps']}",
        flush=True,
    )
    for item in row['issues']:
        print(f"  ! {item['code']}: {item['message']}", flush=True)
    for item in row['notes']:
        print(f"  - {item['code']}: {item['message']}", flush=True)


def main(argv=None) -> int:
    args = parse_args(argv)
    root = os.path.abspath(args.root)

    if args.session:
        session_dir = os.path.abspath(args.session)
        if not os.path.isdir(session_dir):
            raise SystemExit(f'session 不存在: {session_dir}')
        parent = os.path.basename(os.path.dirname(session_dir))
        batch = parent if parent.startswith('batch_') else ''
        episodes = find_episodes(session_dir, batch)
        if not episodes:
            raise SystemExit(f'{missing_video_reason()}: {session_dir}')
    else:
        if not os.path.isdir(root):
            raise SystemExit(f'数据根目录不存在: {root}')
        episodes = []
        for batch in normalize_batches(root, args.batch):
            episodes.extend(discover_batch(root, batch))
        if not episodes:
            raise SystemExit('未找到任何 episode')

    results = [check_episode(ep, args.allow_body_only) for ep in episodes]
    failed = 0
    for row in results:
        print_result(row)
        if not row['ok']:
            failed += 1

    print(
        f'合计 episode {len(results)}，通过 {len(results) - failed}，失败 {failed}',
        flush=True,
    )
    if args.out:
        payload = {
            'root': root,
            'allow_body_only': args.allow_body_only,
            'summary': {
                'episodes': len(results),
                'ok': len(results) - failed,
                'failed': failed,
            },
            'episodes': results,
        }
        out = os.path.abspath(args.out)
        atomic_write_json(out, payload)
        print(f'报告 {out}', flush=True)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
