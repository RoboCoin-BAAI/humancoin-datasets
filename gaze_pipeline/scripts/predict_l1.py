#!/usr/bin/env python
"""按 batch 对 L1 / L2 lerobot 做眼动预测。

输入是各 session 的 videos/<chunk>/<video_key>/episode_*.mp4。
L1 用 observation.images.head_left_rectified，
L2 用 observation.images.headband_left_rgb_rectified。
目录名见 gazepipe.layout.SESSION_RE。
有这路视频就预测；_batch_status 为 failed 但数据已在（常见是重跑时
Output already exists）的 session 也会预测。
结果写到该 session 的 data/<chunk>/episode_<id>/eye_gaze_predict.parquet，
并在 meta/info.json 的 features 里登记 eye_gaze_predict，否则 LeRobot
按 data_path 的 {feature_key}.parquet 对不上这个文件。
每个 batch 在 _batch_logs/gaze_out.json 记录已经完成的 session 名。

单个 batch，使用 4 张显卡（进程数按显存、内存、CPU 自动吃满）:

    python scripts/predict_l1.py --batch batch_0000001 --gpus 4

多个 batch:

    python scripts/predict_l1.py --batch batch_0000001 batch_0000002 --gpus 8
    python scripts/predict_l1.py --batch batch_0000001,batch_0000002 --gpu-ids 0,1
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from collections import defaultdict, deque
from dataclasses import dataclass

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from gazepipe.layout import is_dataset, iter_episode_videos, missing_video_reason

DEFAULT_ROOT = '/share/project/liuyou/humancoin/data/L1_lerobot'
OUT_NAME = 'eye_gaze_predict.parquet'
FEATURE_KEY = 'eye_gaze_predict'
GAZE_OUT_NAME = 'gaze_out.json'

# 与 README 的批量预算一致。改这些数会改变自动开多少进程。
PER_PROC_VRAM_GIB = 15.84
PER_PROC_RAM_GIB = 31.0
PER_PROC_CORES = 4
MAX_PROCS_PER_GPU = 4

CKPT_FILES = ('encoder.jit', 'checkpoint-main.pth', 'checkpoint-gaze.pth')
LOAD_TIMEOUT_S = 1800


@dataclass(frozen=True)
class GpuInfo:
    index: int
    total: float
    free: float
    name: str


def model_defaults():
    """读 gazepipe.config 的默认步数，不经过包初始化（避免在父进程加载 torch）。"""
    import importlib.util
    path = os.path.join(REPO, 'gazepipe', 'config.py')
    spec = importlib.util.spec_from_file_location('_gazepipe_config', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return int(mod.DEFAULT_STEPS), float(mod.DEFAULT_CFG)


def parse_args(argv=None):
    steps0, cfg0 = model_defaults()
    ap = argparse.ArgumentParser(
        description='按 batch 做眼动预测，并写 _batch_logs/gaze_out.json',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument('--root', default=DEFAULT_ROOT, help='L1_lerobot 根目录')
    ap.add_argument('--batch', nargs='+', required=True,
                    help='一个或多个 batch。可重复传入、逗号分隔，或只写序号如 1')
    ap.add_argument('--gpus', type=int, default=None,
                    help='使用的显卡张数，按空闲显存从高到低选取。省略则用全部可见卡')
    ap.add_argument('--gpu-ids', default=None,
                    help='指定显卡编号，如 0,2,3。与 --gpus 互斥')
    ap.add_argument('--workers', type=int, default=0,
                    help='进程总数上限。0 表示在显存、内存、CPU 允许的范围内自动吃满')
    ap.add_argument('--ckpt_dir', default=os.path.join(REPO, 'ckpt'))
    ap.add_argument('--steps', type=int, default=steps0)
    ap.add_argument('--cfg', type=float, default=cfg0)
    ap.add_argument('--overwrite', action='store_true',
                    help='已有 eye_gaze_predict.parquet 时重算')
    ap.add_argument('--dry-run', action='store_true',
                    help='只统计任务和进程计划，不加载模型、不写结果')
    ap.add_argument('--sessions-file', help='JSON list of selected absolute session paths')
    args = ap.parse_args(argv)
    args.sessions = None
    if args.sessions_file:
        try:
            with open(args.sessions_file, encoding='utf-8') as stream:
                selected = json.load(stream)
            if not isinstance(selected, list) or any(
                not isinstance(path, str) or not os.path.isabs(path) for path in selected
            ):
                raise ValueError('Expected a JSON list of absolute session paths')
            args.sessions = {os.path.realpath(path) for path in selected}
        except (OSError, ValueError) as exc:
            ap.error(str(exc))
    if args.gpus is not None and args.gpus <= 0:
        ap.error('--gpus 必须是正整数')
    if args.gpu_ids and args.gpus is not None:
        ap.error('请只指定 --gpus 或 --gpu-ids 之一')
    if args.workers < 0:
        ap.error('--workers 不能为负')
    if args.steps <= 0:
        ap.error('--steps 必须是正整数')
    return args


def parse_id_list(spec: str) -> list[int]:
    parts = [p.strip() for p in spec.split(',') if p.strip()]
    if not parts:
        raise SystemExit('--gpu-ids 为空')
    try:
        ids = [int(p) for p in parts]
    except ValueError as e:
        raise SystemExit(f'无法解析 --gpu-ids {spec}') from e
    if any(i < 0 for i in ids):
        raise SystemExit('--gpu-ids 含有负数')
    if len(set(ids)) != len(ids):
        raise SystemExit(f'--gpu-ids 有重复: {spec}')
    return ids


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


def read_status(status_dir: str, session: str):
    path = os.path.join(status_dir, session + '.json')
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    return data.get('status')


def find_videos(session_dir: str) -> list[tuple[str, str, str, int, str]]:
    return list(iter_episode_videos(session_dir))


def discover_batch(root: str, batch: str, sessions=None):
    """返回 (episodes, skipped, status_not_done)。

    有矫正视频就纳入。status 不是 done 但仍有视频的数量单独返回，
    这类 session 大多是转换重跑时报 Output already exists，数据本身可用。
    episodes 尚未区分是否已有结果。
    """
    batch_dir = os.path.join(root, batch)
    status_dir = os.path.join(batch_dir, '_batch_status')
    episodes = []
    skipped = []
    status_not_done = 0
    try:
        names = sorted(os.listdir(batch_dir))
    except OSError as e:
        raise SystemExit(f'无法读取 {batch_dir}: {e}') from e
    for session in names:
        if sessions is not None and os.path.realpath(os.path.join(batch_dir, session)) not in sessions:
            continue
        if not is_dataset(os.path.join(batch_dir, session)):
            continue
        session_dir = os.path.join(batch_dir, session)
        if not os.path.isdir(session_dir):
            continue
        status = read_status(status_dir, session)
        videos = find_videos(session_dir)
        if not videos:
            reason = missing_video_reason()
            if status != 'done':
                reason += f'（_batch_status={status or "缺失"}）'
            skipped.append({'session': session, 'reason': reason})
            continue
        if status != 'done':
            status_not_done += 1
        for video, chunk, episode, episode_index, video_key in videos:
            episodes.append({
                'id': f'{batch}/{session}/{chunk}/{episode}',
                'batch': batch,
                'session': session,
                'chunk': chunk,
                'episode': episode,
                'episode_index': episode_index,
                'video': video,
                'video_key': video_key,
                'session_dir': session_dir,
                'out_path': os.path.join(session_dir, 'data', chunk, episode, OUT_NAME),
                'state': 'pending',
                'error': '',
                'on_disk': False,
            })
    return episodes, skipped, status_not_done


def output_ok(path: str) -> bool:
    """文件存在且至少有一行。完成与否见 classify / mark_existing。"""
    if not os.path.isfile(path):
        return False
    try:
        if os.path.getsize(path) < 64:
            return False
    except OSError:
        return False
    try:
        import pyarrow.parquet as pq
        return pq.read_metadata(path).num_rows > 0
    except Exception:
        return False


def parquet_num_rows(path: str) -> int | None:
    if not os.path.isfile(path):
        return None
    try:
        if os.path.getsize(path) < 64:
            return None
    except OSError:
        return None
    try:
        import pyarrow.parquet as pq
        rows = int(pq.read_metadata(path).num_rows)
    except Exception:
        return None
    return rows if rows > 0 else None


def classify_episode_mode(video: str, out_path: str, overwrite: bool) -> str:
    """返回 full / fill_tail / complete。父进程可用，不加载 torch。"""
    from gazepipe.predict_traj import (MODE_COMPLETE, MODE_FILL_TAIL, MODE_FULL,
                                       classify_output)
    from gazepipe.video import probe

    if overwrite:
        return MODE_FULL
    info = probe(video)
    return classify_output(out_path, info)


def gaze_feature_spec(fps: float, video_key: str) -> dict:
    """与 observation.relative_head_pose 一样：dtype/shape/names 描述数值列。"""
    return {
        'dtype': 'float32',
        'shape': [2],
        'names': ['x', 'y'],
        'fps': fps,
        'coordinate_frame': f'{video_key} pixels',
        'source': 'EgoM2P',
    }


def register_gaze_feature(session_dir: str, video_key: str, video: str) -> bool:
    """Register gaze using the same video clock as inference."""
    path = os.path.join(session_dir, 'meta', 'info.json')
    if not os.path.isfile(path):
        raise FileNotFoundError(f'缺少 meta/info.json: {path}')
    try:
        with open(path, encoding='utf-8') as f:
            info = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        raise ValueError(f'无法读取 {path}: {e}') from e
    if not isinstance(info, dict):
        raise ValueError(f'info.json 不是对象: {path}')
    features = info.get('features')
    if not isinstance(features, dict):
        raise ValueError(f'info.json 缺少 features: {path}')
    import av
    with av.open(str(video)) as container:
        fps = float(container.streams.video[0].average_rate)
    if not 0 < fps < float('inf'):
        raise ValueError(f'Invalid video FPS: {video}')
    if FEATURE_KEY in features:
        if features[FEATURE_KEY].get('fps') == fps:
            return False
        features[FEATURE_KEY]['fps'] = fps
    else:
        features[FEATURE_KEY] = gaze_feature_spec(fps, video_key)
    atomic_write_json(path, info)
    print(f'登记 {FEATURE_KEY} -> {path}', flush=True)
    return True


def register_ready_episodes(episodes: list[dict]) -> None:
    """磁盘上已有 parquet 的 episode，补登记 info.json。失败则不再视为完成。"""
    seen = set()
    for ep in episodes:
        if ep.get('state') != 'ok' or not ep.get('on_disk'):
            continue
        session_dir = ep['session_dir']
        if session_dir in seen:
            continue
        seen.add(session_dir)
        try:
            video_key = next(
                item['video_key'] for item in episodes
                if item['session_dir'] == session_dir and item.get('video_key'))
            register_gaze_feature(session_dir, video_key, ep['video'])
        except Exception as e:
            err = f'{type(e).__name__}: {e}'
            print(f"登记 info.json 失败 {ep['session']}  {err}", flush=True)
            for item in episodes:
                if item['session_dir'] == session_dir and item.get('state') == 'ok':
                    item['state'] = 'fail'
                    item['on_disk'] = False
                    item['error'] = err


def mark_existing(episodes: list[dict], overwrite: bool) -> list[dict]:
    """给已有结果打标。返回本次需要预测的 episode。

    行数已对齐视频 -> 跳过；仅缺末窗 -> fill_tail；其余 -> full。
    """
    from gazepipe.predict_traj import MODE_COMPLETE, MODE_FILL_TAIL, MODE_FULL

    pending = []
    for ep in episodes:
        ep['error'] = ''
        ep['mode'] = MODE_FULL
        try:
            mode = classify_episode_mode(ep['video'], ep['out_path'], overwrite)
        except Exception as e:
            ep['state'] = 'pending'
            ep['mode'] = MODE_FULL
            ep['on_disk'] = output_ok(ep['out_path'])
            ep['error'] = ''
            # probe 失败时仍入队，由 worker 报错
            pending.append(ep)
            print(f"分类失败，将全量重跑 {ep['id']}: {type(e).__name__}: {e}",
                  flush=True)
            continue
        ep['mode'] = mode
        if mode == MODE_COMPLETE:
            ep['state'] = 'ok'
            ep['on_disk'] = True
            continue
        ep['state'] = 'pending'
        ep['on_disk'] = mode == MODE_FILL_TAIL
        pending.append(ep)
        if mode == MODE_FILL_TAIL:
            rows = parquet_num_rows(ep['out_path'])
            print(f"补末窗 {ep['id']}  已有 {rows} 行", flush=True)
    return pending


def build_manifest(batch: str, root: str, episodes: list[dict], skipped: list[dict],
                   command: list[str]) -> dict:
    by_session = defaultdict(list)
    for ep in episodes:
        by_session[ep['session']].append(ep)
    sessions = []
    failed = []
    for session in sorted(by_session):
        eps = by_session[session]
        # pending(含 fill_tail) 未完成前不进 sessions；失败但旧文件仍在则保留
        if (eps and all(ep['on_disk'] for ep in eps)
                and not any(ep.get('state') == 'pending' for ep in eps)):
            sessions.append(session)
        for ep in eps:
            if ep['state'] == 'fail':
                failed.append({
                    'session': session,
                    'episode': f"{ep['chunk']}/{ep['episode']}",
                    'error': ep.get('error') or '',
                })
    failed.sort(key=lambda x: (x['session'], x['episode']))
    return {
        'batch': batch,
        'root': root,
        'sessions': sessions,
        'failed': failed,
        'skipped': skipped,
        'command': command,
    }


def atomic_write_json(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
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


def gaze_out_path(root: str, batch: str) -> str:
    return os.path.join(root, batch, '_batch_logs', GAZE_OUT_NAME)


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def acquire_batch_lock(batch_dir: str) -> str:
    logs = os.path.join(batch_dir, '_batch_logs')
    os.makedirs(logs, exist_ok=True)
    lockdir = os.path.join(logs, '.gaze_predict.lock')

    def _try():
        os.mkdir(lockdir)
        with open(os.path.join(lockdir, 'pid'), 'w', encoding='utf-8') as f:
            f.write(str(os.getpid()))

    try:
        _try()
    except FileExistsError:
        holder = _read_lock_pid(lockdir)
        if holder and _pid_alive(holder) and holder != os.getpid():
            raise SystemExit(
                f'{os.path.basename(batch_dir)} 已有眼动预测在运行 (pid {holder})')
        shutil.rmtree(lockdir, ignore_errors=True)
        try:
            _try()
        except FileExistsError as e:
            raise SystemExit(f'无法锁定 {lockdir}') from e
    return lockdir


def _read_lock_pid(lockdir: str):
    try:
        with open(os.path.join(lockdir, 'pid'), encoding='utf-8') as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def release_batch_lock(lockdir: str) -> None:
    holder = _read_lock_pid(lockdir)
    if holder not in (None, os.getpid()):
        return
    shutil.rmtree(lockdir, ignore_errors=True)


def mem_available_gib() -> float:
    with open('/proc/meminfo', encoding='utf-8') as f:
        for line in f:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) / (1024 * 1024)
    raise SystemExit('无法从 /proc/meminfo 读取 MemAvailable')


def nvidia_smi_bin() -> str | None:
    for cand in ('nvidia-smi', '/usr/bin/nvidia-smi', '/usr/local/bin/nvidia-smi'):
        if os.sep in cand:
            if os.path.isfile(cand) and os.access(cand, os.X_OK):
                return cand
        else:
            found = shutil.which(cand)
            if found:
                return found
    return None


def query_gpus() -> list[GpuInfo]:
    binary = nvidia_smi_bin()
    if not binary:
        raise SystemExit('找不到 nvidia-smi，无法查询显卡')
    try:
        proc = subprocess.run(
            [binary, '--query-gpu=index,memory.total,memory.free,name',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=60, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        raise SystemExit(f'nvidia-smi 执行失败: {e}') from e
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or '').strip()
        raise SystemExit(f'nvidia-smi 失败: {err}')
    gpus = []
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(',')]
        if len(parts) < 4:
            raise SystemExit(f'无法解析 nvidia-smi 输出: {line}')
        try:
            gpus.append(GpuInfo(
                index=int(parts[0]),
                total=float(parts[1]) / 1024.0,
                free=float(parts[2]) / 1024.0,
                name=','.join(parts[3:]).strip(),
            ))
        except ValueError as e:
            raise SystemExit(f'无法解析 nvidia-smi 输出: {line}') from e
    if not gpus:
        raise SystemExit('nvidia-smi 没有返回显卡')
    return gpus


def apply_visible_devices(gpus: list[GpuInfo]) -> list[GpuInfo]:
    spec = os.environ.get('CUDA_VISIBLE_DEVICES')
    if spec is None or not spec.strip():
        return list(gpus)
    if spec.strip().lower() in ('-1', 'none', 'void'):
        return []
    allow = []
    for part in spec.split(','):
        part = part.strip()
        if not part:
            continue
        if not part.isdigit():
            raise SystemExit(
                f'CUDA_VISIBLE_DEVICES={spec} 含非数字编号，请改用物理编号')
        allow.append(int(part))
    by_id = {g.index: g for g in gpus}
    chosen = []
    for idx in allow:
        if idx not in by_id:
            raise SystemExit(f'CUDA_VISIBLE_DEVICES 中的 GPU {idx} 不存在')
        chosen.append(by_id[idx])
    return chosen


def vram_slots(free_gib: float) -> int:
    free_gib += 1e-6
    if free_gib < PER_PROC_VRAM_GIB:
        return 0
    return min(MAX_PROCS_PER_GPU, int(free_gib // PER_PROC_VRAM_GIB))


def select_gpus(gpus: list[GpuInfo], mode: str, value) -> list[GpuInfo]:
    if not gpus:
        raise SystemExit('没有可用显卡')
    if mode == 'all':
        return list(gpus)
    if mode == 'ids':
        by_id = {g.index: g for g in gpus}
        chosen = []
        for idx in value:
            if idx not in by_id:
                have = [g.index for g in gpus]
                raise SystemExit(f'GPU {idx} 不在可用列表 {have}')
            chosen.append(by_id[idx])
        return chosen
    if value > len(gpus):
        raise SystemExit(f'要求 {value} 张显卡，当前只有 {len(gpus)} 张可用')
    ranked = sorted(gpus, key=lambda g: (-g.free, g.index))
    return sorted(ranked[:value], key=lambda g: g.index)


def spread_workers(caps: dict[int, int], total: int) -> list[int]:
    """在每张卡的槽位内均匀分配 total 个进程，返回每个进程对应的 GPU 编号。"""
    assigned = {gpu: 0 for gpu in caps}
    order = []
    for _ in range(total):
        cands = [gpu for gpu, cap in caps.items() if assigned[gpu] < cap]
        if not cands:
            break
        gpu = min(cands, key=lambda g: (assigned[g], -(caps[g] - assigned[g]), g))
        assigned[gpu] += 1
        order.append(gpu)
    return order


def limit_assignment(assignment: list[int], n_jobs: int) -> list[int]:
    """任务少于进程时按原计划的每卡配额缩减，避免空载进程占满显存。"""
    if n_jobs >= len(assignment):
        return list(assignment)
    if n_jobs <= 0:
        return []
    counts = defaultdict(int)
    for gpu in assignment:
        counts[gpu] += 1
    return spread_workers(dict(counts), n_jobs)


def plan_assignment(gpus: list[GpuInfo], mode: str, value, workers: int,
                    ram_gib: float, ncpu: int):
    chosen = select_gpus(gpus, mode, value)
    caps = {g.index: vram_slots(g.free) for g in chosen}
    vram_total = sum(caps.values())
    ram_cap = int(ram_gib // PER_PROC_RAM_GIB)
    cpu_cap = max(1, ncpu // PER_PROC_CORES)
    limit = min(vram_total, ram_cap, cpu_cap)
    if limit < 1:
        detail = ', '.join(
            f'{g.index} 空闲 {g.free:.1f}/{g.total:.1f} GiB -> {caps[g.index]} 进程'
            for g in chosen)
        bits = [detail]
        if vram_total < 1:
            bits.append(
                f'显存不够单进程的 {PER_PROC_VRAM_GIB} GiB'
                f'（每卡最多 {MAX_PROCS_PER_GPU} 个进程）')
        if ram_cap < 1:
            bits.append(f'可用内存 {ram_gib:.1f} GiB，单进程需要 {PER_PROC_RAM_GIB:.0f} GiB')
        raise SystemExit('无法启动进程: ' + '；'.join(bits))
    requested = workers if workers else None
    total = min(requested, limit) if requested else limit
    if total < 1:
        raise SystemExit('进程数为 0')
    assignment = spread_workers(caps, total)
    info = {
        'gpus': chosen,
        'caps': caps,
        'vram_total': vram_total,
        'ram_cap': ram_cap,
        'cpu_cap': cpu_cap,
        'limit': limit,
        'requested': requested,
        'assignment': assignment,
        'ram_gib': ram_gib,
        'ncpu': ncpu,
    }
    return assignment, info


def format_plan(info: dict) -> str:
    counts = defaultdict(int)
    for gpu in info['assignment']:
        counts[gpu] += 1
    gpu_bits = []
    for g in info['gpus']:
        gpu_bits.append(
            f"GPU {g.index} {g.name} 空闲 {g.free:.1f}/{g.total:.1f} GiB，"
            f"槽位 {info['caps'][g.index]}，启动 {counts[g.index]}")
    head = (
        f"进程 {len(info['assignment'])} 个"
        f"（显存可容纳 {info['vram_total']}，内存可容纳 {info['ram_cap']}，"
        f"CPU 可容纳 {info['cpu_cap']}，上限 {info['limit']}"
    )
    if info['requested']:
        head += f"，--workers {info['requested']}"
    head += '）'
    budget = (f'单进程预算 {PER_PROC_VRAM_GIB} GiB 显存 / '
              f'{PER_PROC_RAM_GIB:.0f} GiB 内存 / {PER_PROC_CORES} 核，'
              f"每卡最多 {MAX_PROCS_PER_GPU} 个进程")
    return head + '\n' + budget + '\n' + '\n'.join(gpu_bits)


def checkpoints_ready(ckpt_dir: str) -> bool:
    for name in CKPT_FILES:
        path = os.path.join(ckpt_dir, name)
        if not (os.path.isfile(path) and os.path.getsize(path) > 0):
            return False
    return True


def ensure_ckpt(ckpt_dir: str) -> str:
    ckpt_dir = os.path.abspath(ckpt_dir)
    if checkpoints_ready(ckpt_dir):
        return ckpt_dir
    from gazepipe.loader import ensure_checkpoints
    return ensure_checkpoints(ckpt_dir)


def _bind_cores(worker_index: int) -> None:
    if not hasattr(os, 'sched_getaffinity'):
        return
    cpus = sorted(os.sched_getaffinity(0))
    if not cpus:
        return
    n = min(PER_PROC_CORES, len(cpus))
    start = (worker_index * PER_PROC_CORES) % len(cpus)
    chosen = {cpus[(start + i) % len(cpus)] for i in range(n)}
    os.sched_setaffinity(0, chosen)


def predict_episode(pred, job: dict) -> dict:
    from gazepipe.predict_traj import MODE_FILL_TAIL, MODE_FULL, write_prediction
    from gazepipe.video import probe

    video = job['video']
    out_path = job['out_path']
    mode = job.get('mode') or MODE_FULL
    info = probe(video)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp = out_path + '.partial'
    t0 = time.time()
    try:
        stats = write_prediction(
            tmp, pred, info, mode,
            episode_index=int(job['episode_index']),
            existing_parquet=out_path if mode == MODE_FILL_TAIL else None)
        os.replace(tmp, out_path)
    except Exception:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise
    seconds = time.time() - t0
    return {
        'mode': stats.get('mode', mode),
        'windows': int(stats.get('windows', 0)),
        'body_windows': int(stats.get('body_windows', 0)),
        'tail_filled': int(stats.get('tail_filled', 0)),
        'seconds': seconds,
        'rows': int(stats['rows']),
    }


def _worker(worker_index: int, gpu: int, inbox, result_q, cfg: dict) -> None:
    """子进程入口。必须先限制可见显卡，再导入 torch。"""
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    os.environ['OMP_NUM_THREADS'] = str(PER_PROC_CORES)
    os.environ['MKL_NUM_THREADS'] = str(PER_PROC_CORES)
    os.environ['OPENBLAS_NUM_THREADS'] = str(PER_PROC_CORES)
    os.environ['NUMEXPR_NUM_THREADS'] = str(PER_PROC_CORES)
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    try:
        _bind_cores(worker_index)
        if REPO not in sys.path:
            sys.path.insert(0, REPO)
        import torch
        torch.set_num_threads(PER_PROC_CORES)
        from gazepipe import GazePredictor, load_models
        models = load_models(cfg['ckpt'], device='cuda')
        pred = GazePredictor(models, steps=cfg['steps'], cfg=cfg['cfg'])
    except Exception:
        result_q.put({
            'event': 'fatal',
            'worker': worker_index,
            'gpu': gpu,
            'error': traceback.format_exc(),
        })
        return
    result_q.put({'event': 'ready', 'worker': worker_index, 'gpu': gpu})
    while True:
        job = inbox.get()
        if job is None:
            result_q.put({'event': 'bye', 'worker': worker_index, 'gpu': gpu})
            return
        try:
            stats = predict_episode(pred, job)
            result_q.put({
                'event': 'ok',
                'worker': worker_index,
                'gpu': gpu,
                'id': job['id'],
                **stats,
            })
        except Exception as e:
            result_q.put({
                'event': 'fail',
                'worker': worker_index,
                'gpu': gpu,
                'id': job['id'],
                'error': f'{type(e).__name__}: {e}',
            })
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def _job_view(ep: dict) -> dict:
    return {
        'id': ep['id'],
        'video': ep['video'],
        'out_path': ep['out_path'],
        'episode_index': ep['episode_index'],
        'mode': ep.get('mode', 'full'),
    }


def run_pool(assignment: list[int], pending: list[dict], cfg: dict, on_done) -> None:
    import multiprocessing as mp
    import queue
    ctx = mp.get_context('spawn')
    result_q = ctx.Queue()
    inboxes = []
    procs = []
    for i, gpu in enumerate(assignment):
        inbox = ctx.Queue()
        proc = ctx.Process(
            target=_worker,
            name=f'gaze-gpu{gpu}-{i}',
            args=(i, gpu, inbox, result_q, cfg),
        )
        proc.start()
        inboxes.append(inbox)
        procs.append(proc)

    todo = deque(pending)
    by_id = {ep['id']: ep for ep in pending}
    attempts = {ep['id']: 0 for ep in pending}
    unresolved = set(by_id)
    running = {}
    alive = set(range(len(procs)))
    ready = set()

    def submit_next(i: int) -> None:
        """空闲 worker 继续领任务。没有任务时让它阻塞，以便接手重试。"""
        if i not in alive or i in running or not procs[i].is_alive():
            return
        if not todo:
            return
        ep = todo.popleft()
        attempts[ep['id']] += 1
        running[i] = ep['id']
        inboxes[i].put(_job_view(ep))

    def fail_left(reason: str) -> None:
        while todo:
            ep = todo.popleft()
            if ep['id'] in unresolved:
                unresolved.discard(ep['id'])
                on_done(ep['id'], 'fail', reason, None)
        for job_id in list(running.values()):
            if job_id in unresolved:
                unresolved.discard(job_id)
                on_done(job_id, 'fail', reason, None)
        running.clear()

    def handle(msg: dict) -> None:
        event = msg['event']
        worker = msg['worker']
        if event == 'ready':
            ready.add(worker)
            print(f"模型就绪  GPU {msg['gpu']}  worker {worker}", flush=True)
            return
        if event == 'fatal':
            raise SystemExit(
                f"GPU {msg['gpu']} worker {worker} 加载模型失败:\n{msg['error']}")
        if event == 'bye':
            alive.discard(worker)
            running.pop(worker, None)
            return
        if event not in ('ok', 'fail'):
            return
        job_id = msg['id']
        if running.get(worker) == job_id:
            running.pop(worker, None)
        if job_id not in unresolved:
            return
        unresolved.discard(job_id)
        if event == 'ok':
            on_done(job_id, 'ok', '', msg)
        else:
            on_done(job_id, 'fail', msg.get('error') or '预测失败', msg)
        if worker in alive:
            submit_next(worker)

    def drain() -> None:
        while True:
            try:
                handle(result_q.get_nowait())
            except queue.Empty:
                return

    def reclaim_dead() -> None:
        drain()
        for i in list(alive):
            if procs[i].is_alive():
                continue
            alive.discard(i)
            job_id = running.pop(i, None)
            print(f'worker {i} 退出 code={procs[i].exitcode}', flush=True)
            if job_id and job_id in unresolved:
                if attempts[job_id] < 2:
                    print(f'重试 {job_id}', flush=True)
                    todo.appendleft(by_id[job_id])
                else:
                    unresolved.discard(job_id)
                    on_done(job_id, 'fail', 'worker 退出', None)
        if not alive and unresolved:
            fail_left('没有存活的 worker')
            return
        for i in list(alive):
            if i not in running:
                submit_next(i)

    try:
        deadline = time.time() + LOAD_TIMEOUT_S
        while len(ready) < len(procs):
            if time.time() >= deadline:
                raise SystemExit('模型加载超时')
            timeout = max(0.1, min(5.0, deadline - time.time()))
            try:
                handle(result_q.get(timeout=timeout))
            except queue.Empty:
                dead = [i for i in alive if not procs[i].is_alive() and i not in ready]
                if dead:
                    codes = ', '.join(f'{i}:exit={procs[i].exitcode}' for i in dead)
                    raise SystemExit(f'worker 在加载模型时退出 ({codes})')
            except SystemExit:
                raise

        for i in range(len(procs)):
            submit_next(i)

        while unresolved:
            try:
                handle(result_q.get(timeout=15))
            except queue.Empty:
                reclaim_dead()
            except SystemExit:
                raise
            if not alive and unresolved:
                fail_left('没有存活的 worker')
    finally:
        for inbox in inboxes:
            try:
                inbox.put_nowait(None)
            except Exception:
                pass
        # 读掉子进程退出前塞进队列的消息，否则 join 可能被队列缓冲拖住。
        deadline = time.time() + 30
        while time.time() < deadline and any(p.is_alive() for p in procs):
            try:
                result_q.get(timeout=0.2)
            except queue.Empty:
                pass
        for proc in procs:
            proc.join(timeout=5)
        for proc in procs:
            if proc.is_alive():
                proc.terminate()
        for proc in procs:
            proc.join(timeout=5)


def gpu_mode(args):
    if args.gpu_ids:
        return 'ids', parse_id_list(args.gpu_ids)
    if args.gpus is not None:
        return 'count', args.gpus
    return 'all', None


def print_discovery(batch: str, episodes: list[dict], pending: list[dict],
                    skipped: list[dict], status_not_done: int) -> None:
    already = sum(1 for ep in episodes if ep.get('state') == 'ok' and ep['on_disk'])
    fill_n = sum(1 for ep in pending if ep.get('mode') == 'fill_tail')
    full_n = len(pending) - fill_n
    print(
        f'{batch}: episode {len(episodes)}，待预测 {len(pending)}'
        f'（全量 {full_n}，补末窗 {fill_n}），'
        f'已对齐跳过 {already}，无矫正视频 {len(skipped)}，'
        f'legacy status missing/non-done: {status_not_done} (input layout verified; prediction enabled)',
        flush=True)
    if skipped:
        shown = ', '.join(item['session'] for item in skipped[:8])
        more = '' if len(skipped) <= 8 else f' 等 {len(skipped)} 个'
        print(f'  跳过: {shown}{more}', flush=True)


def main(argv=None) -> int:
    args = parse_args(argv)
    root = os.path.abspath(args.root)
    if not os.path.isdir(root):
        raise SystemExit(f'数据根目录不存在: {root}')
    batches = normalize_batches(root, args.batch)
    command = list(sys.argv if argv is None else ['predict_l1.py', *argv])

    print(f'根目录 {root}', flush=True)
    print(f"batch {' '.join(batches)}", flush=True)

    if args.dry_run:
        total_pending = 0
        for batch in batches:
            episodes, skipped, status_not_done = discover_batch(root, batch, args.sessions)
            pending = mark_existing(episodes, args.overwrite)
            print_discovery(batch, episodes, pending, skipped, status_not_done)
            total_pending += len(pending)
            manifest = build_manifest(batch, root, episodes, skipped, command)
            print(f"  完成后 gaze_out.json 将包含 {len(manifest['sessions'])} 个已有结果的 session"
                  f"，另有 {len(pending)} 个待预测", flush=True)
        print(f'待预测合计 {total_pending}', flush=True)
        try:
            gpus = apply_visible_devices(query_gpus())
            _assignment, info = plan_assignment(
                gpus, *gpu_mode(args), args.workers, mem_available_gib(),
                os.cpu_count() or 1)
            if 0 < total_pending < len(info['assignment']):
                info['assignment'] = limit_assignment(info['assignment'], total_pending)
            print(format_plan(info), flush=True)
        except SystemExit as e:
            print(f'进程计划未生成: {e}', flush=True)
        return 0

    locks = []
    try:
        for batch in batches:
            locks.append(acquire_batch_lock(os.path.join(root, batch)))
        grouped = {}
        pending = []
        for batch in batches:
            episodes, skipped, status_not_done = discover_batch(root, batch, args.sessions)
            todo = mark_existing(episodes, args.overwrite)
            grouped[batch] = {
                'episodes': episodes,
                'skipped': skipped,
            }
            pending.extend(todo)
            print_discovery(batch, episodes, todo, skipped, status_not_done)
            register_ready_episodes(episodes)

        if not pending:
            failed = 0
            for batch in batches:
                group = grouped[batch]
                manifest = build_manifest(
                    batch, root, group['episodes'], group['skipped'], command)
                atomic_write_json(gaze_out_path(root, batch), manifest)
                failed += len(manifest['failed'])
                print(
                    f"{batch}: gaze_out.json 记录 {len(manifest['sessions'])} 个 session，"
                    f"失败 {len(manifest['failed'])}，跳过 {len(manifest['skipped'])}",
                    flush=True)
            print('没有需要预测的 episode，已更新 gaze_out.json', flush=True)
            return 1 if failed else 0

        gpus = apply_visible_devices(query_gpus())
        ckpt = ensure_ckpt(args.ckpt_dir)
        print(f'权重 {ckpt}', flush=True)
        assignment, info = plan_assignment(
            gpus, *gpu_mode(args), args.workers, mem_available_gib(),
            os.cpu_count() or 1)
        if len(pending) < len(assignment):
            assignment = limit_assignment(assignment, len(pending))
            info['assignment'] = assignment
        print(format_plan(info), flush=True)
        for batch in batches:
            group = grouped[batch]
            atomic_write_json(
                gaze_out_path(root, batch),
                build_manifest(batch, root, group['episodes'], group['skipped'],
                               command))
        by_id = {ep['id']: ep for ep in pending}
        done_n = 0
        total_n = len(pending)

        def on_done(job_id: str, state: str, error: str, msg) -> None:
            nonlocal done_n
            ep = by_id[job_id]
            ep['state'] = state
            ep['error'] = error
            if state == 'ok':
                try:
                    register_gaze_feature(ep['session_dir'], ep['video_key'], ep['video'])
                except Exception as e:
                    ep['state'] = 'fail'
                    ep['on_disk'] = False
                    ep['error'] = f'{type(e).__name__}: {e}'
                    print(f"失败 {job_id}  {ep['error']}", flush=True)
                else:
                    ep['on_disk'] = True
                    done_n += 1
                    seconds = float(msg['seconds']) if msg else 0.0
                    windows = int(msg['windows']) if msg else 0
                    rows = int(msg['rows']) if msg else 0
                    mode = (msg or {}).get('mode') or ep.get('mode') or 'full'
                    tail = int((msg or {}).get('tail_filled') or 0)
                    rate = windows * 2.0 / seconds if seconds > 0 else 0.0
                    if mode == 'fill_tail':
                        detail = f'补末窗 +{tail} 帧'
                    else:
                        detail = f'{windows} 窗口'
                        if tail:
                            detail += f'(含末窗 +{tail})'
                    print(
                        f"完成 {done_n}/{total_n} {job_id}  [{mode}] {detail}  "
                        f"{seconds:.1f}s ({rate:.2f}x 实时)  {rows} 行  -> {ep['out_path']}",
                        flush=True)
            else:
                ep['on_disk'] = output_ok(ep['out_path'])
                print(f'失败 {job_id}  {error}', flush=True)
            batch = ep['batch']
            group = grouped[batch]
            atomic_write_json(
                gaze_out_path(root, batch),
                build_manifest(batch, root, group['episodes'], group['skipped'],
                               command))

        cfg = {'ckpt': ckpt, 'steps': args.steps, 'cfg': args.cfg}
        run_pool(assignment, pending, cfg, on_done)
        failed = sum(1 for ep in pending if ep['state'] == 'fail')
        for batch in batches:
            group = grouped[batch]
            manifest = build_manifest(
                batch, root, group['episodes'], group['skipped'], command)
            path = gaze_out_path(root, batch)
            atomic_write_json(path, manifest)
            print(
                f"{batch}: gaze_out.json 记录 {len(manifest['sessions'])} 个 session，"
                f"失败 {len(manifest['failed'])}，跳过 {len(manifest['skipped'])}  -> {path}",
                flush=True)
        return 1 if failed else 0
    finally:
        for lockdir in locks:
            release_batch_lock(lockdir)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print('\n已中断。已完成的 session 已写入各自的 gaze_out.json', flush=True)
        sys.exit(130)
