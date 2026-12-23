"""Run downloaded GPU batches through depth, hands, gaze and verified publication."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from humancoin_datasets.upload_data.ks3 import atomic_json
from humancoin_datasets.download_data.base.batch import batch_name


@contextmanager
def lock(path):
    import fcntl
    with path.open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def commands(args, batch):
    source = args.data_root / batch
    depth = [args.python, '-u', '-m', 'humancoin_datasets.lerobot_fast_foundation_depth.L1.run',
             '--source', source, '--model-root', args.depth_model_root, '--ckpt', args.depth_ckpt,
             '--gpus', args.gpu, '--scale', args.scale, '--output-scale', args.output_scale, '--num-frames', 'auto',
             '--batch-size', args.depth_batch_size, '--hevc12-preset', args.depth_preset,
             '--skip-existing',
             '--encode-threads', args.encode_threads, '--encode-frame-threads', args.encode_frame_threads, '--cpu-threads', args.cpu_threads,
             '--ffmpeg', args.ffmpeg, '--no-save-vis']
    hands = [args.hand_python, '-u', '-m', 'humancoin_datasets.lerobot_hand_pose.base.run',
             '--source', source, '--model-root', args.hand_model_root, '--gpus', args.gpu,
             '--workers-per-gpu', args.hand_workers_per_gpu,
             '--window-batch-size', args.hand_window_batch_size, '--precision', args.hand_precision,
             '--ffmpeg', args.ffmpeg]
    if args.hand_model == 'orion':
        hands = [args.orion_python, '-u', '-m', 'humancoin_datasets.lerobot_hand_pose.base.run_orion',
                 '--source', source, '--gpus', args.gpu, '--workers-per-gpu', args.hand_workers_per_gpu,
                 '--batch-size', args.hand_window_batch_size]
    gaze = [args.gaze_python, '-u', args.gaze_root / 'scripts/predict_l1.py',
            '--root', args.data_root, '--batch', batch, '--gpu-ids', args.gpu,
            '--workers', args.gaze_workers, '--steps', args.gaze_steps]
    upload = [args.python, '-u', '-m', 'humancoin_datasets.upload_data_gpu.base.batch',
              '--source', args.source, '--batch-id', batch, '--data-root', args.data_root,
              '--gaze-python', args.gaze_python, '--gaze-root', args.gaze_root,
              '--ffmpeg', args.ffmpeg, '--ks3-tool', args.ks3_tool, '--ks3-config', args.ks3_config,
              '--apply']
    if args.delete_local:
        upload.append('--delete-local')
    if args.hand_model == 'orion':
        upload.append('--require-stereo-hands')
    if args.skip_depth:
        upload.append('--skip-depth')
    return {
        'download': [args.python, '-u', '-m', 'humancoin_datasets.download_data_gpu.base.batch',
                     '--source', args.source, '--batch-id', batch, '--output-dir', args.data_root,
                     '--jobs', args.jobs, '--ks3-tool', args.ks3_tool, '--ks3-config', args.ks3_config],
        **({'rgb': [args.python, '-u', '-m', 'scripts.jingdong.reencode_rgb',
                    '--source', source, '--ffmpeg', args.ffmpeg]}
           if args.reencode_rgb else {}),
        **({} if args.skip_depth else {'depth': depth}),
        'hand': hands, 'gaze': gaze,
        'gaze_check': [args.gaze_python, args.gaze_root / 'scripts/check_gaze.py',
                       '--root', args.data_root, '--batch', batch],
        'gaze_align': [args.gaze_python, args.gaze_root / 'scripts/check_gaze_align.py',
                       '--root', args.data_root, '--batch', batch],
        'publish': upload,
    }


def comparable(command):
    result = []
    iterator = iter(command)
    for token in iterator:
        if token == '--output-scale':
            value = next(iterator, None)
            if value is not None and float(value) != 1.0:
                result.extend((token, value))
            continue
        if token in ('--encode-threads', '--encode-frame-threads', '--hevc12-preset',
                     '--batch-size', '--window-batch-size', '--workers-per-gpu',
                     '--gpus', '--gpu-ids', '--workers', '--jobs', '--cpu-threads'):
            next(iterator, None)
        elif token != '--skip-existing':
            result.append(token)
    return result


def run_batch(args, batch, selected=None):
    directory = args.report_root / batch
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'state.json'
    jobs = {key: list(map(str, value)) for key, value in commands(args, batch).items()}
    signature = hashlib.sha256(json.dumps(jobs, sort_keys=True).encode()).hexdigest()
    with lock(directory / '.lock'):
        state = json.loads(path.read_text()) if path.exists() else {}
        if state and state.get('signature') != signature:
            previous = state.get('stages', {})
            download_only = (not (set(previous) - {'download'}) and
                             previous.get('download', {}).get('command') == jobs['download'])
            runtime_only = bool(previous) and ('rgb' not in jobs or 'rgb' in previous) and all(
                k in jobs and comparable(v.get('command', [])) == comparable(jobs[k])
                for k, v in previous.items())
            if not args.restart and not download_only and not runtime_only:
                changed = [k for k, v in previous.items() if
                           k not in jobs or comparable(v.get('command', [])) != comparable(jobs[k])]
                raise ValueError(f'Parameters changed for {batch} in stages {changed}; '
                                 'use --restart only if intentionally replacing existing results')
            if not download_only and not runtime_only:
                state = {}
            else:
                print(f'{batch}: updated runtime parameters; retaining completed work', flush=True)
        if args.restart and (selected is None or 'download' in selected):
            state = {}
        state.update(batch=batch, signature=signature)
        stages = state.setdefault('stages', {})
        if state.get('status') == 'done':
            print(f'REUSE {batch}: complete', flush=True)
            return True
        for stage, command in jobs.items():
            if selected is not None and stage not in selected:
                continue
            if stages.get(stage, {}).get('status') == 'done':
                print(f'REUSE {batch}: {stage}', flush=True)
                continue
            # Rerunning an upstream stage invalidates successful downstream stages too.
            downstream = list(jobs)[list(jobs).index(stage) + 1:]
            for key in downstream:
                stages.pop(key, None)
            logfile = directory / (stage + '.log')
            record = dict(status='running', command=command, log=str(logfile),
                          started_at=datetime.now(timezone.utc).isoformat())
            stages[stage] = record
            state['status'] = 'running'
            atomic_json(path, state)
            print(f'{batch}: {stage}; log={logfile}', flush=True)
            with logfile.open('a', encoding='utf-8') as stream:
                result = subprocess.run(command, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT)
            record.update(status='done' if result.returncode == 0 else 'failed',
                          returncode=result.returncode, finished_at=datetime.now(timezone.utc).isoformat())
            atomic_json(path, state)
            if result.returncode:
                print(f'FAILED {batch}: {stage}; see {logfile}', flush=True)
                if stage == 'download' or args.hand_model == 'orion':
                    break
                # Later stages handle instances independently; publication verifies every instance.
        state['status'] = ('done' if all(stages.get(k, {}).get('status') == 'done' for k in jobs)
                           else 'failed' if any(v.get('status') == 'failed' for v in stages.values()) else 'pending')
        atomic_json(path, state)
        return all(stages.get(k, {}).get('status') == 'done' for k in (selected or jobs))


def overlapped(args, batches):
    """Bound transfers to one prefetched batch and one publishing batch."""
    compute = tuple(k for k in commands(args, batches[0]) if k not in ('download', 'publish'))
    failed = set()
    def execute(batch, selected):
        try:
            return run_batch(args, batch, selected)
        except Exception as error:
            print(f'FAILED {batch}: {error}', flush=True)
            return False
    with ThreadPoolExecutor(max_workers=1) as downloads, ThreadPoolExecutor(max_workers=1) as uploads:
        pending = downloads.submit(execute, batches[0], ('download',))
        publishing = None
        for index, batch in enumerate(batches):
            ready = pending.result()
            pending = (downloads.submit(execute, batches[index + 1], ('download',))
                       if index + 1 < len(batches) else None)
            if not ready:
                failed.add(batch)
                break
            if not execute(batch, compute):
                failed.add(batch)
                if args.hand_model == 'orion':
                    break
            if publishing is not None:
                old_batch, future = publishing
                if not future.result():
                    failed.add(old_batch)
                    # Retain current/prefetched batches and stop before accumulating more data.
                    print('Publication failed; stopping new batches to limit local disk usage', flush=True)
                    break
                publishing = None
            publishing = (batch, uploads.submit(execute, batch, ('publish',)))
        if publishing is not None:
            batch, future = publishing
            if not future.result():
                failed.add(batch)
    return int(bool(failed))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch-id', type=batch_name)
    p.add_argument('--start-batch', type=int)
    p.add_argument('--end-batch', type=int)
    p.add_argument('--source', default='ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/jingdong/jingdong_humancoin/')
    p.add_argument('--data-root', type=Path, default=Path.home() / 'data/jingdong_gpu')
    p.add_argument('--report-root', type=Path, default=Path.home() / 'logs/jingdong_gpu')
    p.add_argument('--python', default='/opt/ego/bin/python')
    p.add_argument('--hand-python', default='/opt/ego-hands/bin/python')
    p.add_argument('--hand-model', choices=['ego', 'orion'], default='ego')
    p.add_argument('--orion-python', default='/opt/orion/bin/python')
    p.add_argument('--skip-depth', action='store_true', help='Skip depth generation and validation with Orion')
    p.add_argument('--gaze-python', default='/opt/gaze/bin/python')
    p.add_argument('--gpu', default='0', help='Physical GPU IDs for all stages, e.g. 0,1,2')
    p.add_argument('--jobs', type=int, default=16)
    p.add_argument('--scale', type=float, default=0.4)
    p.add_argument('--output-scale', type=float, default=1.0)
    p.add_argument('--depth-batch-size', type=int, default=4)
    p.add_argument('--depth-preset', default='medium')
    p.add_argument('--encode-threads', type=int, default=8)
    p.add_argument('--encode-frame-threads', type=int, default=1)
    p.add_argument('--cpu-threads', type=int, default=2)
    model = REPO / 'third_party'
    p.add_argument('--depth-model-root', type=Path, default=model / 'Fast-FoundationStereo')
    p.add_argument('--depth-ckpt', type=Path, default=model / 'Fast-FoundationStereo/weights/23-36-37/model_best_bp2_serialize.pth')
    p.add_argument('--hand-model-root', type=Path, default=model / 'ego_hands_pose/video_reconstruction')
    p.add_argument('--hand-window-batch-size', type=int, default=1)
    p.add_argument('--hand-workers-per-gpu', type=int, default=1)
    p.add_argument('--hand-precision', choices=['auto', 'bf16', 'fp8'], default='auto')
    p.add_argument('--gaze-root', type=Path, default=REPO / 'gaze_pipeline')
    p.add_argument('--gaze-workers', type=int, default=0,
                   help='Total gaze process limit; 0 automatically sizes concurrency')
    p.add_argument('--gaze-steps', type=int, default=5)
    p.add_argument('--ffmpeg', default='/opt/ego/bin/ffmpeg')
    p.add_argument('--ks3-tool', default='/opt/ks3/ks3util-2.18')
    p.add_argument('--ks3-config', default='/opt/ks3/ks3util-config-team')
    p.add_argument('--reencode-rgb', action='store_true', help='Normalize rectified stereo RGB before inference')
    p.add_argument('--delete-local', action='store_true')
    p.add_argument('--restart', action='store_true', help='Ignore stage completion records and recompute')
    p.add_argument('--dry-run', action='store_true', help='Print commands without running or uploading')
    p.add_argument('--overlap-transfers', action=argparse.BooleanOptionalAction, default=True,
                   help='Prefetch next batch and publish previous batch during GPU processing')
    args = p.parse_args()
    if args.reencode_rgb and not args.skip_depth:
        p.error('--reencode-rgb requires --skip-depth')
    if args.skip_depth and args.hand_model != 'orion':
        p.error('--skip-depth requires --hand-model orion')
    if args.batch_id:
        if args.start_batch is not None or args.end_batch is not None:
            p.error('Use --batch-id or a batch range')
        batches = [args.batch_id]
    else:
        if args.start_batch is None or args.end_batch is None or not 1 <= args.start_batch <= args.end_batch:
            p.error('Supply --batch-id or a valid --start-batch / --end-batch range')
        batches = [batch_name(str(i)) for i in range(args.start_batch, args.end_batch + 1)]
    devices = [value.strip() for value in args.gpu.split(',')]
    if any(not value.isdigit() for value in devices) or len(set(devices)) != len(devices):
        p.error('--gpu must contain unique numeric GPU IDs')
    args.gpu = ','.join(devices)
    if not 0 < args.scale <= 1 or not 0 < args.output_scale <= 1 or min(args.jobs, args.depth_batch_size,
            args.encode_threads, args.encode_frame_threads, args.cpu_threads, args.hand_window_batch_size,
            args.hand_workers_per_gpu, args.gaze_steps) < 1 or args.gaze_workers < 0:
        p.error('Invalid GPU, scale or positive integer parameters')
    for key in ['data_root', 'report_root', 'depth_model_root', 'depth_ckpt', 'hand_model_root', 'gaze_root']:
        setattr(args, key, getattr(args, key).expanduser().resolve())
    if args.overlap_transfers and not args.dry_run:
        return overlapped(args, batches)
    failed = 0
    for batch in batches:
        if args.dry_run:
            print(json.dumps(dict(batch=batch, commands={k: list(map(str, v)) for k, v in commands(args, batch).items()})))
            continue
        try:
            failed += not run_batch(args, batch)
        except Exception as error:
            failed += 1
            print(f'FAILED {batch}: {error}', flush=True)
    return int(bool(failed))


if __name__ == '__main__':
    raise SystemExit(main())
