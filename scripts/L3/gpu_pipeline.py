"""Run depth and gaze estimation on rectified L3 batches on the shared disk."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory


REPO = Path(__file__).resolve().parents[2]
RAW = Path('/share/project/liuyou/humancoin/data/L3/raw')


def ready_sessions(batch_dir):
    sessions = []
    for session in sorted(batch_dir.glob('L3-*')):
        qc = session / 'annotation/quality_report.json'
        if session.is_symlink() or not qc.is_file() or not (session / 'meta/info.json').is_file():
            continue
        if json.loads(qc.read_text(encoding='utf-8')).get('passed') is not True:
            continue
        episodes = [path for path in (session / 'data').glob('chunk-*/episode_*') if path.is_dir()]
        if episodes and all(
            (session / 'videos' / episode.parent.name /
             f'observation.images.headband_{side}_rgb_rectified' / f'{episode.name}.mp4').is_file()
            for episode in episodes for side in ('left', 'right')
        ):
            sessions.append(str(session))
    return sessions


def commands(args, batch_dir, selection):
    depth = [
        sys.executable, '-u', '-m', 'humancoin_datasets.lerobot_fast_foundation_depth.L3.run',
        '--source', batch_dir, '--sessions-file', selection, '--gpus', args.gpu,
        '--num-frames', 'auto', '--depth-format', 'hevc12',
        '--scale', args.scale, '--output-scale', args.output_scale,
        '--batch-size', args.depth_batch_size, '--hevc12-preset', args.depth_preset,
        '--encode-threads', args.encode_threads, '--encode-frame-threads', args.encode_frame_threads,
        '--cpu-threads', args.cpu_threads, '--ffmpeg', args.ffmpeg,
    ]
    if args.depth_model_root:
        depth.extend(['--model-root', args.depth_model_root])
    if args.depth_ckpt:
        depth.extend(['--ckpt', args.depth_ckpt])
    gaze = [
        args.gaze_python, '-u', REPO / 'gaze_pipeline/scripts/predict_l1.py',
        '--root', batch_dir.parent, '--batch', batch_dir.name, '--sessions-file', selection,
        '--gpu-ids', args.gpu, '--workers', args.gaze_workers,
    ]
    if args.gaze_ckpt_dir:
        gaze.extend(['--ckpt_dir', args.gaze_ckpt_dir])
    return {'depth': depth, 'gaze': gaze}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start-batch', type=int, required=True)
    parser.add_argument('--end-batch', type=int, required=True)
    parser.add_argument('--data-root', type=Path, default=RAW)
    parser.add_argument('--gpu', default='0', help='Comma-separated GPU IDs')
    parser.add_argument('--scale', type=float, default=0.4)
    parser.add_argument('--output-scale', type=float, default=0.4)
    parser.add_argument('--depth-batch-size', type=int, default=4)
    parser.add_argument('--depth-preset', default='medium')
    parser.add_argument('--encode-threads', type=int, default=8)
    parser.add_argument('--encode-frame-threads', type=int, default=4)
    parser.add_argument('--cpu-threads', type=int, default=2)
    parser.add_argument('--depth-model-root', type=Path)
    parser.add_argument('--depth-ckpt', type=Path)
    parser.add_argument('--ffmpeg', default='/opt/ego/bin/ffmpeg')
    parser.add_argument('--gaze-python', default='/opt/gaze/bin/python')
    parser.add_argument('--gaze-ckpt-dir', type=Path)
    parser.add_argument('--gaze-workers', type=int, default=0, help='0 selects workers automatically')
    parser.add_argument('--dry-run', action='store_true', help='Show ready session counts and stage commands')
    args = parser.parse_args(argv)
    if not 1 <= args.start_batch <= args.end_batch:
        parser.error('Batch numbers must satisfy 1 <= start <= end')
    if not (0 < args.scale <= 1 and 0 < args.output_scale <= 1):
        parser.error('Scales must be in (0, 1]')
    if min(args.depth_batch_size, args.encode_threads, args.encode_frame_threads, args.cpu_threads) < 1 or args.gaze_workers < 0:
        parser.error('Invalid worker, thread or batch count')
    ids = args.gpu.split(',')
    if any(not device.isdecimal() for device in ids) or len({int(device) for device in ids}) != len(ids):
        parser.error('--gpu must contain unique comma-separated GPU IDs')

    failed = False
    root = args.data_root.resolve()
    with TemporaryDirectory(prefix='l3-gpu-') as directory:
        selection = Path(directory) / 'sessions.json'
        for number in range(args.start_batch, args.end_batch + 1):
            batch_dir = root / f'batch_{number:07d}'
            sessions = ready_sessions(batch_dir)
            if not sessions:
                print(f'[{batch_dir.name}] No QC-passed sessions with rectified stereo videos', flush=True)
                failed = True
                continue
            print(f'[{batch_dir.name}] {len(sessions)} ready sessions', flush=True)
            selection.write_text(json.dumps(sessions), encoding='utf-8')
            for stage, arguments in commands(args, batch_dir, selection).items():
                command = list(map(str, arguments))
                if args.dry_run:
                    print(shlex.join(command))
                    continue
                print(f'[{batch_dir.name}/{stage}] Start', flush=True)
                code = subprocess.run(command, cwd=REPO).returncode
                print(f'[{batch_dir.name}/{stage}] Exit {code}', flush=True)
                if code:
                    failed = True
                    break
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
