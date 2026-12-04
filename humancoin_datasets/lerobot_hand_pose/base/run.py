"""Resident calibrated hand inference followed by wrist-depth anchoring."""
import argparse
import json
import os
import shutil
from pathlib import Path
import sys
import tempfile
import subprocess
from concurrent.futures import ThreadPoolExecutor

from humancoin_datasets.lerobot_headband_integrity.L1.run import discover
from humancoin_datasets.lerobot_fast_foundation_depth.base.compute import episode_inputs
from humancoin_datasets.lerobot_hand_pose.compute import validate_prediction
from humancoin_datasets.upload_data.ks3 import atomic_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--model-root', required=True, type=Path)
    parser.add_argument('--camera', default='head_left_rectified')
    parser.add_argument('--right-camera', default='head_right_rectified')
    parser.add_argument('--precision', choices=['auto', 'bf16', 'fp8'], default='auto')
    parser.add_argument('--window-batch-size', type=int, default=1)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--gpus', help='Physical GPU IDs; partition datasets across resident workers')
    parser.add_argument('--workers-per-gpu', type=int, default=1,
                        help='Resident hand model processes per GPU; requires --gpus for values above 1')
    parser.add_argument('--sessions-file', type=Path)
    parser.add_argument('--ffmpeg', default='ffmpeg')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--keep-raw', action='store_true', help='Retain raw model predictions for debugging')
    args = parser.parse_args(argv)
    ffmpeg = shutil.which(args.ffmpeg)
    if ffmpeg is None:
        parser.error(f'FFmpeg executable not found: {args.ffmpeg}')
    args.ffmpeg = str(Path(ffmpeg).resolve())
    os.environ['PATH'] = str(Path(args.ffmpeg).parent) + os.pathsep + os.environ.get('PATH', '')
    if shutil.which('ffprobe') is None:
        parser.error('ffprobe not found alongside ffmpeg or on PATH')
    if args.window_batch_size < 1:
        parser.error('window-batch-size must be positive')
    if args.workers_per_gpu < 1 or (args.workers_per_gpu > 1 and not args.gpus):
        parser.error('workers-per-gpu must be positive; use --gpus for multiple workers')
    sessions = discover(args.source, args.sessions_file)
    if not sessions:
        parser.error('No datasets with meta/info.json')
    if args.gpus:
        devices = [value.strip() for value in args.gpus.split(',')]
        if any(not value.isdigit() for value in devices) or len(set(devices)) != len(devices):
            parser.error('--gpus must contain unique numeric GPU IDs')
        with tempfile.TemporaryDirectory(prefix='hand-gpu-tasks-') as work:
            jobs = []
            slots = [device for device in devices for _ in range(args.workers_per_gpu)]
            for index, device in enumerate(slots):
                selected = sessions[index::len(slots)]
                if not selected:
                    continue
                path = Path(work) / f'{device}_{index}.json'
                path.write_text(json.dumps(list(map(str, selected))))
                command = [sys.executable, '-u', '-m', 'humancoin_datasets.lerobot_hand_pose.base.run',
                           '--source', str(args.source.resolve()), '--model-root', str(args.model_root.resolve()),
                           '--sessions-file', str(path), '--device', 'cuda:0', '--precision', args.precision,
                           '--window-batch-size', str(args.window_batch_size), '--camera', args.camera,
                           '--right-camera', args.right_camera, '--ffmpeg', args.ffmpeg]
                if args.keep_raw:
                    command.append('--keep-raw')
                if args.dry_run:
                    command.append('--dry-run')
                jobs.append((command, dict(os.environ, CUDA_VISIBLE_DEVICES=device)))
            def run(job):
                command, env = job
                return subprocess.run(command, env=env).returncode
            with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
                return int(any(list(pool.map(run, jobs))))
    predictor = None
    failed = 0
    cameras = dict(left=args.camera, right=args.right_camera)
    for session in sessions:
        for episode in sorted((session / 'data').glob('chunk-*/episode_*')):
            try:
                inputs = episode_inputs(session, episode, camera_names=cameras)
                intr = inputs['manifest']['intrinsics']['left']
                k = [[intr['fx'], 0, intr['cx']], [0, intr['fy'], intr['cy']], [0, 0, 1]]
                depth = inputs['video_output'] / 'lerobot_depth.json'
                report = json.loads(depth.read_text(encoding='utf-8'))
                if report.get('camera_feature') != inputs['timestamps'].stem:
                    raise ValueError('Depth and hand camera mismatch')
                import pyarrow.parquet as pq
                count = pq.read_metadata(inputs['timestamps']).num_rows
                if report.get('processed_frames') != list(range(count)):
                    raise ValueError('Full-frame depth required before hand inference')
                if args.dry_run:
                    print(json.dumps(dict(session=str(session), episode=str(episode), intrinsics=k)), flush=True)
                    continue
                if predictor is None:
                    sys.path.insert(0, str(args.model_root.resolve()))
                    from runtime.pipeline import Predictor
                    predictor = Predictor(device=args.device, precision=args.precision)
                    predictor.config['window_batch_size'] = args.window_batch_size
                from .fusion import export_hand_points
                from humancoin_datasets.lerobot_stereo_rectification.L1.compute import publish_files
                with tempfile.TemporaryDirectory(prefix='humancoin-hand-') as temporary:
                    stage = Path(temporary)
                    relative = Path('hand') / episode.parent.name / episode.name
                    raw = stage / relative
                    predictor.run(Path(inputs['manifest']['videos']['left']['path']), raw,
                                  resize_mode='long_edge_pad', max_frames=0, render_overlay=False,
                                  geometry_intrinsics=k)
                    validate_prediction(raw, inputs['timestamps'])
                    metadata = json.loads((raw / 'metadata.json').read_text())
                    if metadata.get('decoder_and_pnp_use_calibration') is not True:
                        raise ValueError('Model did not confirm calibrated geometry')
                    import numpy as np
                    supplied = np.asarray(metadata.get('geometry_intrinsics_source'))
                    if supplied.shape != (3, 3) or not np.allclose(supplied, k):
                        raise ValueError('Model output intrinsics differ from rectified left calibration')
                    target = stage / episode.relative_to(session)
                    valid = export_hand_points(raw / 'prediction.npz', episode, k,
                                               camera=inputs['timestamps'].stem, destination=target,
                                               ffmpeg=args.ffmpeg)
                    for side in ('left', 'right'):
                        table = pq.read_table(target / f'observation.hand_{side}_points.parquet')
                        if table.num_rows != count or len(table.column_names) != 65:
                            raise ValueError('Corrected hand point shape or frame count mismatch')
                    info = json.loads((session / 'meta/info.json').read_text())
                    from .fusion import COLUMNS
                    for side in ('left', 'right'):
                        feature = dict(dtype='float32', shape=[63], names=COLUMNS,
                                       coordinate_frame=inputs['timestamps'].stem, unit='meter',
                                       method='calibrated_model_depth_wrist_translation')
                        camera_info = info['features'][inputs['timestamps'].stem]
                        for key in ('fps', 'tolerance_s', 'window'):
                            if key in camera_info:
                                feature[key] = camera_info[key]
                        info['features'][f'observation.hand_{side}_points'] = feature
                    atomic_json(stage / 'meta/info.json', info)
                    atomic_json(raw / 'depth_alignment.json', dict(
                        intrinsics=k, depth_metadata=str(depth), valid_hand_frames=valid,
                        method='wrist_depth_translation', invalid_policy='null',
                        depth_range_m=[0.15, 2], max_wrist_depth_difference_m=0.25))
                    if not args.keep_raw:
                        # Raw inference is temporary; publish only corrected features and info.
                        shutil.rmtree(raw)
                    publish_files(stage, session, staging_base=stage.parent)
                print(json.dumps(dict(session=str(session), episode=str(episode), status='done', valid_hand_frames=valid)), flush=True)
            except Exception as error:
                failed += 1
                print(json.dumps(dict(session=str(session), episode=str(episode), status='failed', error=str(error))), flush=True)
    return int(bool(failed))


if __name__ == '__main__':
    raise SystemExit(main())
