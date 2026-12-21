"""Validate depth, hand and gaze, build readme, and publish to mapped KS3 paths."""
import argparse
from contextlib import closing
import json
import shutil
from pathlib import Path
import subprocess
import sys

from humancoin_datasets.download_data.base.batch import batch_name
from humancoin_datasets.download_data_gpu.base.batch import read_mapping
from humancoin_datasets.upload_data.ks3 import KS3, atomic_json
from humancoin_datasets.upload_data.jingdong.final_batches import publish


def validate(session, ffmpeg, gaze_python, gaze_root, report_dir, *, skip_depth=False, require_stereo_hands=False):
    import numpy as np
    import pyarrow.parquet as pq
    from humancoin_datasets.lerobot_fast_foundation_depth.base.depth_video import read_episode_depth

    info = json.loads((session / 'meta/info.json').read_text())
    episodes = sorted((session / 'data').glob('chunk-*/episode_*'))
    if not episodes:
        raise ValueError('No episodes')
    checks = []
    for episode in episodes:
        camera = 'observation.images.head_left_rectified'
        source = pq.read_table(episode / (camera + '.parquet'), columns=['timestamp'])
        times = source['timestamp'].to_numpy()
        count = len(times)
        if not count:
            raise ValueError('Empty source timestamps')
        if not skip_depth:
            depth_dir = session / 'annotation' / episode.parent.name / 'observation.images.depth_head_left_rectified' / episode.name
            depth = json.loads((depth_dir / 'lerobot_depth.json').read_text())
            if depth.get('camera_feature') != camera or depth.get('processed_frames') != list(range(count)):
                raise ValueError('Depth does not cover all left-camera frames')
            frames = 0
            with closing(read_episode_depth(depth_dir, ffmpeg=ffmpeg)) as reader:
                for array in reader:
                    if array.ndim != 2:
                        raise ValueError('Invalid decoded depth shape')
                    frames += 1
            if frames != count:
                raise ValueError(f'Depth decoded frame count mismatch: {frames}/{count}')
        for feature in ['observation.hand_left_points', 'observation.hand_right_points', 'eye_gaze_predict']:
            if feature not in info['features']:
                raise ValueError(f'Unregistered feature: {feature}')
            if require_stereo_hands and feature != 'eye_gaze_predict':
                meta = info['features'][feature]
                if (meta.get('method') != 'stereo_hand_tracking' or meta.get('unit') != 'meter'
                        or meta.get('coordinate_frame') != camera):
                    raise ValueError(f'Expected stereo hand points in left camera meters: {feature}')
            table = pq.read_table(episode / (feature + '.parquet'))
            expected = 2 if feature == 'eye_gaze_predict' else 63
            names = info['features'][feature]['names']
            if len(names) != expected or not set(names) <= set(table.column_names):
                raise ValueError(f'Invalid feature columns: {feature}')
            actual = table['timestamp'].to_numpy()
            expected_times = times
            if feature == 'eye_gaze_predict':
                # Gaze is exported on the video frame clock.
                fps = float(info['features'][feature].get('fps', info.get('fps', 30.0)))
                if not np.isfinite(fps) or fps <= 0:
                    raise ValueError(f'Invalid gaze FPS: {fps}')
                expected_times = np.arange(count) / fps
            if len(actual) != count or not np.allclose(actual, expected_times, atol=1e-5, rtol=0):
                raise ValueError(f'Frame/timestamp mismatch: {feature}')
        checks.append(dict(episode=episode.name, frames=count))
    for script in ['check_gaze.py', 'check_gaze_align.py']:
        log = report_dir / script.replace('.py', '.log')
        with log.open('w') as stream:
            subprocess.run([str(gaze_python), str(gaze_root / 'scripts' / script),
                            '--session', str(session), '--out', str(report_dir / script.replace('.py', '.json'))],
                           stdout=stream, stderr=subprocess.STDOUT, check=True)
    return checks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, help='KS3 processed root used by the download mapping')
    parser.add_argument('--batch-id', required=True, type=batch_name)
    parser.add_argument('--data-root', type=Path, default=Path.home() / 'data/jingdong_gpu')
    parser.add_argument('--ffmpeg', default='/opt/ego/bin/ffmpeg')
    parser.add_argument('--gaze-python', type=Path, default=Path('/opt/gaze/bin/python'))
    parser.add_argument('--gaze-root', type=Path, default=Path(__file__).resolve().parents[3] / 'gaze_pipeline')
    parser.add_argument('--ks3-tool', default='/opt/ks3/ks3util-2.18')
    parser.add_argument('--ks3-config', default='/opt/ks3/ks3util-config-team')
    parser.add_argument('--apply', action='store_true', help='Generate readme and upload; otherwise only run checks')
    parser.add_argument('--delete-local', action='store_true', help='Delete verified datasets after publishing the batch CSV')
    parser.add_argument('--skip-depth', action='store_true')
    parser.add_argument('--require-stereo-hands', action='store_true')
    args = parser.parse_args(argv)
    if args.skip_depth and not args.require_stereo_hands:
        parser.error('--skip-depth requires --require-stereo-hands')
    if args.delete_local and not args.apply:
        parser.error('--delete-local requires --apply')
    root = args.data_root.expanduser().resolve()
    rows = read_mapping(root / 'final_batch_csv' / (args.batch_id + '.csv'), args.source)
    client = KS3(args.ks3_tool, args.ks3_config)
    report_dir = root / 'publish_reports' / args.batch_id
    report_dir.mkdir(parents=True, exist_ok=True)
    results, published = [], []
    if args.require_stereo_hands:
        report_dir /= 'stereo_only' if args.skip_depth else 'stereo_with_depth'
        report_dir.mkdir(exist_ok=True)
    previous_report = report_dir / 'report.json'
    if previous_report.exists():
        allowed = {(row['original_path'], row['final_path']) for row in rows}
        previous = json.loads(previous_report.read_text())
        published = [(row['original_path'], row['final_path']) for row in previous.get('results', [])
                     if row.get('status') == 'done' and
                     (row['original_path'], row['final_path']) in allowed]
        published.extend(tuple(pair) for pair in previous.get('published_paths', [])
                         if tuple(pair) in allowed)
    from humancoin_datasets.build_json.base.build_readme import build
    for row in rows:
        session = root / args.batch_id / row['local_name']
        result = dict(row, local_path=str(session))
        if not session.exists() and (row['original_path'], row['final_path']) in published:
            result.update(status='done', reused=True, cleanup='done')
            results.append(result)
            continue
        per_item = report_dir / row['local_name']
        per_item.mkdir(exist_ok=True)
        try:
            result['checks'] = validate(session, args.ffmpeg, args.gaze_python, args.gaze_root.resolve(), per_item,
                                        skip_depth=args.skip_depth, require_stereo_hands=args.require_stereo_hands)
            if args.apply:
                atomic_json(session / 'meta/readme.json', build(session, 'L1'))
                result['upload'] = client.upload_directory(session, row['final_path'],
                    recursive_copy=True, update_rule=5,
                    exclude=('.ks3_download.json', 'annotation/argus', 'meta/.hand_points.lock'))
                result['status'] = 'done'
                published.append((row['original_path'], row['final_path']))
            else:
                result['status'] = 'checked'
        except Exception as error:
            result.update(status='failed', error=str(error))
        results.append(result)
        atomic_json(report_dir / 'report.json', dict(batch=args.batch_id, results=results,
                                                    published_paths=sorted(set(published))))
        print(json.dumps(result, ensure_ascii=False), flush=True)
    if args.apply and published:
        publish(published, args.batch_id, args.source, root / 'publish_batch_csv', client,
                csv_folder='publish_batch_csv')
        if args.delete_local:
            batch_dir = (root / args.batch_id).resolve()
            for result in results:
                if result['status'] != 'done':
                    continue
                path = Path(result['local_path'])
                try:
                    if path.is_symlink() or path.resolve().parent != batch_dir or path.name != result['local_name']:
                        raise ValueError(f'Unsafe dataset cleanup path: {path}')
                    shutil.rmtree(path)
                    result['cleanup'] = 'done'
                except Exception as error:
                    result.update(cleanup='failed', cleanup_error=str(error))
                atomic_json(report_dir / 'report.json', dict(batch=args.batch_id, results=results,
                                                            published_paths=sorted(set(published))))
    return int(any(row['status'] == 'failed' or row.get('cleanup') == 'failed' for row in results))


if __name__ == '__main__':
    raise SystemExit(main())
