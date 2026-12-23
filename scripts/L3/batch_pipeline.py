"""Run the L3 download, QC, rectification and Argus review stages by batch."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
from datetime import date
import fcntl
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys


REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from humancoin_datasets.download_data.L3.generate_batches import SESSION
from humancoin_datasets.download_data.base.run import read_batch
from humancoin_datasets.upload_data.ks3 import atomic_json


DATA = Path('/share/project/liuyou/humancoin/data/L3')
BATCH_NAME = re.compile(r'batch_[0-9]+')


def run(label, program, *arguments):
    print(f'[{label}] Start', flush=True)
    code = subprocess.run([sys.executable, *program, *map(str, arguments)], cwd=REPO).returncode
    print(f'[{label}] Exit {code}', flush=True)
    return code


def run_stage(stage, session, program, options):
    label = f'{session.name}/{stage}'
    arguments = ('--source', session, '--workers', 1, *options)
    code = run(label, program, *arguments)
    if stage == 'review' and code == 1:
        print(f'[{label}] Retry 1/1', flush=True)
        code = run(label, program, *arguments)
    return code


def stage_commands(args):
    review_options = ('--jobs', '1', '--no-board', '--model', args.model,
                      '--structured-model', args.structured_model or args.model,
                      '--sample-fps', args.sample_fps)
    if args.review_cap is not None:
        review_options += ('--cap', args.review_cap)
    return {
        'qc': (('-m', 'humancoin_datasets.lerobot_headband_integrity.L3.run'),
               ('--ffprobe', args.ffprobe)),
        'rectify': (('-m', 'humancoin_datasets.lerobot_stereo_rectification.L3.run'),
                    ('--ffmpeg', args.ffmpeg, '--encoder-threads', args.encoder_threads)),
        'review': (('third_party/argus/review/L3/run.py',), review_options),
    }


def download_batch(args, csv_path):
    uris = read_batch(csv_path)
    for uri in uris:
        if SESSION.fullmatch(uri) is None:
            raise ValueError(f'Unexpected EGOL3 session in {csv_path}: {uri}')
    batch = args.raw_dir / csv_path.stem
    names = [uri.rstrip('/').rsplit('/', 1)[-1] for uri in uris]
    if batch.is_symlink() or any((batch / name).is_symlink() for name in names):
        raise ValueError(f'Symlink in batch output paths: {batch}')
    state_path = args.state_dir / csv_path.name.replace('.csv', '.json')
    state = dict(batch=batch.name, raw_dir=str(args.raw_dir), complete=False, sessions={})
    if args.retry_missing_audio:
        state = json.loads(state_path.read_text())
        if (state['batch'] != batch.name or state['raw_dir'] != str(args.raw_dir)
                or not state['complete'] or set(names) != set(state['sessions'])):
            raise ValueError(f'Incomplete or mismatched state: {batch.name}')
        selected = []
        for name in names:
            item = state['sessions'][name]
            session = batch / name
            if item.get('stage') != 'qc' or item['status'] != 'failed' or not session.is_dir():
                continue
            if session.resolve() != session:
                raise ValueError(f'Unsafe session path: {session}')
            report = session / 'annotation/quality_report.json'
            if not report.is_file():
                continue
            if json.loads(report.read_text())['gate']['failed_checks'] == ['dataset/audio_feature']:
                features = json.loads((session / 'meta/info.json').read_text())['features']
                if 'observation.headband_microphone' not in features:
                    selected.append(name)
        print(f'[{batch.name}] Retry {len(selected)} missing-audio sessions', flush=True)
        return batch, selected, state_path, state
    atomic_json(state_path, state)
    if run(f'{batch.name}/download', ('-m', 'humancoin_datasets.download_data.L3.run'),
           '--batch-csv', csv_path, '--output-dir', batch, '--ks3-tool', args.ks3_tool,
           '--ks3-config', args.ks3_config, '--jobs', args.download_jobs):
        print(f'[{batch.name}] Download failed; batch stopped', flush=True)
        return None
    return batch, names, state_path, state


def process_batches(args, batches):
    commands = stage_commands(args)
    next_stage = {'qc': 'rectify', 'rectify': 'review'}
    failed = False
    with ExitStack() as stack:
        downloads = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        pools = {
            stage: stack.enter_context(ThreadPoolExecutor(max_workers=workers))
            for stage, workers in args.stage_workers.items()
        }
        remaining = {}
        pending = {
            downloads.submit(download_batch, args, csv_path): None
            for csv_path in batches
        }

        def submit(stage, batch_data, name):
            batch = batch_data[0]
            program, options = commands[stage]
            future = pools[stage].submit(run_stage, stage, batch / name, program, options)
            pending[future] = (stage, batch_data, name)

        while pending:
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                task = pending.pop(future)
                outcome = future.result()
                if task is None:
                    if outcome is None:
                        failed = True
                    else:
                        remaining[outcome[0]] = len(outcome[1])
                        for name in outcome[1]:
                            submit('qc', outcome, name)
                    continue
                stage, batch_data, name = task
                if outcome == 0 and stage in next_stage:
                    submit(next_stage[stage], batch_data, name)
                    continue
                batch, names, state_path, state = batch_data
                if outcome:
                    state['sessions'][name] = dict(status='failed', stage=stage, returncode=outcome)
                    failed = True
                else:
                    state['sessions'][name] = dict(status='passed')
                state['complete'] = args.retry_missing_audio or len(state['sessions']) == len(names)
                atomic_json(state_path, state)
                remaining[batch] -= 1
                if remaining[batch] == 0:
                    failures = sum(r['status'] == 'failed' for r in state['sessions'].values())
                    print(f"[{batch.name}] {len(state['sessions'])-failures} passed, {failures} failed", flush=True)
    return int(failed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--retry-missing-audio', action='store_true',
                        help='Retry existing QC failures caused solely by absent microphone metadata')
    parser.add_argument('--csv-dir', type=Path, default=DATA / 'batch_csv')
    parser.add_argument('--raw-dir', type=Path, default=DATA / 'raw')
    parser.add_argument('--state-dir', type=Path)
    parser.add_argument('--batch', action='append', help='Existing batch name, repeatable')
    parser.add_argument('--start-batch', type=int, help='First existing batch number, inclusive')
    parser.add_argument('--end-batch', type=int, help='Last existing batch number, inclusive')
    parser.add_argument('--start-date', type=date.fromisoformat)
    parser.add_argument('--end-date', type=date.fromisoformat)
    parser.add_argument('--upload-dir', default='ks3://baai-eai-pwm/L3/batch_csv/')
    parser.add_argument('--batch-size', type=int, default=100)
    parser.add_argument('--workers', type=int, help='Fallback worker count for each stage')
    parser.add_argument('--qc-workers', type=int, help='QC concurrency (default: 8)')
    parser.add_argument('--rectify-workers', type=int, help='Rectification concurrency (default: 8)')
    parser.add_argument('--review-workers', type=int, help='Annotation concurrency (default: 4)')
    parser.add_argument('--encoder-threads', type=int, default=4, help='FFmpeg threads per camera')
    parser.add_argument('--download-jobs', type=int, default=64)
    parser.add_argument('--ks3-tool', default='/opt/ks3/ks3util-2.18')
    parser.add_argument('--ks3-config', default='/opt/ks3/ks3util-config-team')
    parser.add_argument('--ffprobe', default='/opt/ego/bin/ffprobe')
    parser.add_argument('--ffmpeg', default='/opt/ego/bin/ffmpeg')
    parser.add_argument('--model', default='qwen3.7-plus')
    parser.add_argument('--structured-model')
    parser.add_argument('--review-cap', type=float, help='Argus spending limit in USD; 0 disables the limit')
    parser.add_argument('--sample-fps', type=float, default=2)
    args = parser.parse_args(argv)
    if args.start_batch is not None or args.end_batch is not None:
        if args.start_batch is None or args.end_batch is None:
            parser.error('--start-batch and --end-batch must be provided together')
        if args.batch or args.start_date or args.end_date:
            parser.error('A batch range cannot be combined with --batch or dates')
        if not 1 <= args.start_batch <= args.end_batch:
            parser.error('Batch numbers must satisfy 1 <= start <= end')
        args.batch = [f'batch_{number:07d}' for number in range(args.start_batch, args.end_batch + 1)]
    dates = args.start_date is not None and args.end_date is not None
    if args.batch:
        if args.start_date or args.end_date or any(not BATCH_NAME.fullmatch(name) for name in args.batch):
            parser.error('--batch selects existing batch_NNNNNNN files and cannot be combined with dates')
    elif not dates:
        parser.error('Provide dates, --batch, or --start-batch and --end-batch')
    args.stage_workers = {}
    for stage, default in (('qc', 8), ('rectify', 8), ('review', 4)):
        workers = getattr(args, f'{stage}_workers')
        if workers is None:
            workers = args.workers if args.workers is not None else default
        args.stage_workers[stage] = workers
    if min(*args.stage_workers.values(), args.download_jobs, args.batch_size, args.encoder_threads) < 1:
        parser.error('Worker, download job and batch counts must be positive')
    if not math.isfinite(args.sample_fps) or args.sample_fps <= 0:
        parser.error('--sample-fps must be finite and positive')
    if args.review_cap is not None and (not math.isfinite(args.review_cap) or args.review_cap < 0):
        parser.error('--review-cap must be finite and nonnegative')
    if args.model.startswith(('qwen', 'dashscope/')) and args.review_cap != 0:
        parser.error('Argus requires explicit --review-cap 0 for Qwen models with unknown pricing')
    for tool in (args.ks3_tool, args.ffmpeg, args.ffprobe):
        if shutil.which(tool) is None:
            parser.error(f'Executable not found: {tool}')

    args.raw_dir = args.raw_dir.resolve()
    args.csv_dir = args.csv_dir.resolve()
    args.state_dir = (args.state_dir or args.raw_dir.parent / 'batch_pipeline_state').resolve()
    args.state_dir.mkdir(parents=True, exist_ok=True)
    try:
        with (args.state_dir / '.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if dates and args.retry_missing_audio:
                parser.error('--retry-missing-audio requires existing batches')
            if dates:
                before = set(args.csv_dir.glob('batch_*.csv'))
                if run('generate', ('-m', 'humancoin_datasets.download_data.L3.generate_batches'),
                       '--start-date', args.start_date, '--end-date', args.end_date,
                       '--output-dir', args.csv_dir, '--upload-dir', args.upload_dir,
                       '--batch-size', args.batch_size, '--ks3-tool', args.ks3_tool,
                       '--ks3-config', args.ks3_config):
                    return 1
                batches = sorted(set(args.csv_dir.glob('batch_*.csv')) - before)
            else:
                batches = [args.csv_dir / f'{name}.csv' for name in dict.fromkeys(args.batch)]
            if not batches:
                raise ValueError('No batch CSVs selected')
            return process_batches(args, batches)
    except (OSError, ValueError) as exc:
        parser.exit(1, f'{exc}\n')


if __name__ == '__main__':
    raise SystemExit(main())
