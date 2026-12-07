"""Preview or remove failed L3 session directories from completed pipeline batches."""

import argparse
import fcntl
import json
from pathlib import Path
import shutil

from batch_pipeline import BATCH_NAME, DATA, SESSION
from humancoin_datasets.download_data.L3.generate_batches import SOURCE


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, default=DATA / 'raw')
    parser.add_argument('--state-dir', type=Path)
    parser.add_argument('--batch', action='append', help='Batch name, repeatable')
    parser.add_argument('--start-batch', type=int, help='First batch number, inclusive')
    parser.add_argument('--end-batch', type=int, help='Last batch number, inclusive')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='List candidates (default)')
    mode.add_argument('--apply', action='store_true', help='Delete the listed session directories')
    args = parser.parse_args(argv)
    if args.start_batch is not None or args.end_batch is not None:
        if args.start_batch is None or args.end_batch is None:
            parser.error('--start-batch and --end-batch must be provided together')
        if args.batch:
            parser.error('A batch range cannot be combined with --batch')
        if not 1 <= args.start_batch <= args.end_batch:
            parser.error('Batch numbers must satisfy 1 <= start <= end')
        args.batch = [f'batch_{number:07d}' for number in range(args.start_batch, args.end_batch + 1)]
    if not args.batch:
        parser.error('Provide --batch or --start-batch and --end-batch')
    if any(not BATCH_NAME.fullmatch(name) for name in args.batch):
        parser.error('--batch must be a batch_NNNNNNN name')

    raw_dir = args.raw_dir.resolve()
    state_dir = (args.state_dir or raw_dir.parent / 'batch_pipeline_state').resolve()
    candidates = []
    try:
        with (state_dir / '.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for name in dict.fromkeys(args.batch):
                state = json.loads((state_dir / f'{name}.json').read_text(encoding='utf-8'))
                if state['batch'] != name or state['raw_dir'] != str(raw_dir):
                    raise ValueError(f'Pipeline state does not match the requested batch: {name}')
                if state['complete'] is not True:
                    raise ValueError(f'Pipeline batch is incomplete: {name}')
                batch = raw_dir / name
                for session, result in state['sessions'].items():
                    if result['status'] != 'failed':
                        continue
                    if SESSION.fullmatch(SOURCE + session + '/') is None:
                        raise ValueError(f'Invalid session name in pipeline state: {session}')
                    path = batch / session
                    if batch.is_symlink() or path.is_symlink() or path.resolve() != path:
                        raise ValueError(f'Unsafe cleanup path: {path}')
                    if path.is_dir():
                        candidates.append((path, result['stage']))
            for path, stage in candidates:
                if args.apply:
                    shutil.rmtree(path)
                action = 'Deleted' if args.apply else 'Would delete'
                print(f'{action} {path} (failed at {stage})', flush=True)
            print(f'{len(candidates)} failed session directories')
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f'{exc}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
