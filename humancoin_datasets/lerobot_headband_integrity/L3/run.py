"""Check an L3 session, a batch, or a root containing batches."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from humancoin_datasets.lerobot_headband_integrity.L1.run import discover as discover_selected
from humancoin_datasets.lerobot_headband_integrity.L3.compute import export_report


def discover(source, sessions_file=None):
    source = source.resolve()
    if sessions_file is not None:
        return discover_selected(source, sessions_file)
    if (source / 'meta/info.json').is_file():
        return [source]
    return sorted({
        path.parent.parent
        for pattern in ('L3-*/meta/info.json', 'batch_*/L3-*/meta/info.json')
        for path in source.glob(pattern)
        if path.is_file()
    })


def worker(session, options):
    try:
        return export_report(session, **options)
    except Exception as exc:
        return dict(session=str(session), passed=False, error=f'{type(exc).__name__}: {exc}')


def print_result(item):
    status = '通过' if item['passed'] else '失败'
    print(f'[{status}] {item["session"]}', flush=True)
    if 'error' in item:
        print(f'  质检执行错误：{item["error"]}', flush=True)
        return
    issues = [(name, '失败') for name in item['failed_checks']]
    issues.extend((name, '警告') for name in item['warnings'])
    if issues:
        details = {}
        try:
            report = json.loads(Path(item['report']).read_text(encoding='utf-8'))
            details = {check['name']: check['detail'] for check in report['checks']}
        except (OSError, ValueError, KeyError):
            pass
        for name, level in issues:
            detail = details.get(name)
            suffix = f' — {detail}' if detail else ''
            print(f'  {level}：{name}{suffix}', flush=True)
    print(f'  报告：{item["report"]}', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--ffprobe', default='ffprobe')
    parser.add_argument('--audio-duration-tolerance-s', type=float, default=5.0)
    parser.add_argument('--sessions-file', type=Path)
    parser.add_argument('--json', action='store_true', help='Print session results and summary as JSON lines')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    if args.workers < 1 or any(not math.isfinite(v) or v < 0 for v in
                              (args.audio_duration_tolerance_s,)):
        parser.error('workers must be positive; tolerances must be finite and nonnegative')
    try:
        sessions = discover(args.source, args.sessions_file)
        if not sessions:
            raise ValueError('No datasets with meta/info.json found')
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.dry_run:
        for session in sessions:
            print(session)
        return 0
    options = dict(ffprobe=args.ffprobe,
                   duration_tolerance_s=args.audio_duration_tolerance_s)
    failed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(worker, s, options): s for s in sessions}
        for future in as_completed(futures):
            try:
                item = future.result()
            except Exception as exc:
                item = dict(session=str(futures[future]), passed=False, error=str(exc))
            failed += not item['passed']
            if args.json:
                print(json.dumps(item, ensure_ascii=False), flush=True)
            else:
                print_result(item)
    total = len(sessions)
    if args.json:
        print(json.dumps(dict(total=total, passed=total-failed, failed=failed)))
    else:
        print(f'质检完成，共 {total} 个 session，通过 {total-failed} 个，失败 {failed} 个。')
    return int(bool(failed))


if __name__ == '__main__':
    raise SystemExit(main())

'''
/share/project/liuyou/humancoin/envs/ego/bin/python \
  /share/project/liuyou/humancoin/code/roboego-hand-vis/humancoin_datasets/lerobot_headband_integrity/L3/run.py \
  --source /share/project/liuyou/humancoin/data/L3_lerobot/batch_0000001 \
  --workers 4
'''
