"""Preview or migrate uploaded Jingdong paths, with a persistent recovery journal."""
import argparse
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from humancoin_datasets.upload_data.ks3 import KS3, atomic_json, prefix
from humancoin_datasets.upload_data.jingdong.run import plan


@contextmanager
def lock(path):
    import fcntl
    with path.open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def listing(client, root):
    result = {}
    for item in client.objects(root):
        if not item['uri'].startswith(root):
            raise ValueError(f'Listing escaped selected prefix: {item["uri"]}')
        name = item['uri'][len(root):]
        if not name or name.endswith('/'):
            continue
        if any(part in ('', '.', '..') for part in name.split('/')):
            raise ValueError(f'Unsafe object key: {name}')
        result[name] = dict(size=item['size'], etag=item['etag'])
    return result


def destination_for(client, source, instance):
    with tempfile.TemporaryDirectory() as temp:
        session = Path(temp) / instance
        for name in ('meta/info.json', 'annotation/episode_000000_structured.json'):
            path = session / name
            path.parent.mkdir(parents=True, exist_ok=True)
            client.copy(source + name, str(path))
        # Both old and new layouts have one group and one instance below the root.
        root = source.rstrip('/').rsplit('/', 2)[0] + '/'
        return plan(session, root)[0]['destination']


def migrate(client, record_path, journal_path, apply):
    record = json.loads(record_path.read_text(encoding='utf-8'))
    upload = record.get('stages', {}).get('upload', {})
    if upload.get('status') != 'done':
        return None
    state = json.loads(journal_path.read_text()) if journal_path.exists() else None
    if state and state.get('status') == 'done':
        return state
    if state is None:
        source = prefix(upload['result']['destination_uri'])
        target = destination_for(client, source, record['instance'])
        if source == target:
            return dict(status='unchanged', source=source, target=target)
        if source.startswith(target) or target.startswith(source):
            raise ValueError('Source and target must be separate prefixes')
        manifest = listing(client, source)
        required = {'meta/info.json', 'meta/tasks.jsonl', 'meta/episodes.jsonl',
                    'annotation/episode_000000_structured.json'}
        if not required <= manifest.keys():
            raise ValueError(f'Incomplete source dataset: {source}')
        state = dict(status='planned', source=source, target=target, manifest=manifest)
        if apply:
            atomic_json(journal_path, state)
    if not apply:
        return dict(status='preview', source=state['source'], target=state['target'],
                    files=len(state['manifest']))
    source, target, manifest = state['source'], state['target'], state['manifest']
    current = listing(client, source)
    if any(name not in manifest or value != manifest[name] for name, value in current.items()):
        raise ValueError('Source changed since migration was planned')
    actual = listing(client, target)
    if any(name not in manifest or value['size'] != manifest[name]['size'] or
           value['etag'] != manifest[name]['etag'] for name, value in actual.items()):
        raise ValueError(f'Target contains conflicting objects: {target}')
    for name, value in manifest.items():
        if name not in actual:
            if name not in current:
                raise ValueError(f'Object missing from both source and target: {name}')
            client.copy(source + name, target + name)
    # Require exact size AND ETag equality for every object before deleting any source.
    if listing(client, target) != manifest:
        raise ValueError('Target size/ETag verification failed; source retained')
    state['status'] = 'verified'
    atomic_json(journal_path, state)
    # Publish the new address before deletion, so the pipeline always points at a complete dataset.
    upload['result']['destination_uri'] = target
    atomic_json(record_path, record)
    for name in current:
        client._run(['rm', source + name, '-f'])
    if listing(client, source):
        raise ValueError('Old prefix is not empty; rerun to finish cleanup')
    state['status'] = 'done'
    atomic_json(journal_path, state)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-root', type=Path, default=Path.home() / 'data/jingdong_pipeline')
    parser.add_argument('--ks3-tool', default='/opt/ks3/ks3util-2.18')
    parser.add_argument('--ks3-config', default='/opt/ks3/ks3util-config-team')
    parser.add_argument('--apply', action='store_true', help='Copy, verify, update records and delete old objects')
    parser.add_argument('--workers', type=int, default=1, help='Concurrent dataset migrations')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    client = KS3(args.ks3_tool, args.ks3_config)
    journal = args.report_root / 'path_migrations'
    journal.mkdir(parents=True, exist_ok=True)
    failed = 0
    with lock(journal / '.lock'):
        for batch in sorted(args.report_root.glob('batch_*')):
            if not batch.is_dir():
                continue
            try:
                with lock(batch / '.lock'), ThreadPoolExecutor(max_workers=args.workers) as executor:
                    futures = {
                        executor.submit(migrate, client, path,
                                        journal / (batch.name + '_' + path.name), args.apply): path
                        for path in sorted(batch.glob('instance-*.json'))
                    }
                    for future in as_completed(futures):
                        path = futures[future]
                        try:
                            result = future.result()
                            if result:
                                print(json.dumps({k: v for k, v in result.items() if k != 'manifest'}, ensure_ascii=False), flush=True)
                        except Exception as error:
                            failed += 1
                            print(f'FAILED {path}: {error}', flush=True)
            except BlockingIOError:
                failed += 1
                print(f'SKIP active batch: {batch.name}', flush=True)
    return int(bool(failed))


if __name__ == '__main__':
    raise SystemExit(main())
