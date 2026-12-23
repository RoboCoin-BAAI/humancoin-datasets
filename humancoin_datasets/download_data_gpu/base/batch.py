"""Download a final batch mapping and its converted datasets for GPU processing."""
import argparse
import csv
from pathlib import Path
import tempfile
from urllib.parse import urlsplit

from humancoin_datasets.download_data.base.batch import batch_name
from humancoin_datasets.download_data.wujiedongli.inventory import is_task_source
from humancoin_datasets.upload_data.ks3 import KS3, atomic_json, prefix

HEADERS = ('原始数据路径', '最终数据路径')


def read_mapping(path, root, *, skip_file=None):
    rows = []
    seen_sources, seen_names = set(), set()
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(HEADERS):
            raise ValueError(f'Expected CSV columns: {HEADERS}')
        for line, row in enumerate(reader, 2):
            if None in row or any(row.get(key) is None for key in HEADERS):
                raise ValueError(f'Malformed CSV row {line}')
            values = []
            for key in HEADERS:
                value = row[key].strip()
                parsed = urlsplit(value)
                if parsed.scheme != 'ks3' or not parsed.netloc or parsed.query or parsed.fragment:
                    raise ValueError(f'Invalid KS3 path on row {line}')
                values.append(prefix(value))
            source, final = values
            name = final.rstrip('/').rsplit('/', 1)[-1]
            if not final.startswith(prefix(root)):
                raise ValueError(f'Final path outside --source on row {line}')
            if (source in seen_sources and not is_task_source(source)) or name in seen_names:
                raise ValueError(f'Duplicate source or local directory on row {line}')
            seen_sources.add(source)
            seen_names.add(name)
            rows.append(dict(original_path=source, final_path=final, local_name=name))
    # Local, batch-specific exclusions shared by download and publication.
    # Match complete destination URIs and keep the original CSV intact.
    skip_file = skip_file or Path(path).with_suffix('.skip.txt')
    if skip_file.is_file():
        excluded = {prefix(line.strip()) for line in skip_file.read_text(encoding='utf-8').splitlines()
                    if line.strip()}
        unknown = excluded - {row['final_path'] for row in rows}
        if unknown:
            raise ValueError(f'Unmatched exclusions in {skip_file}: {sorted(unknown)}')
        for uri in sorted(excluded):
            print(f'Skipping by local exclusion: {uri}', flush=True)
        rows = [row for row in rows if row['final_path'] not in excluded]
    if not rows:
        raise ValueError('Final CSV has no successful datasets')
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, help='Processed KS3 root containing final_batch_csv/')
    parser.add_argument('--batch-id', required=True, type=batch_name)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--ks3-tool', type=Path, default=Path('/opt/ks3/ks3util-2.18'))
    parser.add_argument('--ks3-config', type=Path, default=Path('/opt/ks3/ks3util-config-team'))
    parser.add_argument('--jobs', type=int, default=16)
    args = parser.parse_args(argv)
    if not 1 <= args.jobs <= 10000:
        parser.error('--jobs must be between 1 and 10000')
    from humancoin_datasets.download_data.downloader import KS3Downloader

    root = prefix(args.source)
    output = args.output_dir.expanduser().resolve()
    csv_dir = output / 'final_batch_csv'
    csv_dir.mkdir(parents=True, exist_ok=True)
    client = KS3(args.ks3_tool, args.ks3_config)
    uri = root + 'final_batch_csv/' + args.batch_id + '.csv'
    with tempfile.TemporaryDirectory(dir=csv_dir) as temp:
        path = Path(temp) / (args.batch_id + '.csv')
        print(f'Fetching {uri}', flush=True)
        matches = [item for item in client.objects(uri) if item['uri'] == uri]
        if len(matches) != 1:
            raise ValueError(f'Expected one final batch CSV: {uri}')
        client.download(dict(matches[0], source_uri=uri), path)
        rows = read_mapping(path, root, skip_file=csv_dir / (args.batch_id + '.skip.txt'))
        path.replace(csv_dir / path.name)
    batch_dir = output / args.batch_id
    downloader = KS3Downloader(batch_dir, args.ks3_tool, args.ks3_config, args.jobs)
    results = []
    report = output / 'download_reports' / (args.batch_id + '.json')
    for index, row in enumerate(rows, 1):
        result = dict(row, local_path=str(batch_dir / row['local_name']))
        print(f'[{index}/{len(rows)}] {row["final_path"]}', flush=True)
        try:
            item = downloader.download(row['final_path'])
            result.update(status='done', reused=item.reused)
        except (OSError, RuntimeError) as error:
            result.update(status='failed', error=str(error))
        results.append(result)
        atomic_json(report, dict(batch=args.batch_id, source_csv=uri, results=results))
        print(f'{result["status"]}: {result["local_path"]}', flush=True)
    failed = sum(row['status'] == 'failed' for row in results)
    print(f'Finished: {len(rows)-failed} succeeded, {failed} failed', flush=True)
    return int(bool(failed))


if __name__ == '__main__':
    raise SystemExit(main())
