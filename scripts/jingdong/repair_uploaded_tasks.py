"""Repair task metadata for successfully uploaded instances in pipeline reports."""
import argparse
from datetime import datetime
import json
import shutil
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from humancoin_datasets.upload_data.ks3 import KS3, atomic_json, prefix

FILES = ('annotation/episode_000000_structured.json', 'meta/episodes.jsonl',
         'meta/tasks.jsonl', 'meta/info.json')


def repair(client, destination, folder, apply=False):
    destination = prefix(destination)
    folder = Path(folder)
    if folder.is_symlink():
        raise ValueError(f'Refusing symlink work directory: {folder}')
    updated = folder / 'working'
    for name in FILES:
        uri = destination + name
        matches = [item for item in client.objects(uri) if item['uri'] == uri]
        if len(matches) != 1:
            raise ValueError(f'Expected exactly one object: {uri}')
        client.download(dict(matches[0], source_uri=uri), updated / name)
    labels = json.loads((updated / FILES[0]).read_text(encoding='utf-8'))
    task = labels.get('task_name')
    if task is None:
        task = ''
    if not isinstance(task, str):
        raise ValueError('task_name must be a string or null')
    episodes = [json.loads(line) for line in (updated / FILES[1]).read_text(encoding='utf-8').splitlines() if line.strip()]
    if len(episodes) != 1 or episodes[0].get('episode_index') != 0:
        raise ValueError('Expected one episode with episode_index 0')
    episodes[0]['tasks'] = [task]
    for name in FILES:
        (updated / name).parent.mkdir(parents=True, exist_ok=True)
    (updated / FILES[1]).write_text(json.dumps(episodes[0], ensure_ascii=False) + '\n', encoding='utf-8')
    (updated / FILES[2]).write_text(json.dumps(dict(task_index=0, task=task), ensure_ascii=False) + '\n', encoding='utf-8')
    info = json.loads((updated / 'meta/info.json').read_text(encoding='utf-8'))
    info['total_tasks'] = 1
    atomic_json(updated / 'meta/info.json', info)
    if apply:
        for name in FILES:
            client.copy(str(updated / name), destination + name)
            # Read back the exact object to verify content, not just file size.
            target = folder / 'verified' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            client.copy(destination + name, str(target))
            if target.read_bytes() != (updated / name).read_bytes():
                raise RuntimeError(f'Uploaded content mismatch: {name}')
        # All objects have been uploaded and read back successfully.
        # Delete only this instance's work directory created beneath output-dir.
        shutil.rmtree(folder)
    return dict(status='done' if apply else 'prepared', task_name=task,
                destination=destination, frame_task_indices_modified=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-root', type=Path, default=Path.home() / 'data/jingdong_pipeline')
    parser.add_argument('--output-dir', type=Path, default=Path.home() / 'data/jingdong_task_repair' / datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    parser.add_argument('--ks3-tool', default='/opt/ks3/ks3util-2.18')
    parser.add_argument('--ks3-config', default='/opt/ks3/ks3util-config-team')
    parser.add_argument('--apply', action='store_true', help='Upload changes; default only downloads and prepares files')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    client = KS3(args.ks3_tool, args.ks3_config)
    results = []
    seen = set()
    records = list(sorted(args.report_root.glob('batch_*/instance-*.json')))
    for record_path in records:
        record = json.loads(record_path.read_text(encoding='utf-8'))
        upload = record.get('stages', {}).get('upload', {})
        if upload.get('status') != 'done':
            continue
        destination = upload.get('result', {}).get('destination_uri')
        if not destination or destination in seen:
            continue
        seen.add(destination)
        folder = args.output_dir / record_path.parent.name / record_path.stem
        try:
            result = repair(client, destination, folder, args.apply)
        except Exception as error:
            result = dict(status='failed', destination=destination, error=str(error))
        results.append(result)
        atomic_json(args.output_dir / 'report.json', dict(results=results))
        print(json.dumps(result, ensure_ascii=False), flush=True)
    if not results:
        raise ValueError('No successfully uploaded destinations found in pipeline reports')
    return int(any(row['status'] == 'failed' for row in results))


if __name__ == '__main__':
    raise SystemExit(main())
