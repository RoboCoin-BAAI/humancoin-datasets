"""Keep the single episode task consistent with the final annotation."""
import json
from pathlib import Path

from humancoin_datasets.upload_data.ks3 import atomic_json


def sync_task(dataset):
    import pyarrow as pa
    import pyarrow.parquet as pq

    dataset = Path(dataset)
    labels = json.loads((dataset / 'annotation/episode_000000_structured.json').read_text(encoding='utf-8'))
    task = labels.get('task_name')
    if task is None:
        task = ''
    if not isinstance(task, str):
        raise ValueError('task_name must be a string or null')
    for path in (dataset / 'data').rglob('master_index.parquet'):
        table = pq.read_table(path)
        index = table.schema.get_field_index('task_index')
        if index < 0:
            raise ValueError(f'Missing task_index: {path}')
        if any(value != 0 for value in table['task_index'].to_pylist()):
            field = table.schema.field(index)
            table = table.set_column(index, field, pa.array([0] * len(table), type=field.type))
            temp = path.with_suffix('.tmp')
            pq.write_table(table, temp)
            temp.replace(path)
    meta = dataset / 'meta'
    task_path = meta / 'tasks.jsonl'
    task_temp = task_path.with_suffix('.tmp')
    task_temp.write_text(json.dumps(dict(task_index=0, task=task), ensure_ascii=False) + '\n', encoding='utf-8')
    task_temp.replace(task_path)
    path = meta / 'episodes.jsonl'
    episodes = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    for episode in episodes:
        episode['tasks'] = [task]
    temp = path.with_suffix('.tmp')
    temp.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in episodes), encoding='utf-8')
    temp.replace(path)
    info = json.loads((meta / 'info.json').read_text(encoding='utf-8'))
    info['total_tasks'] = 1
    atomic_json(meta / 'info.json', info)
