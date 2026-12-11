import csv
import json
import subprocess
import sys
from unittest.mock import patch

from humancoin_datasets.download_data.zhiyujishi.inventory import main


def test_zhiyujishi_inventory_batches_recordings(tmp_path):
    source = 'ks3://baai-eai-pwm/archebase_1000/'
    sessions = [f'{source}客厅 整理/jysc007/{i:06d}/' for i in range(101)]
    listing = '\n'.join(
        f'42 2026-12-03 12:30:00 {session}{name}'
        for session in reversed(sessions)
        for name in ('annotation.json', 'data.mcap')
    )
    with (patch.object(sys, 'argv', ['inventory', '--output-dir', str(tmp_path)]),
          patch.object(subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, listing)) as run):
        main()

    assert run.call_args.args[0][3:] == ['ls', source, '-L', 'EN', '--loglevel=off']
    for index, expected in enumerate((sessions[:100], sessions[100:]), 1):
        with (tmp_path / f'batch_{index:07d}.csv').open(encoding='utf-8-sig', newline='') as stream:
            assert list(csv.reader(stream)) == [['目标路径'], *[[uri] for uri in expected]]
    inventory = json.loads((tmp_path / 'inventory.json').read_text(encoding='utf-8'))
    assert inventory['total_sessions'] == 101
    assert inventory['batches'] == {'batch_0000001.csv': 100, 'batch_0000002.csv': 1}
