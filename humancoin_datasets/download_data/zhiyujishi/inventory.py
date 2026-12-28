"""Write Zhiyujishi KS3 download lists with 100 recordings per batch."""

import argparse
from collections import Counter
from pathlib import Path
import subprocess

from humancoin_datasets.download_data.jianzhi.inventory import write_batches


SOURCE = 'ks3://baai-eai-pwm/archebase_1000/'
REQUIRED_FILES = ('data.mcap', 'annotation.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True, type=Path,
                        help='Local directory for batch CSVs and inventory.json')
    args = parser.parse_args()
    output = args.output_dir.expanduser()

    if list(output.glob('batch_*.csv')) or (output / 'inventory.json').exists():
        parser.error('Output already contains an inventory; use a new output directory')

    tool = Path('/opt/ks3/ks3util-2.18')
    config = Path('/opt/ks3/ks3util-config-team')
    listing = subprocess.run([
        str(tool) if tool.is_file() else 'ks3util',
        '-c', str(config if config.is_file() else Path.home() / '.ks3utilconfig'),
        'ls', SOURCE, '-L', 'EN', '--loglevel=off',
    ], capture_output=True, encoding='utf-8', check=True).stdout

    directories = {}
    for line in listing.splitlines():
        fields, found, relative = line.partition(SOURCE)
        columns = fields.split()
        if not found or len(columns) < 3:
            continue
        uri = SOURCE + relative.rstrip()
        parent, name = uri.rsplit('/', 1)
        if name in REQUIRED_FILES:
            if int(columns[-3]) <= 0:
                raise SystemExit(f'录制文件为空：{uri}')
            directories.setdefault(parent + '/', set()).add(name)

    if not directories:
        raise SystemExit(f'未找到智域基石录制：{SOURCE}')
    for uri, files in directories.items():
        missing = [name for name in REQUIRED_FILES if name not in files]
        if missing:
            raise SystemExit(f'录制缺少 {", ".join(missing)}：{uri}')

    scenes = Counter(uri[len(SOURCE):].split('/')[0] for uri in directories)
    batches = write_batches(output, sorted(directories), 100, {
        'source': SOURCE,
        'scenes': dict(sorted(scenes.items())),
        'required_files': REQUIRED_FILES,
    })
    print(f'共 {len(directories)} 条数据，生成 {len(batches)} 个批次：{output}')


if __name__ == '__main__':
    main()
