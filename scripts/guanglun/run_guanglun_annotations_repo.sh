#!/usr/bin/env bash
# Usage: bash run_guanglun_annotations_repo.sh [start end] [--dry-run] [--limit N]
set -euo pipefail
cd "${REPO:-$HOME/humancoin-datasets}"
export PATH="/opt/ego/bin:$PATH"
exec /opt/ego/bin/python -u - "$@" <<'PY'
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import subprocess
import sys
import threading

p = argparse.ArgumentParser()
p.add_argument('start', nargs='?', type=int, default=89)
p.add_argument('end', nargs='?', type=int, default=242)
p.add_argument('--dry-run', action='store_true')
p.add_argument('--limit', type=int)
a = p.parse_args()
if not 1 <= a.start <= a.end or (a.limit is not None and a.limit < 1):
    p.error('Invalid range or limit')
root = Path('/share/project/liuyou/humancoin/data/guanglun_depth')
runner = Path('third_party/argus/review/base/run.py')
if not runner.is_file():
    p.error(f'Missing {runner}')
if not a.dry_run:
    for key in ('DASHSCOPE_API_KEY', 'DASHSCOPE_BASE_URL'):
        if not os.getenv(key):
            p.error(f'Missing {key}')

def mounted():
    subprocess.run(['mountpoint', '-q', '/share/project'], check=True)

stop = threading.Event()
def process(item):
    video, output = item
    if stop.is_set() or output.exists():
        return 0
    cmd = [sys.executable, str(runner), '--data', str(video), '--output', str(output),
           '--model', 'qwen3.7-plus', '--sample-fps', '1', '--cap', '0', '--retry-once']
    if a.dry_run:
        cmd.append('--dry-run')
    print('RUN', ' '.join(cmd))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(f'[{output.parents[1].name}] {line.rstrip()}')
        if re.search(r'\b(?:401|403)\b.*(?:error|unauthorized|forbidden)|(?:HTTP|status|code|error)\D{0,15}(?:401|403)\b|InvalidApiKey', line, re.I):
            stop.set()
    if proc.wait() or (not a.dry_run and not output.is_file()):
        print('FAILED', output)
        return 1
    return 0

total = failed = skipped = 0
with ThreadPoolExecutor(max_workers=4) as pool:
    for n in range(a.start, a.end + 1):
        mounted()
        batch = root / f'batch_{n:07d}'
        if not batch.is_dir():
            print('MISSING BATCH', batch)
            failed += 1
            continue
        jobs = []
        for session in sorted(batch.iterdir()):
            if not session.is_dir() or session.name.startswith('.'):
                continue
            output = session / 'annotation/episode_000000_structured.json'
            if output.exists() or output.is_symlink():
                skipped += 1
                continue
            video = session / 'videos/chunk-000/observation.images.head_left_rectified/episode_000000.mp4'
            if not video.is_file():
                print('MISSING VIDEO', video)
                failed += 1
                continue
            jobs.append((video, output))
            if a.limit and total + len(jobs) >= a.limit:
                break
        print(batch.name, 'queued', len(jobs))
        total += len(jobs)
        failed += sum(pool.map(process, jobs))
        if stop.is_set():
            sys.exit('Authentication/permission error. Check DashScope credentials before resuming.')
        if a.limit and total >= a.limit:
            break
print(f'queued={total} skipped_existing={skipped} failures={failed} dry_run={a.dry_run}')
sys.exit(int(failed > 0))
PY
