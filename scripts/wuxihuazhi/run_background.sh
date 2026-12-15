#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
log_dir="$HOME/logs/wuxihuazhi"
mkdir -p "$log_dir"
run_id="$(date +%Y%m%d_%H%M%S)_$$"
log_file="$log_dir/pipeline_$run_id.log"
pid_file="$log_dir/pipeline_$run_id.pid"
python_bin="${PYTHON:-/opt/ego/bin/python}"

if [ "$#" -eq 0 ]; then
    echo "Usage: [PYTHON=/path/to/ego/python] bash scripts/wuxihuazhi/run_background.sh --start-batch 1 --end-batch 131 --workers 4 --sample-fps 1 --delete-local --retry-once"
    exit 1
fi

cd "$repo_dir"
nohup "$python_bin" -u scripts/wuxihuazhi/run_batches.py "$@" \
    </dev/null >"$log_file" 2>&1 &
pipeline_pid=$!
echo "$pipeline_pid" >"$pid_file"
echo "PID: $pipeline_pid"
echo "Log: $log_file"
echo "PID file: $pid_file"
echo "Follow log: tail -f $log_file"
