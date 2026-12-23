#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
log_dir="$HOME/logs/aiouzhineng"
mkdir -p "$log_dir"
run_id="$(date +%Y%m%d_%H%M%S)_$$"
log_file="$log_dir/pipeline_$run_id.log"
pid_file="$log_dir/pipeline_$run_id.pid"

if [ "$#" -eq 0 ]; then
    echo "Usage:"
    echo "  bash scripts/aiouzhineng/run_background.sh --batch-id 1 --delete-local"
    echo "  bash scripts/aiouzhineng/run_background.sh --start-batch 2 --end-batch 7 --delete-local"
    exit 1
fi

cd "$repo_dir"
if [ -x /home/zy/anaconda3/envs/ego/bin/python ]; then
    AIOU_PYTHON="${AIOU_PYTHON:-/home/zy/anaconda3/envs/ego/bin/python}"
elif [ -x /opt/ego/bin/python ]; then
    AIOU_PYTHON="${AIOU_PYTHON:-/opt/ego/bin/python}"
else
    AIOU_PYTHON="${AIOU_PYTHON:-python}"
fi

nohup "$AIOU_PYTHON" -u scripts/aiouzhineng/run_batches.py "$@" \
    </dev/null >"$log_file" 2>&1 &
pipeline_pid=$!
echo "$pipeline_pid" >"$pid_file"
echo "PID: $pipeline_pid"
echo "Python: $AIOU_PYTHON"
echo "Log: $log_file"
echo "PID file: $pid_file"
echo "Follow log: tail -f $log_file"
