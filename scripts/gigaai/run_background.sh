#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
log_dir="$HOME/logs/gigaai"
mkdir -p "$log_dir"
run_id="$(date +%Y%m%d_%H%M%S)_$$"
log_file="$log_dir/pipeline_$run_id.log"
pid_file="$log_dir/pipeline_$run_id.pid"

if [ "$#" -eq 0 ]; then
    echo "Usage: bash scripts/gigaai/run_background.sh --start-batch 1 --end-batch 504 --workers 4 --sample-fps 1 --delete-local --blur-device cuda --blur-gpu 0 --blur-threads 2"
    exit 1
fi

cd "$repo_dir"
nohup /opt/ego/bin/python -u scripts/gigaai/run_batches.py "$@" \
    </dev/null >"$log_file" 2>&1 &
pipeline_pid=$!
echo "$pipeline_pid" >"$pid_file"
echo "PID: $pipeline_pid"
echo "Log: $log_file"
echo "PID file: $pid_file"
echo "Follow log: tail -f $log_file"
