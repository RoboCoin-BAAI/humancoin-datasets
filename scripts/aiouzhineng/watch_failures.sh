#!/usr/bin/env bash
# Watch one Aiou batch and clean up after convert / VIO / annotation failures.
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
log_dir="$HOME/logs/aiouzhineng"
mkdir -p "$log_dir"
run_id="$(date +%Y%m%d_%H%M%S)_$$"
log_file="$log_dir/failure_watch_$run_id.log"
pid_file="$log_dir/failure_watch_$run_id.pid"
python_bin="${FAILURE_WATCH_PYTHON:-/home/zy/anaconda3/envs/ego/bin/python}"

cd "$repo_dir"
nohup "$python_bin" -u scripts/aiouzhineng/watch_failures.py "$@" \
    </dev/null >"$log_file" 2>&1 &
watch_pid=$!
echo "$watch_pid" >"$pid_file"
echo "PID: $watch_pid"
echo "Log: $log_file"
echo "PID file: $pid_file"
echo "Follow log: tail -f $log_file"
