#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ $# -eq 0 ]]; then
    echo "Usage: bash scripts/tashizhineng/run_background.sh --start-batch 1 --end-batch 2 --keep-local" >&2
    exit 2
fi

python_bin="${TASHIZHINENG_PYTHON:-}"
if [[ -z "$python_bin" ]]; then
    if [[ -n "${VIRTUAL_ENV:-}" ]]; then
        python_bin="$VIRTUAL_ENV/bin/python"
    elif [[ -x /opt/ego/bin/python ]]; then
        python_bin=/opt/ego/bin/python
    else
        python_bin=python3
    fi
fi
command -v "$python_bin" >/dev/null || { echo "Python not found: $python_bin" >&2; exit 2; }

log_dir="$HOME/logs/tashizhineng"
mkdir -p "$log_dir"
run_id="$(date +%Y%m%d_%H%M%S)_$$"
log_file="$log_dir/pipeline_$run_id.log"
pid_file="$log_dir/pipeline_$run_id.pid"

cd "$repo_dir"
nohup "$python_bin" -u scripts/tashizhineng/pipeline.py "$@" </dev/null >"$log_file" 2>&1 &
pipeline_pid=$!
echo "$pipeline_pid" >"$pid_file"
echo "PID: $pipeline_pid"
echo "Log: $log_file"
echo "PID file: $pid_file"
