#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ $# -eq 0 ]]; then
    echo "Usage: bash scripts/zhiyujishi/run_background.sh --batch-id 1 --keep-local" >&2
    exit 2
fi

python_bin="${ZHIYUJISHI_PYTHON:-}"
if [[ -z "$python_bin" ]]; then
    if [[ -n "${VIRTUAL_ENV:-}" ]]; then
        python_bin="$VIRTUAL_ENV/bin/python"
    elif [[ -x /opt/ego/bin/python ]]; then
        python_bin=/opt/ego/bin/python
    elif [[ -x "$repo_dir/.venv/bin/python" ]]; then
        python_bin="$repo_dir/.venv/bin/python"
    else
        python_bin=python3
    fi
fi
cd "$repo_dir"
command -v "$python_bin" >/dev/null || { echo "Python not found: $python_bin" >&2; exit 2; }

if [[ "$1" == --help || "$1" == -h ]]; then
    exec "$python_bin" scripts/zhiyujishi/pipeline.py "$@"
fi

log_dir="${ZHIYUJISHI_LOG_DIR:-$HOME/logs/zhiyujishi}"
mkdir -p "$log_dir"
run_id="$(date +%Y%m%d_%H%M%S)_$$"
log_file="$log_dir/pipeline_$run_id.log"
pid_file="$log_dir/pipeline_$run_id.pid"

nohup "$python_bin" -u scripts/zhiyujishi/pipeline.py "$@" </dev/null >"$log_file" 2>&1 &
pipeline_pid=$!
printf '%s\n' "$pipeline_pid" >"$pid_file"
printf 'PID: %s\nLog: %s\nPID file: %s\n' "$pipeline_pid" "$log_file" "$pid_file"
