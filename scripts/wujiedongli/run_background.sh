#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_dir"

if [[ $# -eq 0 ]]; then
    echo "Usage: bash scripts/wujiedongli/run_background.sh --start-batch 1 --end-batch 6 --workers 6 --jobs 16 --keep-local" >&2
    exit 2
fi

python_bin="${WUJIEDONGLI_PYTHON:-}"
if [[ -z "$python_bin" ]]; then
    if [[ -n "${VIRTUAL_ENV:-}" ]]; then
        python_bin="$VIRTUAL_ENV/bin/python"
    elif [[ -x /opt/ego/bin/python ]]; then
        python_bin=/opt/ego/bin/python
    elif [[ -x .venv/bin/python ]]; then
        python_bin=.venv/bin/python
    else
        python_bin=python3
    fi
fi
command -v "$python_bin" >/dev/null || { echo "Python not found: $python_bin" >&2; exit 2; }
if [[ "$1" == --help || "$1" == -h ]]; then
    exec "$python_bin" scripts/wujiedongli/pipeline.py "$@"
fi

log_dir="${WUJIEDONGLI_LOG_DIR:-$HOME/data/wujiedongli_humancoin/pipeline}"
mkdir -p "$log_dir"
log_file="$(mktemp "$log_dir/background_XXXXXXXX.log")"
pid_file="${log_file%.log}.pid"

nohup "$python_bin" -u scripts/wujiedongli/pipeline.py "$@" </dev/null >"$log_file" 2>&1 &
printf '%s\n' "$!" >"$pid_file"
printf 'PID: %s\nLog: %s\nPID file: %s\n' "$!" "$log_file" "$pid_file"
