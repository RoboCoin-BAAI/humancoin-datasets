#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
log_dir="$HOME/logs/mayi"
mkdir -p "$log_dir"
run_id="$(date +%Y%m%d_%H%M%S)_$$"
log_file="$log_dir/pipeline_$run_id.log"
pid_file="$log_dir/pipeline_$run_id.pid"

if [ "$#" -eq 0 ]; then
    echo "Usage: bash scripts/mayi/run_background.sh --batch-id 1 --delete-local"
    exit 1
fi

cd "$repo_dir"
if [ -x /opt/ego/bin/python ]; then
    MAYI_PYTHON="${MAYI_PYTHON:-/opt/ego/bin/python}"
elif [ -x "$HOME/anaconda3/envs/ego/bin/python" ]; then
    MAYI_PYTHON="${MAYI_PYTHON:-$HOME/anaconda3/envs/ego/bin/python}"
else
    MAYI_PYTHON="${MAYI_PYTHON:-python}"
fi

# Prefer explicit --python from caller; otherwise inject server ego interpreter.
has_python_flag=0
for arg in "$@"; do
    if [ "$arg" = "--python" ]; then
        has_python_flag=1
        break
    fi
done
if [ "$has_python_flag" -eq 0 ]; then
    set -- "$@" --python "$MAYI_PYTHON"
fi

nohup "$MAYI_PYTHON" -u scripts/mayi/run_batches.py "$@" \
    </dev/null >"$log_file" 2>&1 &
pipeline_pid=$!
echo "$pipeline_pid" >"$pid_file"
echo "PID: $pipeline_pid"
echo "Python: $MAYI_PYTHON"
echo "Log: $log_file"
echo "PID file: $pid_file"
echo "Follow log: tail -f $log_file"
