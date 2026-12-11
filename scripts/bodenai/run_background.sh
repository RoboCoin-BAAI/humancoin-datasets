#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
log_dir="$HOME/logs/bodenai"
mkdir -p "$log_dir"
run_id="$(date +%Y%m%d_%H%M%S)_$$"
log_file="$log_dir/pipeline_$run_id.log"
pid_file="$log_dir/pipeline_$run_id.pid"

if [ "$#" -eq 0 ]; then
    echo "Usage: bash scripts/bodenai/run_background.sh --start-batch 1 --end-batch 190 --delete-local"
    exit 1
fi

resolve_python() {
    if [[ -n "${PYTHON:-}" && -x "${PYTHON}" ]]; then
        printf '%s\n' "$PYTHON"
        return
    fi
    for candidate in \
        /opt/ego/bin/python \
        "$HOME/anaconda3/envs/ego/bin/python" \
        /root/anaconda3/envs/ego/bin/python \
        /opt/conda/envs/ego/bin/python \
        "$(command -v python3 2>/dev/null || true)" \
        "$(command -v python 2>/dev/null || true)"
    do
        if [[ -n "$candidate" && -x "$candidate" ]]; then
            printf '%s\n' "$candidate"
            return
        fi
    done
    echo "No python interpreter found. Set PYTHON=/path/to/python" >&2
    exit 1
}

py="$(resolve_python)"
args=("$@")
has_python_flag=0
for arg in "${args[@]}"; do
    case "$arg" in
        --python|--python=*) has_python_flag=1 ;;
    esac
done
if [[ "$has_python_flag" -eq 0 ]]; then
    args+=(--python "$py")
fi

cd "$repo_dir"
nohup "$py" -u scripts/bodenai/run_batches.py "${args[@]}" \
    </dev/null >"$log_file" 2>&1 &
pipeline_pid=$!
echo "$pipeline_pid" >"$pid_file"
echo "Python: $py"
echo "PID: $pipeline_pid"
echo "Log: $log_file"
echo "PID file: $pid_file"
echo "Follow log: tail -f $log_file"
