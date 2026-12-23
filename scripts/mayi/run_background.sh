#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
log_dir="$HOME/logs/mayi"
mkdir -p "$log_dir"
run_id="$(date +%Y%m%d_%H%M%S)_$$"
log_file="$log_dir/pipeline_$run_id.log"
pid_file="$log_dir/pipeline_$run_id.pid"

if [ "$#" -eq 0 ]; then
    echo "Usage:"
    echo "  bash scripts/mayi/run_background.sh --batch-id 1 --delete-local"
    echo "  bash scripts/mayi/run_background.sh --start-batch 1 --end-batch 19 --delete-local"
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

# Inject server defaults when the caller did not pass them explicitly.
flag_present=0
for arg in "$@"; do
    case "$arg" in
        --python) flag_present=$((flag_present | 1)) ;;
        --ffmpeg) flag_present=$((flag_present | 2)) ;;
        --ks3-tool) flag_present=$((flag_present | 4)) ;;
        --ks3-config) flag_present=$((flag_present | 8)) ;;
    esac
done
if [ $((flag_present & 1)) -eq 0 ]; then
    set -- "$@" --python "$MAYI_PYTHON"
fi
if [ $((flag_present & 2)) -eq 0 ]; then
    if [ -x /opt/ego/bin/ffmpeg ]; then
        set -- "$@" --ffmpeg /opt/ego/bin/ffmpeg
    elif [ -x /usr/bin/ffmpeg ]; then
        set -- "$@" --ffmpeg /usr/bin/ffmpeg
    fi
fi
if [ $((flag_present & 4)) -eq 0 ] && [ -x /opt/ks3/ks3util-2.18 ]; then
    set -- "$@" --ks3-tool /opt/ks3/ks3util-2.18
fi
if [ $((flag_present & 8)) -eq 0 ] && [ -f /opt/ks3/ks3util-config-team ]; then
    set -- "$@" --ks3-config /opt/ks3/ks3util-config-team
fi

nohup "$MAYI_PYTHON" -u scripts/mayi/run_batches.py "$@" \
    </dev/null >"$log_file" 2>&1 &
pipeline_pid=$!
echo "$pipeline_pid" >"$pid_file"
echo "PID: $pipeline_pid"
echo "Python: $MAYI_PYTHON"
echo "Args: $*"
echo "Log: $log_file"
echo "PID file: $pid_file"
echo "Follow log: tail -f $log_file"
