#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_dir"

if [[ $# -eq 0 ]]; then
    echo "Usage: bash scripts/wujiedongli/run_background.sh [--setup-nvidia] --start-batch 1 --end-batch 6 --workers 5 --jobs 16 --resume-ks3 --keep-local" >&2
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
    echo "Put --setup-nvidia first to prepare the converter before launch. Use it alone to check the environment."
    exec "$python_bin" scripts/wujiedongli/pipeline.py "$@"
fi

if [[ "$1" == --setup-nvidia ]]; then
    shift
    python_bin="$(command -v "$python_bin")"
    export PATH="$(dirname "$python_bin"):$PATH"
    nvidia="$repo_dir/third_party/Multi-Frequency-LeRobot/format_convert/wujiedongli/nvidia"
    export WUJIEDONGLI_NVIDIA_PYTHON="${WUJIEDONGLI_NVIDIA_PYTHON:-$nvidia/.venv/bin/python}"
    for tool in ffmpeg ffprobe; do
        "$tool" -version >/dev/null
    done
    "$python_bin" -c 'from humancoin import HumanCOINDataset'
    if [[ "$WUJIEDONGLI_NVIDIA_PYTHON" == "$nvidia/.venv/bin/python" ]]; then
        if [[ ! -x "$WUJIEDONGLI_NVIDIA_PYTHON" ]]; then
            "$python_bin" -m venv --system-site-packages "$nvidia/.venv"
        fi
        revision="$(sed -n 's/.*huggingface\/lerobot\.git@\([0-9a-f]\{40\}\).*/\1/p' "$nvidia/pyproject.toml")"
        [[ "$revision" =~ ^[0-9a-f]{40}$ ]] || { echo "Missing LeRobot revision" >&2; exit 2; }
        if ! "$WUJIEDONGLI_NVIDIA_PYTHON" -c 'import importlib.metadata as md, sys
sys.exit(not any(sys.argv[1] in (dist.read_text("direct_url.json") or "")
                 for dist in md.distributions(name="lerobot")))' "$revision"; then
            "$WUJIEDONGLI_NVIDIA_PYTHON" -m pip install --require-virtualenv --no-deps --no-build-isolation \
                "lerobot @ https://codeload.github.com/huggingface/lerobot/zip/$revision"
        fi
    fi
    "$WUJIEDONGLI_NVIDIA_PYTHON" "$nvidia/convert_v3_to_v2.py" --help >/dev/null
    echo "Main: $python_bin | NVIDIA: $WUJIEDONGLI_NVIDIA_PYTHON | FFmpeg: $(command -v ffmpeg)"
    if [[ $# -eq 0 ]]; then exit 0; fi
    if [[ " $* " != *" --dry-run "* ]]; then
        : "${DASHSCOPE_API_KEY:?Export DASHSCOPE_API_KEY before launch}"
        : "${DASHSCOPE_BASE_URL:?Export DASHSCOPE_BASE_URL before launch}"
    fi
fi

log_dir="${WUJIEDONGLI_LOG_DIR:-$HOME/data/wujiedongli_humancoin/pipeline}"
mkdir -p "$log_dir"
log_file="$(mktemp "$log_dir/background_XXXXXXXX.log")"
pid_file="${log_file%.log}.pid"

nohup "$python_bin" -u scripts/wujiedongli/pipeline.py "$@" </dev/null >"$log_file" 2>&1 &
printf '%s\n' "$!" >"$pid_file"
printf 'PID: %s\nLog: %s\nPID file: %s\n' "$!" "$log_file" "$pid_file"
