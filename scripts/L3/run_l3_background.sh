#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd -- "$repo"
python=${PIPELINE_PYTHON:-/opt/ego/bin/python}
log_dir=${L3_LOG_DIR:-"$repo/logs/L3"}

if (( $# == 0 )); then
  set -- --start-batch 1 --end-batch 13
fi
if [[ $1 == --help || $1 == -h ]]; then
  exec "$python" scripts/L3/batch_pipeline.py --help
fi

if [[ -z ${DASHSCOPE_API_KEY:-} && -f $HOME/.config/humancoin/dashscope.env ]]; then
  source "$HOME/.config/humancoin/dashscope.env"
fi

command -v "$python" >/dev/null
mkdir -p -- "$log_dir"
log=$(mktemp -- "$log_dir/batch_pipeline_$(date +%Y%m%d_%H%M%S)_XXXXXX.log")
nohup "$python" -u scripts/L3/batch_pipeline.py "$@" >"$log" 2>&1 </dev/null &
printf 'PID=%s\n日志=%s\n查看日志：tail -f -- %q\n' "$!" "$log" "$log"
