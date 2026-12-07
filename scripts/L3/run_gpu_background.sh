#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

python=${PIPELINE_PYTHON:-/opt/ego/bin/python}
if [[ ${1:-} == --help || ${1:-} == -h || $# == 0 ]]; then
  exec "$python" scripts/L3/gpu_pipeline.py --help
fi
log_dir=${L3_GPU_LOG_DIR:-"$PWD/logs/L3_gpu"}
mkdir -p -- "$log_dir"
log=$(mktemp -- "$log_dir/pipeline_$(date +%Y%m%d_%H%M%S)_XXXXXX.log")
nohup "$python" -u scripts/L3/gpu_pipeline.py "$@" >"$log" 2>&1 </dev/null &
printf 'PID=%s\n日志=%s\n查看日志：tail -f -- %q\n' "$!" "$log" "$log"
