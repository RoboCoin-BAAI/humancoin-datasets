#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/../.."
mkdir -p "$HOME/logs/jingdong_gpu"
log="$HOME/logs/jingdong_gpu/pipeline_$(date +%Y%m%d_%H%M%S)_$$.log"
nohup /opt/ego/bin/python -u scripts/jingdong/gpu_pipeline.py "$@" >"$log" 2>&1 </dev/null &
echo "PID: $!"
echo "Log: $log"
echo "Follow log: tail -f $log"
