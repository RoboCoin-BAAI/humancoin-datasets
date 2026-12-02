#!/usr/bin/env bash
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source_models="${SOURCE_MODELS:-/share/project/liuyou/humancoin/code}"
source_gaze="${SOURCE_GAZE:-/share/project/qmh/Humancoin_Data_Pipeline/gaze_pipeline}"

copy_weight() {
    local source="$1" target="$2"
    test -f "$source" || { echo "Missing source: $source" >&2; exit 1; }
    mkdir -p "$(dirname -- "$target")"
    cp -- "$source" "$target.partial"
    cmp -s -- "$source" "$target.partial" || { echo "Verification failed: $target" >&2; exit 1; }
    mv -- "$target.partial" "$target"
    echo "Restored: $target"
}

for name in model_best_bp2_serialize.pth cfg.yaml; do
    copy_weight "$source_models/Fast-FoundationStereo/weights/23-36-37/$name" \
      "$repo/third_party/Fast-FoundationStereo/weights/23-36-37/$name"
done
for name in model.safetensors encoder.safetensors; do
    copy_weight "$source_models/ego_hands_pose/video_reconstruction/weights/$name" \
      "$repo/third_party/ego_hands_pose/video_reconstruction/weights/$name"
done
for name in checkpoint-main.pth checkpoint-gaze.pth encoder.jit; do
    copy_weight "$source_gaze/ckpt/$name" "$repo/gaze_pipeline/ckpt/$name"
done
