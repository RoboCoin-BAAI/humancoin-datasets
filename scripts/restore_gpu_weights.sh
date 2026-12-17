#!/usr/bin/env bash
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
source_models="${SOURCE_MODELS:-/share/project/liuyou/humancoin/code}"
source_gaze="${SOURCE_GAZE:-/share/project/qmh/Humancoin_Data_Pipeline/gaze_pipeline}"

mode=${1:---restore}
if (( $# > 1 )) || [[ $mode != --restore && $mode != --clean ]]; then
    echo "Usage: bash scripts/restore_gpu_weights.sh [--restore|--clean]" >&2
    exit 2
fi

sources=()
targets=()
register_weight() {
    sources+=("$1")
    targets+=("$2")
}

for name in model_best_bp2_serialize.pth cfg.yaml; do
    register_weight "$source_models/Fast-FoundationStereo/weights/23-36-37/$name" \
      "$repo/third_party/Fast-FoundationStereo/weights/23-36-37/$name"
done
for name in model.safetensors encoder.safetensors; do
    register_weight "$source_models/ego_hands_pose/video_reconstruction/weights/$name" \
      "$repo/third_party/ego_hands_pose/video_reconstruction/weights/$name"
done
for name in checkpoint-main.pth checkpoint-gaze.pth encoder.jit; do
    register_weight "$source_gaze/ckpt/$name" "$repo/gaze_pipeline/ckpt/$name"
done
for name in orion_32m_stereo_ftl.safetensors orion_s_det_rtmdet_s.safetensors; do
    register_weight "$source_models/orion/weights/$name" "$repo/third_party/orion/weights/$name"
done

die() { echo "$*" >&2; exit 1; }
orion_dir="$repo/third_party/orion/weights"
# Only detach the known legacy directory link. Never copy into shared storage.
if [[ -L $orion_dir ]]; then
    [[ -d $orion_dir && $orion_dir -ef $source_models/orion/weights ]] ||
        die "Unexpected symlink: $orion_dir"
    [[ $(realpath -m -- "${orion_dir%/*}") == "${orion_dir%/*}" ]] || die "Unsafe parent: $orion_dir"
    unlink -- "$orion_dir"
fi

# Preflight all paths before copying or deleting any files.
for i in "${!targets[@]}"; do
    src=${sources[i]}
    dst=${targets[i]}
    [[ ! -L $dst && $(realpath -m -- "$dst") == "$dst" ]] || die "Unsafe target: $dst"
    [[ ! -e $dst || -f $dst ]] || die "Not a regular file: $dst"
    if [[ $mode == --clean && ! -e $dst ]]; then continue; fi
    [[ -f $src && -r $src ]] || die "Missing or unreadable source: $src"
    [[ ! $src -ef $dst ]] || die "Source and target are identical paths: $dst"
done

partial=
trap 'if [[ -n $partial ]]; then rm -f -- "$partial"; fi' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
for i in "${!targets[@]}"; do
    src=${sources[i]}
    dst=${targets[i]}
    if [[ $mode == --clean ]]; then
        [[ -f $dst ]] || continue
        cmp -s -- "$src" "$dst" || die "Keeping unverified local file: $dst"
        rm -- "$dst"
        echo "Removed local copy: $dst"
    elif [[ -f $dst ]] && cmp -s -- "$src" "$dst"; then
        echo "Already verified: $dst"
    else
        mkdir -p -- "${dst%/*}"
        echo "Restoring: $dst"
        partial=$(mktemp -- "$dst.XXXXXXXX.partial")
        cp -- "$src" "$partial"
        cmp -s -- "$src" "$partial" || die "Verification failed: $dst"
        chmod --reference="$src" -- "$partial"
        mv -fT -- "$partial" "$dst"
        partial=
        echo "Restored: $dst"
    fi
done
