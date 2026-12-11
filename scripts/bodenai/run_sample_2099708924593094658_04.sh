#!/usr/bin/env bash
# BodenAI sample session end-to-end commands.
# Session: 2099708924593094658_04
set -euo pipefail

REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
SRC="/home/zy/data/BodenAI/2099708924593094658_04"
OUT="/home/zy/data/BodenAI_humancoin/2099708924593094658_04"
SEG="$OUT/episode_0000000_1"
LEFT_VIDEO="$SEG/videos/chunk-000/observation.images.head_left_rectified/episode_000000.mp4"
ANN="$SEG/annotation/episode_000000_structured.json"
DEST="ks3://baai-eai-pwm/baai-eai-pwm-humancoin-waibu/BodenAI/bodenai_humancoin/"
PYTHON="${PYTHON:-$HOME/anaconda3/envs/ego/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON="$(command -v python3)"
fi

cd "$REPO"

echo "== 1) convert =="
# backup annotation if present
BACKUP=""
if [[ -f "$ANN" ]]; then
  BACKUP="$(mktemp -d /tmp/bodenai_ann_backup_XXXXXX)"
  cp -a "$SEG/annotation" "$BACKUP/annotation"
  echo "annotation backed up to $BACKUP"
fi
rm -rf "$OUT"
(
  cd "$REPO/third_party/Multi-Frequency-LeRobot"
  "$PYTHON" -m format_convert.bodenai.convert_bodenai \
    --source "$SRC" \
    --output-dir "$OUT"
)
# restore annotation
if [[ -n "$BACKUP" && -d "$BACKUP/annotation" ]]; then
  mkdir -p "$SEG/annotation"
  cp -a "$BACKUP/annotation/." "$SEG/annotation/"
  echo "annotation restored"
fi

echo "== 2) annotate =="
set -a
# prefer bodenai/mayi/aiou annotate.env if present
for envfile in \
  "$HOME/.config/bodenai/annotate.env" \
  "$HOME/.config/mayi/annotate.env" \
  "$HOME/.config/aiouzhineng/annotate.env"
do
  if [[ -f "$envfile" ]]; then
    # shellcheck disable=SC1090
    source "$envfile"
    echo "loaded $envfile"
    break
  fi
done
set +a
"$PYTHON" "$REPO/third_party/argus/review/base/run.py" \
  --data "$LEFT_VIDEO" \
  --output "$ANN" \
  --model qwen3.7-plus --sample-fps 1 --cap 0 --retry-once

echo "== 3) upload dry-run =="
"$PYTHON" -m humancoin_datasets.upload_data.bodenai.run \
  --batch-dir "$OUT" \
  --destination "$DEST" \
  --batch-id 1 \
  --dry-run

echo "== 4) upload (real) =="
echo "Uncomment to upload:"
echo "$PYTHON -m humancoin_datasets.upload_data.bodenai.run --batch-dir \"$OUT\" --destination \"$DEST\" --batch-id 1"

# "$PYTHON" -m humancoin_datasets.upload_data.bodenai.run \
#   --batch-dir "$OUT" \
#   --destination "$DEST" \
#   --batch-id 1

echo "done: $SEG"
