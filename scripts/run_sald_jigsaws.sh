#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
TASK="${TASK:-NP}"
SETTING="${SETTING:-LOSO3}"
case "$TASK:$SETTING" in
  NP:LOSO3|SU:LOSO3) FOLD_COUNT=5 ;;
  NP:LOUO) FOLD_COUNT=7 ;;
  SU:LOUO) FOLD_COUNT=8 ;;
  *) echo "Supported JIGSAWS combinations: NP/LOSO3, SU/LOSO3, NP/LOUO, SU/LOUO" >&2; exit 2 ;;
esac

# The upstream LOUO runs use All_NP/All_SU, which normalizes scores over
# 7--30. LOSO uses NP/SU and their task-specific score ranges.
MODEL_TASK="$TASK"
if [[ "$SETTING" == "LOUO" ]]; then
  MODEL_TASK="All_${TASK}"
fi

FOLDS=()
for ((i=1; i<=FOLD_COUNT; i++)); do
  FOLDS+=(--fold "${i}out=data/JIGSAWS/${TASK}/${SETTING}/${i}out")
done
read -r -a VARIANT_ARGS <<< "${VARIANTS:-gesnet masked sald}"

python experiments/gesnet_sald/train.py \
  --task-name "$MODEL_TASK" \
  --clip-path data/JIGSAWS/clip_gestures.npy \
  "${FOLDS[@]}" \
  --variants "${VARIANT_ARGS[@]}" \
  --epochs "${EPOCHS:-200}" \
  --batch-size "${BATCH_SIZE:-8}" \
  --grad-accum-steps "${GRAD_ACCUM_STEPS:-1}" \
  --seed "${SEED:-3407}" \
  --mask-prob "${MASK_PROB:-0.05}" \
  --sald-coef "${SALD_COEF:-0.1}" \
  --temperature "${TEMPERATURE:-1.0}" \
  --output-dir "${OUTPUT_DIR:-results_sald/${TASK}_${SETTING}}"
