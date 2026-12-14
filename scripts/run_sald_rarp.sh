#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
FOLDS=(
  --fold F1=data/RARP/4fold/F1
  --fold F2=data/RARP/4fold/F2
  --fold F3=data/RARP/4fold/F3
  --fold F4=data/RARP/4fold/F4
)
read -r -a VARIANT_ARGS <<< "${VARIANTS:-gesnet masked sald}"

python experiments/gesnet_sald/train.py \
  --task-name RARP \
  --clip-path utils/rarp_gesture_clip_feat.npy \
  "${FOLDS[@]}" \
  --variants "${VARIANT_ARGS[@]}" \
  --epochs "${EPOCHS:-200}" \
  --batch-size "${BATCH_SIZE:-8}" \
  --grad-accum-steps "${GRAD_ACCUM_STEPS:-1}" \
  --seed "${SEED:-3407}" \
  --mask-prob "${MASK_PROB:-0.05}" \
  --sald-coef "${SALD_COEF:-0.1}" \
  --temperature "${TEMPERATURE:-1.0}" \
  --output-dir "${OUTPUT_DIR:-results_sald/RARP_4fold}"
