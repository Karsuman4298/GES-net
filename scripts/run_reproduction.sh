#!/usr/bin/env bash
set -euo pipefail

# Run every full-model protocol represented in the paper/released repository.
# Override EPOCHS=... for a smoke run; paper setting is 200 epochs.
EPOCHS="${EPOCHS:-200}"
BATCH_SIZE="${BATCH_SIZE:-8}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-1}"
DATA_ROOT="${DATA_ROOT:-data}"
RESULTS_DIR="${RESULTS_DIR:-results}"
JIGSAWS_CLIP="${JIGSAWS_CLIP:-${DATA_ROOT}/JIGSAWS/clip_gestures.npy}"
RARP_CLIP="${RARP_CLIP:-utils/rarp_gesture_clip_feat.npy}"
START_FROM="${START_FROM:-np_loso}"

STAGES=(np_loso np_louo su_loso su_louo rarp)
if [[ ! " ${STAGES[*]} " =~ " ${START_FROM} " ]]; then
  echo "Invalid START_FROM=${START_FROM}. Choose one of: ${STAGES[*]}" >&2
  exit 2
fi
RUN_STAGE=0

for STAGE in "${STAGES[@]}"; do
  if [[ "$STAGE" == "$START_FROM" ]]; then
    RUN_STAGE=1
  fi
  if [[ "$RUN_STAGE" -eq 0 ]]; then
    continue
  fi

  case "$STAGE" in
    np_loso)
      python main.py -setting LOSO3 -task_name NP -epo "$EPOCHS" \
        -bs "$BATCH_SIZE" --grad-accum-steps "$GRAD_ACCUM_STEPS" \
        -clip_path "$JIGSAWS_CLIP" --data-root "$DATA_ROOT" --results-dir "$RESULTS_DIR" ;;
    np_louo)
      python main.py -setting LOUO -task_name All_NP -epo "$EPOCHS" \
        -bs "$BATCH_SIZE" --grad-accum-steps "$GRAD_ACCUM_STEPS" \
        -clip_path "$JIGSAWS_CLIP" --data-root "$DATA_ROOT" --results-dir "$RESULTS_DIR" ;;
    su_loso)
      python main.py -setting LOSO3 -task_name SU -epo "$EPOCHS" \
        -bs "$BATCH_SIZE" --grad-accum-steps "$GRAD_ACCUM_STEPS" \
        -clip_path "$JIGSAWS_CLIP" --data-root "$DATA_ROOT" --results-dir "$RESULTS_DIR" ;;
    su_louo)
      python main.py -setting LOUO -task_name All_SU -epo "$EPOCHS" \
        -bs "$BATCH_SIZE" --grad-accum-steps "$GRAD_ACCUM_STEPS" \
        -clip_path "$JIGSAWS_CLIP" --data-root "$DATA_ROOT" --results-dir "$RESULTS_DIR" ;;
    rarp)
      python main.py -setting 4fold -task_name RARP -epo "$EPOCHS" \
        -bs "$BATCH_SIZE" --grad-accum-steps "$GRAD_ACCUM_STEPS" \
        -clip_path "$RARP_CLIP" --data-root "$DATA_ROOT" --results-dir "$RESULTS_DIR" ;;
  esac
done

echo "All fold runs finished. CSV summaries are in ${RESULTS_DIR}/."
