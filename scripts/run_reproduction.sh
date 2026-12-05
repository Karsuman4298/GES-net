#!/usr/bin/env bash
set -euo pipefail

# Run every full-model protocol represented in the paper/released repository.
# Override EPOCHS=... for a smoke run; paper setting is 200 epochs.
EPOCHS="${EPOCHS:-200}"
DATA_ROOT="${DATA_ROOT:-data}"
RESULTS_DIR="${RESULTS_DIR:-results}"
JIGSAWS_CLIP="${JIGSAWS_CLIP:-${DATA_ROOT}/JIGSAWS/clip_gestures.npy}"
RARP_CLIP="${RARP_CLIP:-utils/rarp_gesture_clip_feat.npy}"

python main.py -setting LOSO3 -task_name NP -epo "$EPOCHS" \
  -clip_path "$JIGSAWS_CLIP" --data-root "$DATA_ROOT" --results-dir "$RESULTS_DIR"
python main.py -setting LOUO -task_name All_NP -epo "$EPOCHS" \
  -clip_path "$JIGSAWS_CLIP" --data-root "$DATA_ROOT" --results-dir "$RESULTS_DIR"
python main.py -setting LOSO3 -task_name SU -epo "$EPOCHS" \
  -clip_path "$JIGSAWS_CLIP" --data-root "$DATA_ROOT" --results-dir "$RESULTS_DIR"
python main.py -setting LOUO -task_name All_SU -epo "$EPOCHS" \
  -clip_path "$JIGSAWS_CLIP" --data-root "$DATA_ROOT" --results-dir "$RESULTS_DIR"
python main.py -setting 4fold -task_name RARP -epo "$EPOCHS" \
  -clip_path "$RARP_CLIP" --data-root "$DATA_ROOT" --results-dir "$RESULTS_DIR"

echo "All fold runs finished. CSV summaries are in ${RESULTS_DIR}/."
