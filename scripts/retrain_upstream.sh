#!/usr/bin/env bash
set -euo pipefail

# Retrain every implemented full-model fold with the authors' upstream loss
# weights. Results/checkpoints go to a separate directory by default so the
# previous paper-formula run remains available for comparison.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

RESULTS_DIR="${RESULTS_DIR:-results_upstream}"
export RESULTS_DIR

exec bash scripts/run_reproduction.sh
