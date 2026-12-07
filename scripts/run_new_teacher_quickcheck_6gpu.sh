#!/usr/bin/env bash
# Engineering-only quick check. Do NOT use these limited-window numbers in the paper.
set -euo pipefail
cd "$(dirname "$0")/.."
GPUS="${GPUS:-0,1,2,3,4,5}"
python experiments/prepare_teacher_datasets.py
python experiments/validate_teacher_datasets.py
python experiments/run_matrix.py \
  --matrix configs/new_teacher_core_matrix.csv \
  --gpus "$GPUS" --epochs 5 --force \
  --extra --max-train-windows-per-condition 2000 --max-test-points-per-condition 500 --out-root result_quick
printf '\n[done] quick-check results are under result_quick/. They are only for code/runtime validation.\n'
