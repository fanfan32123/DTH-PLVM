#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python experiments/verify_new_data_package.py
GPUS="${GPUS:-0,1,2,3,4,5}"
EPOCHS="${EPOCHS:-40}"
FORCE_ARGS=()
if [[ "${1:-}" == "--force" ]]; then FORCE_ARGS+=(--force); fi
python experiments/prepare_teacher_datasets.py
python experiments/run_matrix.py \
  --matrix configs/new_teacher_multiseed_matrix.csv \
  --gpus "$GPUS" --epochs "$EPOCHS" "${FORCE_ARGS[@]}"
python experiments/aggregate_multiseed.py
python experiments/analyze_regime_metrics.py
python experiments/build_specialized_paper_tables.py
