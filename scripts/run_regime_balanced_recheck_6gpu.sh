#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
GPUS="${GPUS:-0,1,2,3,4,5}"
EPOCHS="${EPOCHS:-30}"
FORCE_ARGS=()
if [[ "${1:-}" == "--force" ]]; then FORCE_ARGS+=(--force); fi
python experiments/verify_new_data_package.py
python experiments/validate_teacher_datasets.py
python experiments/verify_v6_slow_and_data.py
python experiments/run_matrix.py \
  --matrix configs/regime_balanced_core_recheck_matrix.csv \
  --gpus "$GPUS" --epochs "$EPOCHS" "${FORCE_ARGS[@]}" \
  --extra --patience 6
python experiments/aggregate_results.py
python experiments/analyze_slow_diagnostics.py
python experiments/analyze_regime_metrics.py
python experiments/build_specialized_paper_tables.py
