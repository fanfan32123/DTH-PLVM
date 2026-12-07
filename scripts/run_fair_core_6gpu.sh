#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
GPUS="${GPUS:-0,1,2,3,4,5}"
EPOCHS="${EPOCHS:-40}"
FORCE=""
[[ "${1:-}" == "--force" ]] && FORCE="--force"
python experiments/verify_new_data_package.py
python experiments/dataset_dynamics_diagnostics.py
python experiments/run_matrix.py --matrix configs/fair_core_matrix.csv --gpus "$GPUS" --epochs "$EPOCHS" $FORCE
python experiments/aggregate_results.py
python experiments/analyze_slow_diagnostics.py
python experiments/analyze_regime_metrics.py
python experiments/build_specialized_paper_tables.py
