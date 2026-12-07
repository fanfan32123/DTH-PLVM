#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
FORCE="${1:-}"
if [[ "$FORCE" == "--force" ]]; then
  bash scripts/run_new_teacher_core_6gpu.sh --force
  bash scripts/run_new_teacher_comparisons_6gpu.sh --force
else
  bash scripts/run_new_teacher_core_6gpu.sh
  bash scripts/run_new_teacher_comparisons_6gpu.sh
fi
python experiments/aggregate_results.py
python experiments/analyze_slow_diagnostics.py
python experiments/analyze_regime_metrics.py
python experiments/build_specialized_paper_tables.py
