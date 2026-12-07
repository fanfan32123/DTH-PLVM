#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python experiments/run_suite.py --suite mechanism --gpus 0,1,2,3,4,5 --seed 2048 "$@"
python experiments/aggregate_results.py
python experiments/analyze_slow_diagnostics.py || true
