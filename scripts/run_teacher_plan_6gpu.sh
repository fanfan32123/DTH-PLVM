#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Same seed and same original source architecture for every method.
# No pretrained/frozen-backbone warm-start is used.
# Slow variants alone use chronological condition-balanced TBPTT because c_t is persistent.
python experiments/run_suite.py --suite all --gpus 0,1,2,3,4,5 --seed 2048 "$@"
python experiments/aggregate_results.py
python experiments/analyze_slow_diagnostics.py || true
