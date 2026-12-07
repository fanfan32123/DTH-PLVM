#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python experiments/aggregate_results.py
python experiments/analyze_slow_diagnostics.py
python experiments/analyze_regime_metrics.py "$@"
python experiments/build_specialized_paper_tables.py
