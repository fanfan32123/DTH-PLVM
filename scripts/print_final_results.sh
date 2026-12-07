#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python experiments/aggregate_results.py
