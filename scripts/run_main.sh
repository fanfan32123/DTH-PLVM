#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
echo "[NEW-DATA PACKAGE] Running the 4 teacher datasets: REFORMER, HLT4, CO2ABS, CO2COMP"
exec bash scripts/run_new_teacher_core_6gpu.sh "$@"
