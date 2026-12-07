#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
echo "[NEW-DATA PACKAGE] Running high-level complete ablations on REFORMER, HLT4, CO2ABS, CO2COMP"
exec bash scripts/run_new_teacher_core_6gpu.sh "$@"
