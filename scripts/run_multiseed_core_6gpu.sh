#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
echo "[NEW-DATA PACKAGE] Running 5-seed core experiments on REFORMER, HLT4, CO2ABS, CO2COMP"
exec bash scripts/run_new_teacher_multiseed_6gpu.sh "$@"
