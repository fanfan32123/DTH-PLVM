#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
echo "[NEW-DATA PACKAGE] Running 5-seed paper-core experiments on the four teacher datasets"
exec bash scripts/run_new_teacher_multiseed_6gpu.sh "$@"
