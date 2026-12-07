#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
echo "[redirect] This package is NEW-DATA ONLY. run_v2_all_6gpu.sh now runs the four teacher datasets."
exec bash scripts/run_new_teacher_all_6gpu.sh "$@"
