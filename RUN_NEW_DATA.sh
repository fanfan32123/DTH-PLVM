#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
MODE="${1:-core}"
case "$MODE" in
  core) exec bash scripts/run_new_teacher_core_6gpu.sh --force ;;
  all) exec bash scripts/run_new_teacher_all_6gpu.sh --force ;;
  comparison|comparisons) exec bash scripts/run_new_teacher_comparisons_6gpu.sh --force ;;
  multiseed) exec bash scripts/run_new_teacher_multiseed_6gpu.sh --force ;;
  quick) exec bash scripts/run_new_teacher_quickcheck_6gpu.sh ;;
  *) echo "Usage: bash RUN_NEW_DATA.sh {core|all|comparisons|multiseed|quick}"; exit 2 ;;
esac
