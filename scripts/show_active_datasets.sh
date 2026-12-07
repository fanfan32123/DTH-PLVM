#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
echo "Active datasets under data/:"
for d in REFORMER HLT4 CO2ABS CO2COMP; do
  if [[ -d "data/$d" ]]; then
    echo "  [OK] $d"
    find "data/$d" -type f -name '*.csv' | wc -l | awk '{print "       csv files: "$1}'
  else
    echo "  [MISSING] $d"
  fi
done
if [[ -d data/HLT || -d data/PD ]]; then
  echo "[ERROR] Old HLT/PD is still active."; exit 1
fi
echo "[OK] Old HLT/PD are not active in this new-data-only package."
