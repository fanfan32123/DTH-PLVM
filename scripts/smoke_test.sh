#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

bash scripts/verify_data_integrity.sh
python experiments/verify_original_sources_immutable.py
python experiments/verify_final_mechanisms.py
python experiments/smoke_models.py
python experiments/smoke_plvm_trainer_integration.py

TMP=/tmp/ts_oc_ndplvm_final_smoke
rm -rf "$TMP"
python experiments/run_experiment.py --dataset HLT --model legacy_oc_ndplvm --variant full \
  --device cpu --epochs 1 --patience 1 --max-train-windows-per-condition 8 \
  --max-test-points-per-condition 20 --out-root "$TMP" --overwrite >/tmp/final_legacy.log
python experiments/run_experiment.py --dataset HLT --model tts_oc_ndplvm --variant base_reproduction \
  --device cpu --epochs 1 --patience 1 --max-train-windows-per-condition 8 \
  --max-test-points-per-condition 20 --out-root "$TMP" --overwrite >/tmp/final_base.log
python - <<'PY'
from pathlib import Path
import pandas as pd
r=Path('/tmp/ts_oc_ndplvm_final_smoke')
a=pd.read_csv(r/'HLT_H1_KNOWN_legacy_oc_ndplvm_full_s2048'/'metrics.csv').iloc[0]
b=pd.read_csv(r/'HLT_H1_KNOWN_tts_oc_ndplvm_base_reproduction_s2048'/'metrics.csv').iloc[0]
for k in ['macro_rmse','macro_mae','macro_r2','pooled_rmse','pooled_r2']:
    if abs(float(a[k])-float(b[k])) > 1e-12:
        raise SystemExit(f'base reproduction mismatch {k}: {a[k]} vs {b[k]}')
print('[ok] one-epoch Original == base_reproduction')
PY

# Hamiltonian uses the normal rolling-window path and trains jointly; Full exercises persistent Slow.
python experiments/run_experiment.py --dataset HLT --model tts_oc_ndplvm --variant hamiltonian_only \
  --device cpu --epochs 1 --patience 1 --max-train-windows-per-condition 8 \
  --max-test-points-per-condition 20 --out-root "$TMP" --overwrite >/tmp/final_ham.log
python experiments/run_experiment.py --dataset HLT --model tts_oc_ndplvm --variant full \
  --device cpu --epochs 1 --patience 1 --slow-tbptt 4 --max-train-windows-per-condition 8 \
  --max-test-points-per-condition 20 --out-root "$TMP" --overwrite >/tmp/final_full.log

python - <<'PY'
import numpy as np
from src.metrics import regression_metrics,standard_error
m=regression_metrics(np.array([1.,2.,3.,4.]),np.array([1.1,1.9,2.8,4.2]))
for k in ['rmse','mae','mape','r2','sep','bias','bias_se']:
    assert k in m and np.isfinite(m[k])
assert standard_error([.1,.2,.3])>0
print('[ok] quality metrics + condition-level SE finite')
PY

echo '[smoke] Hamiltonian-restored + strict Slow/Jump package passed'
