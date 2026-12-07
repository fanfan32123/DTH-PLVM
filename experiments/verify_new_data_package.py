#!/usr/bin/env python
from pathlib import Path
import csv, json, sys
ROOT=Path(__file__).resolve().parents[1]
ACTIVE=['REFORMER','HLT4','CO2ABS','CO2COMP']
errors=[]
for ds in ACTIVE:
    base=ROOT/'data'/ds
    if not base.is_dir(): errors.append(f'missing data/{ds}')
    for sp in ['train','val','test']:
        files=list((base/sp).glob('*.csv')) if (base/sp).exists() else []
        if not files: errors.append(f'missing CSVs: data/{ds}/{sp}')
for old in ['HLT','PD']:
    if (ROOT/'data'/old).exists(): errors.append(f'old dataset still active: data/{old}')
for matrix in ['new_teacher_core_matrix.csv','experiment_matrix.csv','ablation_matrix_complete.csv','new_teacher_multiseed_matrix.csv']:
    p=ROOT/'configs'/matrix
    with p.open(encoding='utf-8-sig',newline='') as f:
        dss={r['dataset'] for r in csv.DictReader(f)}
    if not dss.issubset(set(ACTIVE)) or not set(ACTIVE).issubset(dss):
        errors.append(f'{matrix}: datasets={sorted(dss)}')
if errors:
    print('[FAIL] NEW DATA PACKAGE CHECK')
    for e in errors: print(' -',e)
    sys.exit(1)
print('[OK] NEW DATA PACKAGE CHECK')
print('Active datasets:', ', '.join(ACTIVE))
for ds in ACTIVE:
    info=json.loads((ROOT/'data'/ds/'dataset_info.json').read_text(encoding='utf-8'))
    print(f" - {ds}: input_dim={info['input_dim']}, target={info['target_column_in_prepared_csv']}, conditions={list(info['conditions'])}")
print('Old HLT/PD are not active under data/.')
