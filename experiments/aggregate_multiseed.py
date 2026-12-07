#!/usr/bin/env python
from __future__ import annotations
from pathlib import Path
import math
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
RESULT=ROOT/'result'


def sem(x):
    x=pd.Series(x).dropna().astype(float)
    return float(x.std(ddof=1)/math.sqrt(len(x))) if len(x)>1 else float('nan')


def main():
    frames=[]
    for p in RESULT.glob('*/metrics.csv'):
        try: frames.append(pd.read_csv(p))
        except Exception: pass
    if not frames:
        print('No metrics.csv files found.'); return
    df=pd.concat(frames,ignore_index=True)
    metrics=[c for c in ['macro_rmse','macro_mae','macro_mape','macro_r2','macro_sep','macro_bias','pooled_rmse','pooled_mae','pooled_r2','pooled_sep','pooled_bias'] if c in df]
    group_cols=['dataset','model','variant']
    rows=[]
    for key,g in df.groupby(group_cols,dropna=False):
        row=dict(zip(group_cols,key)); row['n_seeds']=int(g['seed'].nunique()) if 'seed' in g else 1
        row['seeds']=','.join(map(str,sorted(g['seed'].dropna().astype(int).unique()))) if 'seed' in g else ''
        for m in metrics:
            row[m+'_seed_mean']=float(g[m].mean())
            row[m+'_seed_sem']=sem(g[m])
        rows.append(row)
    out=pd.DataFrame(rows).sort_values(group_cols)
    out.to_csv(RESULT/'MULTISEED_SUMMARY.csv',index=False)
    core=out[(out['model'].isin(['legacy_oc_ndplvm','tts_oc_ndplvm']))]
    core.to_csv(RESULT/'MULTISEED_CORE_SUMMARY.csv',index=False)
    print(out.to_string(index=False))
    print('\nWrote result/MULTISEED_SUMMARY.csv and result/MULTISEED_CORE_SUMMARY.csv')

if __name__=='__main__': main()
