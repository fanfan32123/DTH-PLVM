#!/usr/bin/env python
from __future__ import annotations
import math
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]


def sem(x):
    a=np.asarray(x,dtype=float); a=a[np.isfinite(a)]
    if len(a)<=1: return 0.0
    return float(a.std(ddof=1)/math.sqrt(len(a)))


def summarize(g: pd.DataFrame) -> pd.DataFrame:
    rows=[]
    if g.empty: return pd.DataFrame()
    for keys,d in g.groupby(['dataset','mechanism','comparison','subset']):
        rows.append({
            'dataset':keys[0],'mechanism':keys[1],'comparison':keys[2],'subset':keys[3],
            'n_seeds':d['seed'].nunique(),
            'baseline_rmse_mean':d['baseline_rmse'].mean(),
            'candidate_rmse_mean':d['candidate_rmse'].mean(),
            'rmse_gain_pct_mean':d['rmse_gain_pct'].mean(),
            'rmse_gain_pct_seed_sem':sem(d['rmse_gain_pct']),
            'baseline_mae_mean':d['baseline_mae'].mean(),
            'candidate_mae_mean':d['candidate_mae'].mean(),
            'mean_n':d['n'].mean(),
        })
    return pd.DataFrame(rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--result-root', type=Path, default=ROOT/'result')
    args=parser.parse_args()
    RESULT=args.result_root
    gp=RESULT/'REGIME_PAIRED_GAINS.csv'
    ap=RESULT/'MECHANISM_ACTIVATION.csv'
    if not gp.exists():
        raise SystemExit('Missing result/REGIME_PAIRED_GAINS.csv; run analyze_regime_metrics.py first.')
    gains=pd.read_csv(gp)
    summary=summarize(gains)

    slow=summary[(summary['mechanism']=='slow') & (summary['subset'].isin(['all','high_drift']))].copy()
    jump=summary[(summary['mechanism']=='jump') & (summary['subset'].isin(['all','abrupt']))].copy()
    slow.to_csv(RESULT/'TABLE_SLOW_SPECIALIZED.csv',index=False)
    jump.to_csv(RESULT/'TABLE_JUMP_SPECIALIZED.csv',index=False)

    if ap.exists():
        act=pd.read_csv(ap)
        if not act.empty:
            keys=['dataset','model','variant','mechanism','activation_metric']
            num=[c for c in ['target_to_normal_ratio','spearman_score_activation','slow_mean_lag1_autocorr','slow_mean_total_variation'] if c in act]
            rows=[]
            for k,d in act.groupby(keys,dropna=False):
                r=dict(zip(keys,k)); r['n_seeds']=d['seed'].nunique()
                for c in num:
                    r[c+'_mean']=d[c].mean()
                    r[c+'_seed_sem']=sem(d[c])
                rows.append(r)
            pd.DataFrame(rows).to_csv(RESULT/'TABLE_MECHANISM_SPECIALIZED.csv',index=False)

    print('\n=== SLOW PAPER TABLE: overall vs high-drift ===')
    print(slow.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    print('\n=== JUMP PAPER TABLE: overall vs abrupt ===')
    print(jump.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    print('\nWrote result/TABLE_SLOW_SPECIALIZED.csv and result/TABLE_JUMP_SPECIALIZED.csv')

if __name__=='__main__': main()
