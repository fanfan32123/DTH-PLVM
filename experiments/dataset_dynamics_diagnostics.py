#!/usr/bin/env python
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[1]
DATASETS=['REFORMER','HLT4','CO2ABS','CO2COMP']

def ac1(x):
    x=np.asarray(x,float).reshape(-1)
    if len(x)<3 or np.std(x[:-1])<1e-12 or np.std(x[1:])<1e-12: return np.nan
    return float(np.corrcoef(x[:-1],x[1:])[0,1])

def main():
    rows=[]; cond=[]
    for ds in DATASETS:
        base=ROOT/'data'/ds
        info=json.loads((base/'dataset_info.json').read_text(encoding='utf-8'))
        for name in info['conditions']:
            tr=pd.read_csv(base/'train'/f'{name}.csv')
            va=pd.read_csv(base/'val'/f'{name}.csv')
            te=pd.read_csv(base/'test'/f'{name}.csv')
            xsc=StandardScaler().fit(tr.iloc[:,:-1])
            ysc=StandardScaler().fit(tr.iloc[:,-1:])
            full=pd.concat([tr,va,te],ignore_index=True)
            X=xsc.transform(full.iloc[:,:-1]); yz=ysc.transform(full.iloc[:,-1:])[:,0]
            ntr=len(tr); nv=len(va); off=ntr+nv
            yt=te.iloc[:,-1].to_numpy(float); yv=float(va.iloc[-1,-1])
            yp=np.r_[yv,yt[:-1]]
            pr=float(np.sqrt(np.mean((yt-yp)**2)))
            pm=float(np.mean(np.abs(yt-yp)))
            rate=.05; ema=np.zeros(X.shape[1]); jump=[]; emas=[]
            for xx in X:
                jump.append(np.linalg.norm(xx-ema)/math.sqrt(X.shape[1]))
                ema=(1-rate)*ema+rate*xx; emas.append(ema.copy())
            jump=np.asarray(jump); emas=np.asarray(emas); lag=50
            drift=np.full(len(X),np.nan); drift[lag:]=np.linalg.norm(emas[lag:]-emas[:-lag],axis=1)/math.sqrt(X.shape[1])
            jq=np.quantile(jump[:ntr],.95); dq=np.nanquantile(drift[:ntr],.90)
            Xtest=X[off:]
            c=dict(dataset=ds,condition=name,n_total=len(full),y_lag1_ac=ac1(yz),
                   x_lag1_ac=float(np.nanmean([ac1(X[:,j]) for j in range(X.shape[1])])),
                   persistence_rmse=pr,persistence_mae=pm,
                   test_abrupt_fraction=float(np.mean(jump[off:]>jq)),
                   test_high_drift_fraction=float(np.mean(drift[off:]>dq)),
                   standardized_x_test_mean_shift=float(np.linalg.norm(Xtest.mean(0))/math.sqrt(X.shape[1])),
                   standardized_y_test_mean_shift=float(abs(yz[off:].mean())))
            cond.append(c)
        d=pd.DataFrame([x for x in cond if x['dataset']==ds])
        rows.append(dict(dataset=ds,conditions=len(d),n_total=int(d.n_total.sum()),
                         y_lag1_ac=d.y_lag1_ac.mean(),x_lag1_ac=d.x_lag1_ac.mean(),
                         persistence_rmse=d.persistence_rmse.mean(),persistence_mae=d.persistence_mae.mean(),
                         test_abrupt_fraction=d.test_abrupt_fraction.mean(),test_high_drift_fraction=d.test_high_drift_fraction.mean(),
                         x_test_mean_shift=d.standardized_x_test_mean_shift.mean(),y_test_mean_shift=d.standardized_y_test_mean_shift.mean()))
    out=ROOT/'result'; out.mkdir(exist_ok=True)
    pd.DataFrame(cond).to_csv(out/'DATASET_DYNAMICS_BY_CONDITION.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'DATASET_DYNAMICS_SUMMARY.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False,float_format=lambda x:f'{x:.6f}'))
    print('\nWrote result/DATASET_DYNAMICS_SUMMARY.csv and DATASET_DYNAMICS_BY_CONDITION.csv')
if __name__=='__main__': main()
