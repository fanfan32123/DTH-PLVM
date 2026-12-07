#!/usr/bin/env python
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.data import load_dataset, ScalerPack, make_window_datasets

DATASETS=['REFORMER','HLT4','CO2ABS','CO2COMP']

def main():
    for ds in DATASETS:
        b=load_dataset(ROOT/'data',ds)
        sc=ScalerPack().fit_conditions(b.train)
        tr=sc.transform_conditions(b.train)
        va=sc.transform_conditions(b.val)
        te=sc.transform_conditions(b.test)
        for split,conds in [('train',tr),('val',va),('test',te)]:
            for name,s in conds.items():
                assert s.u.ndim==2 and s.u.shape[1]==b.input_dim
                assert s.y.ndim==2 and s.y.shape[1]==1
                assert np.isfinite(s.u).all() and np.isfinite(s.y).all()
                assert len(make_window_datasets({name:s},history=8,horizon=1)[name])>0
        info=json.loads((ROOT/'data'/ds/'dataset_info.json').read_text(encoding='utf-8'))
        print(f'[ok] {ds}: input_dim={b.input_dim}, target={b.target_name}, conditions={len(b.train)}, rows=' +
              ','.join(f'{k}:{len(b.train[k].u)+len(b.val[k].u)+len(b.test[k].u)}' for k in sorted(b.train)))
        print(f'     {info.get("display_name",ds)}')
    print('[ok] all teacher datasets pass loader/scaler/window validation')

if __name__=='__main__': main()
