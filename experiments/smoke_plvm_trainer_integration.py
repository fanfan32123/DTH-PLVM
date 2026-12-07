#!/usr/bin/env python
from __future__ import annotations
import sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.plvm_baselines import build_plvm_baseline
from src.trainer import ExperimentTrainer

MODELS = ['ndplvm','dplvm','nplvr','pdtm','dbpsfa','dmvaer']

def main():
    torch.manual_seed(2048)
    B,T,H,D = 4,8,1,15
    pu=torch.randn(B,T,D); py=torch.randn(B,T,1)
    fu=torch.randn(B,H,D); fy=torch.randn(B,H,1)
    loader=DataLoader(TensorDataset(pu,py,fu,fy),batch_size=2,shuffle=False)
    for mname in MODELS:
        model=build_plvm_baseline(mname,D,8,32)
        trainer=ExperimentTrainer(model,'cpu',seed=2048)
        tr=trainer.train_epoch(loader)
        va=trainer.eval_loader(loader)
        if not torch.isfinite(torch.tensor([tr['loss'],tr['pred'],va])).all():
            raise SystemExit(f'non-finite trainer smoke: {mname}')
        print(f'[ok] {mname:8s} trainer dispatch train={tr["loss"]:.6f} val={va:.6f}')
    print('[ok] all PLVM trainer-dispatch checks passed')

if __name__=='__main__':
    main()
