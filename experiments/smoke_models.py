#!/usr/bin/env python
from __future__ import annotations
import sys
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.model import TwoTimeScaleOCNDPLVM, LegacyOCNDPLVM
from src.plvm_baselines import build_plvm_baseline


def main():
    torch.manual_seed(2048)
    B,T,D=3,8,15
    pu=torch.randn(B,T,D); py=torch.randn(B,T,1); fu=torch.randn(B,1,D); fy=torch.randn(B,1,1)
    models={
        'tts_oc_ndplvm':TwoTimeScaleOCNDPLVM(D,8,4,32),
        'legacy_oc_ndplvm':LegacyOCNDPLVM(D,8,32),
    }
    for n in ['ndplvm','dplvm','nplvr','pdtm','dbpsfa','dmvaer']:
        models[n]=build_plvm_baseline(n,D,8,32)
    for name,m in models.items():
        m.train(); pred,diag=m(pu,py,fu)
        assert pred.shape==(B,1,1), (name,pred.shape)
        loss=(pred-fy).pow(2).mean()
        if hasattr(m,'auxiliary_loss'):
            aux=m.auxiliary_loss(pu,py,fu,fy,pred,diag)
            loss=loss+sum(aux.values())
        loss.backward()
        assert all(torch.isfinite(p).all() for p in m.parameters()), name
        print(f'[ok] {name:18s} output={tuple(pred.shape)} loss={float(loss.detach()):.6f}')
    print('[ok] all proposed/PLVM forward-backward checks passed')

if __name__=='__main__': main()
