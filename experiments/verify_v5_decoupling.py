#!/usr/bin/env python
from __future__ import annotations
import sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.model import TwoTimeScaleOCNDPLVM, ModelFlags

torch.manual_seed(11)
kwargs=dict(input_dim=5,z_dim=4,c_dim=3,hidden=12,rnn_dim=6,control_dim=4)
h=TwoTimeScaleOCNDPLVM(flags=ModelFlags(False,False,True),**kwargs)
sh=TwoTimeScaleOCNDPLVM(flags=ModelFlags(True,False,True),**kwargs)
full=TwoTimeScaleOCNDPLVM(flags=ModelFlags(True,True,True),**kwargs)
assert h.value_context_network[0].in_features == sh.value_context_network[0].in_features == 1+4
# PSD Hamiltonian
P=full._value_psd_matrix().detach(); eig=torch.linalg.eigvalsh(P)
assert float(eig.min())>0
# Slow numerical state must remain bounded under a long random drive.
state=full.init_slow_state(2,torch.device('cpu'),torch.float32)
state=(state[0],state[1],state[2],torch.randn(2,5))
for _ in range(500):
    u=torch.randn(2,5)*3
    state,lam,jv=full.slow_step(state,u)
assert torch.isfinite(state[0]).all()
assert float(state[0].abs().max()) <= full.slow_state_bound + 1e-5
# H=1 forward smoke
pu=torch.randn(2,8,5); py=torch.randn(2,8,1); fu=torch.randn(2,1,5)
pred,diag=full(pu,py,fu)
assert pred.shape==(2,1,1) and torch.isfinite(pred).all()
print('PASS v5: Hamiltonian/Slow decoupled, PSD control, bounded Slow state, H=1 forward.')
print('value_context_in=',h.value_context_network[0].in_features)
print('slow_state_bound=',full.slow_state_bound)
print('min_eig_P=',float(eig.min()))
