#!/usr/bin/env python
from __future__ import annotations
import csv, sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.model import TwoTimeScaleOCNDPLVM, ModelFlags

# Active data must be exactly the four new datasets; old raw teacher package removed.
active=['REFORMER','HLT4','CO2ABS','CO2COMP']
for ds in active:
    assert (ROOT/'data'/ds).is_dir(), ds
assert not (ROOT/'data_raw').exists(), 'old data_raw should not be shipped in v6'

manifest=ROOT/'data'/'REGIME_BALANCED_SPLIT_MANIFEST.csv'
assert manifest.exists()
with manifest.open(encoding='utf-8-sig',newline='') as f:
    rows=list(csv.DictReader(f))
assert len(rows)==30, len(rows)  # 10 conditions x train/val/test
for r in rows:
    assert int(float(r['jump_episodes_q95'])) >= 1, r

# Hamiltonian architecture must be identical with/without Slow.
torch.manual_seed(13)
kw=dict(input_dim=5,z_dim=4,c_dim=3,hidden=12,rnn_dim=6,control_dim=4)
h=TwoTimeScaleOCNDPLVM(flags=ModelFlags(False,False,True),**kw)
sh=TwoTimeScaleOCNDPLVM(flags=ModelFlags(True,False,True),**kw)
full=TwoTimeScaleOCNDPLVM(flags=ModelFlags(True,True,True),**kw)
assert h.value_context_network[0].in_features == sh.value_context_network[0].in_features == 5

# PSD Hamiltonian.
P=full._value_psd_matrix().detach()
eig=torch.linalg.eigvalsh(P)
assert float(eig.min()) > 0

# Exact zero-effect Slow initialization.
base=torch.randn(7,4)
c=torch.randn(7,3)
uema=torch.randn(7,5)
mu,corr,gamma,beta,gate,drift=sh._slow_modulate(base,c,uema)
assert torch.allclose(corr,torch.zeros_like(corr),atol=1e-8)
assert torch.allclose(mu,base,atol=1e-8)

# Long random drive cannot explode the Slow state.
state=full.init_slow_state(3,torch.device('cpu'),torch.float32)
state=(state[0],state[1],state[2],torch.randn(3,5))
for _ in range(2000):
    u=torch.randn(3,5)*5
    state,lam,jv=full.slow_step(state,u)
assert torch.isfinite(state[0]).all()
assert float(state[0].detach().abs().max()) <= full.slow_state_bound + 1e-5
assert torch.isfinite(state[1]).all() and torch.isfinite(state[2]).all()

# Even after projection weights move, per-coordinate Slow mean correction remains bounded.
with torch.no_grad():
    sh.slow_feature_projection.weight.fill_(2.0)
    sh.slow_feature_projection.bias.fill_(1.0)
mu,corr,*_=sh._slow_modulate(base,c,uema)
assert float(corr.detach().abs().max()) <= sh.slow_correction_bound + 1e-6

# H=1 smoke.
pu=torch.randn(2,8,5); py=torch.randn(2,8,1); fu=torch.randn(2,1,5)
pred,diag=full(pu,py,fu)
assert pred.shape==(2,1,1) and torch.isfinite(pred).all()
print('PASS v6: new four-dataset split, >=1 jump episode in every split,')
print('         Hamiltonian-Slow decoupling, exact-zero Slow init, bounded state/correction, PSD Hamiltonian, H=1 forward.')
print('slow_state_bound=',full.slow_state_bound)
print('slow_forcing_max=',full.slow_forcing_max)
print('slow_correction_bound=',full.slow_correction_bound)
print('slow_variance_scale=',full.slow_variance_scale)
print('min_eig_P=',float(eig.min()))
