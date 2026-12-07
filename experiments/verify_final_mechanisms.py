#!/usr/bin/env python
from __future__ import annotations
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch

from src.model import TwoTimeScaleOCNDPLVM, LegacyOCNDPLVM, ModelFlags
from src.trainer import ExperimentTrainer
from src.data import ConditionSeries


def assert_close(a,b,tol=1e-10,msg=''):
    if not torch.allclose(a,b,atol=tol,rtol=0):
        raise AssertionError(msg or f'max diff={(a-b).abs().max().item()}')


def main():
    torch.manual_seed(2048)
    B,T,D=3,8,5
    pu=torch.randn(B,T,D); py=torch.randn(B,T,1); fu=torch.randn(B,1,D); fy=torch.randn(B,1,1)

    # 1) Base reproduction remains exact.
    torch.manual_seed(2048)
    a=LegacyOCNDPLVM(D,z_dim=8,control_dim=8,rnn_dim=32,rnn_layers=2,hidden=32)
    torch.manual_seed(2048)
    b=TwoTimeScaleOCNDPLVM(D,z_dim=8,c_dim=4,hidden=32,flags=ModelFlags(False,False,False),control_dim=8,rnn_dim=32,rnn_layers=2)
    for k,v in a.state_dict().items(): assert_close(v,b.state_dict()[k],msg=f'base param mismatch {k}')
    pa,_=a(pu,py,fu); pb,_=b(pu,py,fu)
    assert_close(pa,pb,msg='base forward mismatch')
    print('[ok] base_reproduction == legacy at initialization and forward')

    # 2) Hamiltonian identity remains exact and backbone is jointly trainable.
    torch.manual_seed(2048)
    h=TwoTimeScaleOCNDPLVM(D,z_dim=8,c_dim=4,hidden=32,flags=ModelFlags(False,False,True),control_dim=8,rnn_dim=32,rnn_layers=2)
    mu=torch.randn(4,8,requires_grad=True); var=torch.rand(4,8)+0.5; y=torch.randn(4,1); empty=torch.zeros(4,0)
    _,nu,_,gv,L=h._hamiltonian_control(mu,var,empty,y,create_graph=True)
    assert_close(nu + L*gv, torch.zeros_like(nu), tol=1e-8, msg='Hamiltonian identity failed')
    tr=ExperimentTrainer(h,'cpu',lr_fast=1e-3,lr_value=1e-3)
    before=h.rnn_network.weight_ih_l0.detach().clone()
    loss,_,_=tr._loss_from_tensors(pu,py,fu,fy); tr.opt.zero_grad(); loss.backward(); tr.opt.step()
    if torch.equal(before,h.rnn_network.weight_ih_l0.detach()):
        raise AssertionError('Hamiltonian joint training did not update original backbone')
    print('[ok] Hamiltonian nu=-L^T gradV and joint backbone training preserved')

    # 3) V2 Full routes gradients through Slow, gate, Jump and constrained moment curvature.
    torch.manual_seed(2048)
    m=TwoTimeScaleOCNDPLVM(D,z_dim=8,c_dim=4,hidden=32,flags=ModelFlags(True,True,True),control_dim=8,rnn_dim=32,rnn_layers=2)
    with torch.no_grad():
        m.jump_intensity.weight[:, m.c_dim:].fill_(0.05)
    tr=ExperimentTrainer(m,'cpu',lr_fast=1e-3,lr_slow=5e-4,lr_value=1e-3)
    loss,_,diag=tr._loss_from_tensors(pu,py,fu,fy); tr.opt.zero_grad(); loss.backward()
    names=['slow_u.weight','slow_diff.2.weight','moment_loading','jump_intensity.weight','jump_log_scale',
           'slow_feature_projection.weight','slow_gate_network.weight','moment_curvature_network.0.weight',
           'moment_curvature_network.2.weight']
    pdict=dict(m.named_parameters())
    for n in names:
        g=pdict[n].grad
        if g is None or not torch.isfinite(g).all() or float(g.abs().sum()) <= 0:
            raise AssertionError(f'missing/zero gradient for {n}')
    print('[ok] Slow/gate/Jump/constrained-moment parameters receive finite nonzero gradients')

    # 4) Taylor correction is variance-proportional, exactly zero at DeltaVar=0, and bounded.
    test_mu=torch.randn(6,8)
    z=torch.zeros(6,8)
    y0,c0,k0=m._predict_output(test_mu,z,z)
    if float(c0.detach().abs().max()) != 0.0:
        raise AssertionError('moment correction is not exactly zero for zero added variance')
    big=torch.full((6,8),100.0)
    _,cbig,_=m._predict_output(test_mu,big,big)
    if float(cbig.detach().abs().max()) > m.moment_correction_max + 1e-6:
        raise AssertionError('bounded moment correction exceeded cap')
    if float(k0.detach().abs().max()) > m.moment_curvature_max + 1e-6:
        raise AssertionError('curvature exceeded bound')
    print('[ok] constrained Taylor moment correction is zero-at-zero and bounded')

    # 5) Slow gate is selective; mechanism ablation makes it identically one.
    c=torch.randn(4,m.c_dim); ema=torch.randn(4,D); base=torch.randn(4,m.z_dim)
    _,_,_,_,gate,_=m._slow_modulate(base,c,ema)
    if not ((gate>0).all() and (gate<1).all()): raise AssertionError('slow gate outside (0,1)')
    ng=TwoTimeScaleOCNDPLVM(D,z_dim=8,c_dim=4,hidden=32,flags=ModelFlags(True,True,True),use_slow_gate=False)
    _,_,_,_,gate_ng,_=ng._slow_modulate(base,c,ema)
    assert_close(gate_ng,torch.ones_like(gate_ng),msg='no-slow-gate ablation failed')
    print('[ok] gated Slow and full_no_slow_gate ablation behave as intended')

    # 6) Jump remains zero-mean in fast state, uses innovation when enabled, and has weak sparsity loss.
    j=TwoTimeScaleOCNDPLVM(D,z_dim=8,c_dim=4,hidden=32,flags=ModelFlags(False,True,False))
    with torch.no_grad(): j.jump_intensity.weight[:,j.c_dim:].fill_(0.1)
    _,dj=j(pu,py,fu)
    if float(dj['slow_correction_norm_seq'].abs().max()) != 0.0:
        raise AssertionError('Jump-only changed fast prior mean directly')
    if float(dj['jump_var_correction_norm_seq'].detach().mean()) <= 0:
        raise AssertionError('Jump covariance does not reach fast variance')
    aux=j.auxiliary_loss(pu,py,fu,fy,*j(pu,py,fu)) if False else j.auxiliary_loss(pu,py,fu,fy,torch.zeros(B,1,1),dj)
    if 'jump_sparsity' not in aux or float(aux['jump_sparsity'].detach()) <= 0:
        raise AssertionError('jump sparsity auxiliary term inactive')
    jni=TwoTimeScaleOCNDPLVM(D,z_dim=8,c_dim=4,hidden=32,flags=ModelFlags(False,True,False),use_jump_innovation=False)
    with torch.no_grad():
        jni.jump_intensity.load_state_dict(j.jump_intensity.state_dict())
    c0=torch.zeros(2,4); i0=torch.zeros(2,D); i1=torch.ones(2,D)
    l0,_=jni._jump_moment(c0,i0); l1,_=jni._jump_moment(c0,i1)
    assert_close(l0,l1,msg='no-jump-innovation ablation still responds to innovation')
    print('[ok] Jump is covariance-only; innovation and sparsity ablations are functional')

    # 7) Persistent state remains continuous numerically.
    state=m.init_slow_state(1,torch.device('cpu'),torch.float32)
    u=torch.randn(2,D)
    s1,_,_=m.slow_step(state,u[0:1]); s2,_,_=m.slow_step(s1,u[1:2])
    fresh,_,_=m.slow_step(m.init_slow_state(1,torch.device('cpu'),torch.float32),u[1:2])
    if torch.allclose(s2[0],fresh[0]): raise AssertionError('persistent Slow appears reset')
    print('[ok] Slow state is persistent within a condition')

    # 8) Condition-balanced TBPTT still gives equal optimizer chunks per condition.
    rng=np.random.RandomState(0)
    conds={
        'long':ConditionSeries('long',rng.randn(28,D).astype('float32'),rng.randn(28,1).astype('float32')),
        'short':ConditionSeries('short',rng.randn(16,D).astype('float32'),rng.randn(16,1).astype('float32')),
    }
    torch.manual_seed(7)
    s=TwoTimeScaleOCNDPLVM(D,z_dim=4,c_dim=2,hidden=8,flags=ModelFlags(True,False,False),control_dim=4,rnn_dim=8,rnn_layers=1)
    st=ExperimentTrainer(s,'cpu',lr_fast=1e-4,lr_slow=1e-4)
    log=st.train_epoch_persistent_slow(conds,history=4,slow_tbptt=4,epoch=1)
    if log['updates_per_condition'] != 6.0:
        raise AssertionError(f'unexpected balanced updates: {log}')
    print('[ok] persistent Slow training remains condition-balanced')

    print('[verify] V2 mechanisms passed')

if __name__=='__main__': main()
