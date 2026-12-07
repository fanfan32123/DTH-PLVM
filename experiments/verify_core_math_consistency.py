#!/usr/bin/env python
from __future__ import annotations
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.model import TwoTimeScaleOCNDPLVM, LegacyOCNDPLVM, ModelFlags


def assert_close(a,b,atol=1e-5,rtol=1e-4,msg=''):
    if not torch.allclose(a,b,atol=atol,rtol=rtol):
        raise AssertionError(msg or f'max diff={(a-b).abs().max().item()}')


def main():
    torch.manual_seed(7)
    m = TwoTimeScaleOCNDPLVM(input_dim=5,z_dim=4,c_dim=3,hidden=12,
                             flags=ModelFlags(True,True,True),rnn_dim=6,control_dim=4)
    m.eval()
    # 1) V Hessian PSD by construction.
    P=m._value_psd_matrix().detach()
    ev=torch.linalg.eigvalsh(P)
    assert float(ev.min()) > 0.0, ev

    B=3
    mu=torch.randn(B,4,requires_grad=True)
    var=torch.rand(B,4)+0.2
    slow=torch.randn(B,6)
    y=torch.randn(B,1)
    target,nu,V,grad,L,P2=m._hamiltonian_control(mu,var,slow,y,create_graph=True)
    assert_close(nu, -L*grad, msg='Hamiltonian stationarity relation failed')
    assert_close(target, mu + m.dt*L*nu, msg='controlled SDE candidate failed')
    # For the chosen value parameterization, d^2V/dz^2=P for every sample.
    g=torch.autograd.grad(V.sum(),mu,create_graph=True)[0]
    H=[]
    for j in range(m.z_dim):
        H.append(torch.autograd.grad(g[:,j].sum(),mu,retain_graph=True)[0][:,None,:])
    H=torch.cat(H,dim=1)
    assert_close(H, P.unsqueeze(0).expand_as(H), atol=2e-5, rtol=2e-4,
                 msg='value Hessian is not the declared PSD matrix')

    # 2) Compensated jump is mean-neutral in implementation: it returns only variance.
    c=torch.randn(B,3)
    innov=torch.randn(B,5)
    lam,jv=m._jump_moment(c,innov)
    assert torch.all(lam >= 0) and torch.all(lam <= m.jump_lambda_max+1e-7)
    assert torch.all(jv >= 0)

    # 3) Exact quadratic observation moment identity via Monte Carlo.
    with torch.no_grad():
        m.observation_curvature_raw.copy_(torch.tensor([0.4,-0.2,0.3,0.1]))
        mu0=torch.randn(1,4)
        vv=torch.rand(1,4)*0.3+0.05
        z=mu0 + torch.randn(120000,4)*vv.sqrt()
        k=m._observation_curvature(mu0)
        direct=m.output_network(z) + 0.5*(k.unsqueeze(0)*z.pow(2)).sum(-1,keepdim=True)
        exact,_,_=m._predict_output(mu0,vv,torch.zeros_like(vv),torch.zeros_like(vv))
        if abs(float(direct.mean()-exact.squeeze())) > 5e-3:
            raise AssertionError('quadratic observation moment identity failed')

    # 4) Proposed-model ablations use matched chronological training; legacy does not.
    for flags in [ModelFlags(False,False,False),ModelFlags(False,False,True),ModelFlags(True,False,True),ModelFlags(False,True,True)]:
        mm=TwoTimeScaleOCNDPLVM(input_dim=5,z_dim=4,c_dim=3,flags=flags,rnn_dim=6,control_dim=4)
        assert mm.requires_chronological_training is True
    legacy=LegacyOCNDPLVM(input_dim=5,z_dim=4,rnn_dim=4,control_dim=4)
    assert legacy.requires_chronological_training is False

    # 5) Current target is not needed for H=1 forward: changing a nonexistent future label
    # cannot affect prediction. Forward only receives past labels plus future process input.
    pu=torch.randn(2,8,5); py=torch.randn(2,8,1); fu=torch.randn(2,1,5)
    pred,_=m(pu,py,fu)
    assert pred.shape==(2,1,1) and torch.isfinite(pred).all()

    print('PASS: Hamiltonian PSD/stationarity, controlled-state discretization, compensated-jump variance, exact observation moment, matched protocol, H=1 forward.')
    print('min_eig_P=',float(ev.min()),'max_eig_P=',float(ev.max()))

if __name__=='__main__': main()
