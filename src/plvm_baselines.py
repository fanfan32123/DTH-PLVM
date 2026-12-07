from __future__ import annotations
"""Probabilistic latent-variable baselines for industrial soft sensing.

These are independent PyTorch reimplementations designed for the same H=1,
prequential (test-then-train) protocol used by this package.  They are not
claimed to be the authors' official source code.  The architectural choices
follow the defining ideas of the cited methods and are documented in
``docs/BASELINE_IMPLEMENTATION_NOTES.md``.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import mlp


def _sample(mu: torch.Tensor, logvar: torch.Tensor, training: bool) -> torch.Tensor:
    if not training:
        return mu
    std = torch.exp(0.5 * logvar)
    return mu + std * torch.randn_like(std)


def _kl_standard(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    # KL(q=N(mu,var) || N(0,I)), mean over batch/time, sum over latent dims.
    return 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar).sum(-1).mean()


def _kl_diag(mu_q: torch.Tensor, logvar_q: torch.Tensor,
             mu_p: torch.Tensor, logvar_p: torch.Tensor) -> torch.Tensor:
    var_q, var_p = logvar_q.exp(), logvar_p.exp()
    kl = 0.5 * (logvar_p - logvar_q + (var_q + (mu_q - mu_p).pow(2)) / var_p - 1.0)
    return kl.sum(-1).mean()


def _zero_diag(past_u: torch.Tensor, history_pred: torch.Tensor | None = None):
    d = {
        'controls': torch.zeros(past_u.shape[0], past_u.shape[1], 1,
                                device=past_u.device, dtype=past_u.dtype)
    }
    if history_pred is not None:
        d['history_pred'] = history_pred
    return d


class PLVMBaseline(nn.Module):
    """Shared interface expected by ExperimentTrainer."""
    baseline_family: str = 'PLVM'
    fidelity_note: str = 'independent reimplementation'

    def parameter_groups(self):
        return list(self.parameters()), [], []


class NPLVRBaseline(PLVMBaseline):
    """VAE-based nonlinear probabilistic latent-variable regression.

    Defining idea: nonlinear latent features of process variables are learned
    by a VAE and a regression head maps latent variables to the quality target.
    This model is intentionally *not* given an artificial recurrent state.
    """
    baseline_family = 'nonlinear PLVM / VAE regression'

    def __init__(self, input_dim: int, z_dim: int = 8, hidden: int = 32,
                 kl_weight: float = 1e-3, recon_weight: float = 0.10):
        super().__init__()
        self.input_dim = input_dim
        self.encoder = mlp(input_dim, hidden, 2 * z_dim, 2)
        self.decoder = mlp(z_dim, hidden, input_dim, 2)
        self.regressor = mlp(z_dim, hidden, 1, 2)
        self.kl_weight = kl_weight
        self.recon_weight = recon_weight

    def _encode(self, x):
        mu, logvar = self.encoder(x).chunk(2, -1)
        return mu, torch.clamp(logvar, -8.0, 6.0)

    def forward(self, past_u, past_y, future_u):
        all_u = torch.cat([past_u, future_u], 1)
        mu, logvar = self._encode(all_u)
        z = _sample(mu, logvar, self.training)
        recon = self.decoder(z)
        y_all = self.regressor(z)
        T = past_u.shape[1]
        diag = _zero_diag(past_u, y_all[:, :T])
        diag.update({'q_mu': mu, 'q_logvar': logvar, 'x_recon': recon, 'x_all': all_u})
        return y_all[:, T:], diag

    def auxiliary_loss(self, past_u, past_y, future_u, future_y, pred, diag):
        kl = _kl_standard(diag['q_mu'], diag['q_logvar'])
        recon = F.mse_loss(diag['x_recon'], diag['x_all'])
        return {'plvm_kl': self.kl_weight * kl, 'x_recon': self.recon_weight * recon}


class DPLVMBaseline(PLVMBaseline):
    """Linear dynamic probabilistic latent-variable model surrogate.

    Uses a linear Gaussian recognition map, a linear latent transition, a
    linear process decoder and a linear quality regressor.  The dynamic KL
    term is the differentiable analogue of enforcing a linear state-space
    latent model while keeping the unified PyTorch training protocol.
    """
    baseline_family = 'linear dynamic PLVM'

    def __init__(self, input_dim: int, z_dim: int = 8,
                 kl_weight: float = 1e-3, recon_weight: float = 0.10):
        super().__init__()
        self.z_dim = z_dim
        self.enc_mu = nn.Linear(input_dim, z_dim)
        self.enc_logvar = nn.Linear(input_dim, z_dim)
        self.A = nn.Linear(z_dim, z_dim, bias=True)
        self.prior_logvar = nn.Parameter(torch.full((z_dim,), -1.0))
        self.x_decoder = nn.Linear(z_dim, input_dim)
        self.y_decoder = nn.Linear(z_dim, 1)
        self.kl_weight = kl_weight
        self.recon_weight = recon_weight
        with torch.no_grad():
            self.A.weight.copy_(torch.eye(z_dim) * 0.90)
            self.A.bias.zero_()

    def forward(self, past_u, past_y, future_u):
        x = torch.cat([past_u, future_u], 1)
        mu = self.enc_mu(x)
        logvar = torch.clamp(self.enc_logvar(x), -8.0, 6.0)
        z = _sample(mu, logvar, self.training)
        B, S, _ = z.shape
        prior_mu = torch.zeros_like(mu)
        prior_mu[:, 1:] = self.A(z[:, :-1])
        prior_logvar = self.prior_logvar.view(1, 1, -1).expand(B, S, -1)
        recon = self.x_decoder(z)
        y_all = self.y_decoder(z)
        T = past_u.shape[1]
        diag = _zero_diag(past_u, y_all[:, :T])
        diag.update({'q_mu': mu, 'q_logvar': logvar, 'prior_mu': prior_mu,
                     'prior_logvar': prior_logvar, 'x_recon': recon, 'x_all': x})
        return y_all[:, T:], diag

    def auxiliary_loss(self, past_u, past_y, future_u, future_y, pred, diag):
        kl = _kl_diag(diag['q_mu'], diag['q_logvar'], diag['prior_mu'], diag['prior_logvar'])
        recon = F.mse_loss(diag['x_recon'], diag['x_all'])
        return {'dynamic_kl': self.kl_weight * kl, 'x_recon': self.recon_weight * recon}


class NDPLVMBaseline(PLVMBaseline):
    """Nonlinear dynamic PLVM without OC/control correction.

    This directly tests the gain from the OC/control mechanism: process
    covariates drive a recurrent nonlinear latent transition, labels are only
    targets, and no label-conditioned posterior control is applied.
    """
    baseline_family = 'nonlinear dynamic PLVM'

    def __init__(self, input_dim: int, z_dim: int = 8, hidden: int = 32,
                 kl_weight: float = 1e-3):
        super().__init__()
        self.z_dim = z_dim
        self.feature = nn.GRU(input_dim, hidden, batch_first=True)
        self.posterior = mlp(hidden + z_dim, hidden, 2 * z_dim, 2)
        self.prior = mlp(hidden + z_dim, hidden, 2 * z_dim, 2)
        self.out = mlp(z_dim, hidden, 1, 1)
        self.kl_weight = kl_weight

    def forward(self, past_u, past_y, future_u):
        x = torch.cat([past_u, future_u], 1)
        feat, _ = self.feature(x)
        B, S, _ = feat.shape
        z_prev = torch.zeros(B, self.z_dim, device=x.device, dtype=x.dtype)
        mus=[]; logvars=[]; pmus=[]; plogvars=[]; zs=[]; ys=[]
        for t in range(S):
            pmu, plv = self.prior(torch.cat([z_prev, feat[:, t]], -1)).chunk(2, -1)
            plv = torch.clamp(plv, -8.0, 6.0)
            qmu, qlv = self.posterior(torch.cat([z_prev, feat[:, t]], -1)).chunk(2, -1)
            qlv = torch.clamp(qlv, -8.0, 6.0)
            # Recognition network intentionally excludes y: conventional NDPLVM inference.
            z = _sample(qmu, qlv, self.training)
            ys.append(self.out(z)); zs.append(z)
            mus.append(qmu); logvars.append(qlv); pmus.append(pmu); plogvars.append(plv)
            z_prev = z
        y_all=torch.stack(ys,1)
        T=past_u.shape[1]
        diag=_zero_diag(past_u,y_all[:,:T])
        diag.update({'q_mu':torch.stack(mus,1),'q_logvar':torch.stack(logvars,1),
                     'prior_mu':torch.stack(pmus,1),'prior_logvar':torch.stack(plogvars,1)})
        return y_all[:,T:],diag

    def auxiliary_loss(self, past_u, past_y, future_u, future_y, pred, diag):
        kl=_kl_diag(diag['q_mu'],diag['q_logvar'],diag['prior_mu'],diag['prior_logvar'])
        return {'dynamic_kl':self.kl_weight*kl}


class PDTMBaseline(PLVMBaseline):
    """Probabilistic discriminative time-series latent-variable baseline.

    Unlike generative PLVM baselines, this model does not reconstruct process
    variables.  A recurrent variational latent state is optimized primarily
    for p(y|z), with a nonlinear dynamic prior and a Gaussian predictive head.
    """
    baseline_family = 'probabilistic discriminative time-series latent model'

    def __init__(self, input_dim: int, z_dim: int = 8, hidden: int = 32,
                 kl_weight: float = 1e-3, nll_weight: float = 0.05):
        super().__init__()
        self.z_dim=z_dim
        self.encoder=nn.GRU(input_dim,hidden,batch_first=True)
        self.q=nn.Linear(hidden,2*z_dim)
        self.trans=mlp(z_dim,hidden,2*z_dim,2)
        self.y_head=mlp(z_dim,hidden,2,2)  # predictive mean and log variance
        self.kl_weight=kl_weight; self.nll_weight=nll_weight

    def forward(self,past_u,past_y,future_u):
        x=torch.cat([past_u,future_u],1); feat,_=self.encoder(x)
        qmu,qlv=self.q(feat).chunk(2,-1); qlv=torch.clamp(qlv,-8.,6.)
        z=_sample(qmu,qlv,self.training)
        B,S,_=z.shape
        pmu=torch.zeros_like(qmu); plv=torch.zeros_like(qlv)
        if S>1:
            a,b=self.trans(z[:,:-1]).chunk(2,-1); pmu[:,1:]=a; plv[:,1:]=torch.clamp(b,-8.,6.)
        ypar=self.y_head(z); ymu=ypar[...,:1]; ylv=torch.clamp(ypar[...,1:],-8.,6.)
        T=past_u.shape[1]
        diag=_zero_diag(past_u,ymu[:,:T])
        diag.update({'q_mu':qmu,'q_logvar':qlv,'prior_mu':pmu,'prior_logvar':plv,
                     'y_logvar_all':ylv,'y_mu_all':ymu})
        return ymu[:,T:],diag

    def auxiliary_loss(self,past_u,past_y,future_u,future_y,pred,diag):
        kl=_kl_diag(diag['q_mu'],diag['q_logvar'],diag['prior_mu'],diag['prior_logvar'])
        T=past_u.shape[1]
        y_true=torch.cat([past_y,future_y],1)
        mu=diag['y_mu_all']; lv=diag['y_logvar_all']
        nll=0.5*(lv+(y_true-mu).pow(2)*torch.exp(-lv)).mean()
        return {'dynamic_kl':self.kl_weight*kl,'disc_nll':self.nll_weight*nll}


class DBPSFABaseline(PLVMBaseline):
    """Deep Bayesian slow-feature extraction style baseline.

    Deep variational nonlinear features + explicit slowness prior.  A learned
    relevance gate weights input variables before encoding, reflecting the
    quality-relevance emphasis of deep Bayesian SFA inferential modeling.
    """
    baseline_family = 'deep Bayesian slow-feature PLVM'

    def __init__(self,input_dim:int,z_dim:int=8,hidden:int=32,
                 kl_weight:float=1e-3,recon_weight:float=0.10,slow_weight:float=0.05):
        super().__init__(); self.input_dim=input_dim
        self.feature_logits=nn.Parameter(torch.zeros(input_dim))
        self.encoder=mlp(input_dim,hidden,2*z_dim,3)
        self.decoder=mlp(z_dim,hidden,input_dim,2)
        self.regressor=mlp(z_dim,hidden,1,2)
        self.kl_weight=kl_weight; self.recon_weight=recon_weight; self.slow_weight=slow_weight

    def forward(self,past_u,past_y,future_u):
        x=torch.cat([past_u,future_u],1)
        # Mean-one positive relevance weights keep the scale comparable.
        w=torch.softmax(self.feature_logits,0)*self.input_dim
        xw=x*w.view(1,1,-1)
        mu,lv=self.encoder(xw).chunk(2,-1); lv=torch.clamp(lv,-8.,6.)
        z=_sample(mu,lv,self.training)
        recon=self.decoder(z); y_all=self.regressor(z)
        T=past_u.shape[1]
        diag=_zero_diag(past_u,y_all[:,:T])
        diag.update({'q_mu':mu,'q_logvar':lv,'x_recon':recon,'x_all':x,'feature_weight':w})
        return y_all[:,T:],diag

    def auxiliary_loss(self,past_u,past_y,future_u,future_y,pred,diag):
        kl=_kl_standard(diag['q_mu'],diag['q_logvar'])
        recon=F.mse_loss(diag['x_recon'],diag['x_all'])
        mu=diag['q_mu']
        slow=(mu[:,1:]-mu[:,:-1]).pow(2).mean() if mu.shape[1]>1 else mu.new_tensor(0.)
        return {'plvm_kl':self.kl_weight*kl,'x_recon':self.recon_weight*recon,'slow_prior':self.slow_weight*slow}


class DMVAERBaseline(PLVMBaseline):
    """Dynamic mixture VAE regression baseline.

    Architecture follows the published DMVAER idea: a global mode-related
    latent variable and a local dynamic latent variable.  A categorical mode
    posterior mixes component-specific global Gaussian latents; a recurrent
    local posterior captures within-window dynamics; reconstruction and
    regression heads decode the local latent sequence.
    """
    baseline_family = 'dynamic mixture VAE regression'

    def __init__(self,input_dim:int,z_dim:int=8,hidden:int=32,n_components:int=3,
                 global_dim:int|None=None,kl_weight:float=1e-3,
                 recon_weight:float=0.10,mix_weight:float=1e-3):
        super().__init__()
        self.input_dim=input_dim; self.local_dim=z_dim; self.global_dim=global_dim or max(2,z_dim//2)
        self.K=n_components; self.hidden=hidden
        self.gru_c=nn.GRU(input_dim,hidden,batch_first=True)
        self.q_c=nn.Linear(hidden,n_components)
        self.q_zs=nn.ModuleList([nn.Linear(hidden,2*self.global_dim) for _ in range(n_components)])
        self.q_local=nn.GRU(input_dim+self.global_dim+self.local_dim,hidden,batch_first=True)
        self.q_local_mu=nn.Linear(hidden,self.local_dim); self.q_local_lv=nn.Linear(hidden,self.local_dim)
        self.p_local=nn.GRU(self.global_dim+self.local_dim,hidden,batch_first=True)
        self.p_local_mu=nn.Linear(hidden,self.local_dim); self.p_local_lv=nn.Linear(hidden,self.local_dim)
        self.dec_x=nn.GRU(self.local_dim,hidden,batch_first=True); self.dec_x_out=nn.Linear(hidden,input_dim)
        self.dec_y=nn.GRU(self.local_dim,hidden,batch_first=True); self.dec_y_out=nn.Linear(hidden,1)
        self.kl_weight=kl_weight; self.recon_weight=recon_weight; self.mix_weight=mix_weight

    def forward(self,past_u,past_y,future_u):
        x=torch.cat([past_u,future_u],1); B,S,_=x.shape
        hc,_=self.gru_c(x); logits=self.q_c(hc[:,-1]); qc=torch.softmax(logits,-1)
        globals_mu=[]; globals_lv=[]; globals_z=[]
        for head in self.q_zs:
            mu,lv=head(hc[:,-1]).chunk(2,-1); lv=torch.clamp(lv,-8.,6.)
            globals_mu.append(mu); globals_lv.append(lv); globals_z.append(_sample(mu,lv,self.training))
        gmu=torch.stack(globals_mu,1); glv=torch.stack(globals_lv,1); gz=torch.stack(globals_z,1)
        g=(qc.unsqueeze(-1)*gz).sum(1)

        zprev=torch.zeros(B,self.local_dim,device=x.device,dtype=x.dtype)
        hq=None; hp=None; zs=[]; qmus=[]; qlvs=[]; pmus=[]; plvs=[]
        for t in range(S):
            pin=torch.cat([g,zprev],-1).unsqueeze(1)
            po,hp=self.p_local(pin,hp); pmu=self.p_local_mu(po[:,0]); plv=torch.clamp(self.p_local_lv(po[:,0]),-8.,6.)
            qin=torch.cat([x[:,t],g,zprev],-1).unsqueeze(1)
            qo,hq=self.q_local(qin,hq); qmu=self.q_local_mu(qo[:,0]); qlv=torch.clamp(self.q_local_lv(qo[:,0]),-8.,6.)
            z=_sample(qmu,qlv,self.training)
            zs.append(z); qmus.append(qmu); qlvs.append(qlv); pmus.append(pmu); plvs.append(plv); zprev=z
        zseq=torch.stack(zs,1)
        hx,_=self.dec_x(zseq); recon=self.dec_x_out(hx)
        hy,_=self.dec_y(zseq); y_all=self.dec_y_out(hy)
        T=past_u.shape[1]
        diag=_zero_diag(past_u,y_all[:,:T])
        diag.update({'q_c':qc,'global_mu':gmu,'global_logvar':glv,
                     'q_mu':torch.stack(qmus,1),'q_logvar':torch.stack(qlvs,1),
                     'prior_mu':torch.stack(pmus,1),'prior_logvar':torch.stack(plvs,1),
                     'x_recon':recon,'x_all':x})
        return y_all[:,T:],diag

    def auxiliary_loss(self,past_u,past_y,future_u,future_y,pred,diag):
        local_kl=_kl_diag(diag['q_mu'],diag['q_logvar'],diag['prior_mu'],diag['prior_logvar'])
        # Component-weighted global KL to N(0,I).
        gmu,glv,qc=diag['global_mu'],diag['global_logvar'],diag['q_c']
        gkl_each=0.5*(gmu.pow(2)+glv.exp()-1.-glv).sum(-1)
        global_kl=(qc*gkl_each).sum(-1).mean()
        # KL(q(c|x)||Uniform), preventing degenerate unregularized mode assignment.
        mix_kl=(qc*(torch.log(qc+1e-8)+math.log(self.K))).sum(-1).mean()
        recon=F.mse_loss(diag['x_recon'],diag['x_all'])
        return {'dynamic_kl':self.kl_weight*(local_kl+global_kl),
                'mixture_kl':self.mix_weight*mix_kl,
                'x_recon':self.recon_weight*recon}


def build_plvm_baseline(name:str,input_dim:int,z_dim:int=8,hidden:int=32,
                        kl_weight:float=1e-3,recon_weight:float=0.10,
                        slow_weight:float=0.05,mix_weight:float=1e-3,
                        mixture_components:int=3):
    name=name.lower()
    if name=='nplvr':
        return NPLVRBaseline(input_dim,z_dim,hidden,kl_weight,recon_weight)
    if name=='dplvm':
        return DPLVMBaseline(input_dim,z_dim,kl_weight,recon_weight)
    if name=='ndplvm':
        return NDPLVMBaseline(input_dim,z_dim,hidden,kl_weight)
    if name=='pdtm':
        return PDTMBaseline(input_dim,z_dim,hidden,kl_weight)
    if name=='dbpsfa':
        return DBPSFABaseline(input_dim,z_dim,hidden,kl_weight,recon_weight,slow_weight)
    if name=='dmvaer':
        return DMVAERBaseline(input_dim,z_dim,hidden,mixture_components,None,kl_weight,recon_weight,mix_weight)
    raise ValueError(f'Unknown PLVM baseline: {name}')
