#!/usr/bin/env python
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils import set_seed, ensure_dir, save_json, count_parameters
from src.data import load_dataset, ScalerPack, make_window_datasets, make_balanced_concat_sampler, ConditionSeries
from src.model import TwoTimeScaleOCNDPLVM, LegacyOCNDPLVM, ModelFlags
from src.baselines import build_baseline
from src.plvm_baselines import build_plvm_baseline
from src.trainer import ExperimentTrainer, prequential_evaluate_conditions

STRICT_VARIANTS = {
    'full','no_slow','no_jump','no_hamiltonian','base_reproduction',
    'slow_only','jump_only','slow_jump','hamiltonian_only',
    # Internal-mechanism ablations for the V2 design.
    'full_no_slow_gate','full_no_moment','full_no_jump_innovation','full_no_jump_sparsity'
}


def build_model(args, input_dim):
    if args.model == 'tts_oc_ndplvm':
        mapping = {
            'base_reproduction': (ModelFlags(False, False, False), {}),
            'slow_only': (ModelFlags(True, False, False), {}),
            'jump_only': (ModelFlags(False, True, False), {}),
            'hamiltonian_only': (ModelFlags(False, False, True), {}),
            'slow_jump': (ModelFlags(True, True, False), {}),
            'full': (ModelFlags(True, True, True), {}),
            'no_slow': (ModelFlags(False, True, True), {}),
            'no_jump': (ModelFlags(True, False, True), {}),
            'no_hamiltonian': (ModelFlags(True, True, False), {}),
            # V2 mechanism ablations keep the three high-level ideas enabled and
            # remove one internal mechanism at a time.
            'full_no_slow_gate': (ModelFlags(True, True, True), {'use_slow_gate': False}),
            'full_no_moment': (ModelFlags(True, True, True), {'use_moment_correction': False}),
            'full_no_jump_innovation': (ModelFlags(True, True, True), {'use_jump_innovation': False}),
            'full_no_jump_sparsity': (ModelFlags(True, True, True), {'use_jump_sparsity': False}),
        }
        if args.variant not in mapping:
            raise ValueError(args.variant)
        flags, overrides = mapping[args.variant]
        return TwoTimeScaleOCNDPLVM(
            input_dim=input_dim, z_dim=args.z_dim, c_dim=args.c_dim, hidden=args.hidden,
            flags=flags, jump_lambda_max=args.jump_lambda_max,
            slow_alpha_max=args.slow_alpha_max, slow_feature_scale=args.slow_feature_scale,
            slow_state_bound=args.slow_state_bound, slow_forcing_max=args.slow_forcing_max,
            slow_correction_bound=args.slow_correction_bound, slow_variance_scale=args.slow_variance_scale,
            slow_correction_reg_weight=args.slow_correction_reg_weight,
            slow_correction_ratio_target=args.slow_correction_ratio_target,
            moment_loading_init=args.moment_loading_init,
            jump_log_scale_init=args.jump_log_scale_init,
            slow_ema_rate=args.slow_ema_rate, slow_time_scale=args.slow_time_scale,
            slow_gamma_scale=args.slow_gamma_scale, slow_beta_scale=args.slow_beta_scale,
            moment_output_scale=args.moment_output_scale,
            moment_curvature_max=args.moment_curvature_max,
            moment_correction_max=args.moment_correction_max,
            slow_gate_bias_init=args.slow_gate_bias_init,
            jump_intensity_bias_init=args.jump_intensity_bias_init,
            jump_sparsity_weight=args.jump_sparsity_weight,
            control_dim=args.control_dim, rnn_dim=args.rnn_dim, rnn_layers=args.rnn_layers,
            **overrides,
        )
    if args.model == 'legacy_oc_ndplvm':
        return LegacyOCNDPLVM(
            input_dim, z_dim=args.z_dim, hidden=args.hidden,
            control_dim=args.control_dim, rnn_dim=args.rnn_dim, rnn_layers=args.rnn_layers,
        )
    if args.model in {'nplvr','dplvm','ndplvm','pdtm','dbpsfa','dmvaer'}:
        return build_plvm_baseline(
            args.model, input_dim, args.z_dim, args.hidden,
            kl_weight=args.plvm_kl_weight, recon_weight=args.plvm_recon_weight,
            slow_weight=args.psfa_slow_weight, mix_weight=args.dmvaer_mix_weight,
            mixture_components=args.mixture_components,
        )
    return build_baseline(args.model, input_dim, args.history, args.horizon, args.hidden)


def infer_suite(model, variant):
    if model == 'tts_oc_ndplvm' and variant == 'full': return 'main'
    if model == 'tts_oc_ndplvm' and variant in {'slow_only','jump_only','hamiltonian_only'}: return 'component'
    if model == 'tts_oc_ndplvm' and variant.startswith('full_no_'): return 'diagnostic'
    if model == 'tts_oc_ndplvm': return 'ablation'
    if model in {'gru','lstm','tcn','transformer','mlp'}: return 'auxiliary'
    return 'comparison'


def main():
    ap=argparse.ArgumentParser(description='H=1 known-condition OC-NDPLVM: strict Slow + Jump + Hamiltonian')
    ap.add_argument('--dataset',choices=['REFORMER','HLT4','CO2ABS','CO2COMP'],required=True)
    ap.add_argument('--horizon',type=int,choices=[1],default=1)
    ap.add_argument('--model',default='tts_oc_ndplvm',choices=[
        'tts_oc_ndplvm','legacy_oc_ndplvm','nplvr','dplvm','ndplvm','pdtm','dbpsfa','dmvaer',
        'gru','lstm','tcn','transformer','mlp'])
    ap.add_argument('--variant',default='full',choices=sorted(STRICT_VARIANTS))
    ap.add_argument('--suite',choices=['main','component','ablation','mechanism','comparison','auxiliary','diagnostic'],default=None)
    ap.add_argument('--seed',type=int,default=2048)
    ap.add_argument('--device',default='cuda:0')
    ap.add_argument('--history',type=int,default=8)
    ap.add_argument('--z-dim',type=int,default=8)
    ap.add_argument('--control-dim',type=int,default=8)
    ap.add_argument('--rnn-dim',type=int,default=32)
    ap.add_argument('--rnn-layers',type=int,default=2)
    ap.add_argument('--c-dim',type=int,default=4)
    ap.add_argument('--hidden',type=int,default=32)
    ap.add_argument('--epochs',type=int,default=40)
    ap.add_argument('--patience',type=int,default=8)
    ap.add_argument('--batch-size',type=int,default=128)
    ap.add_argument('--slow-tbptt',type=int,default=128)
    ap.add_argument('--num-workers',type=int,default=0)
    ap.add_argument('--lr-fast',type=float,default=1e-3)
    ap.add_argument('--lr-slow',type=float,default=2e-4)
    ap.add_argument('--lr-jump',type=float,default=5e-4)
    ap.add_argument('--lr-value',type=float,default=1e-3)
    ap.add_argument('--jump-lambda-max',type=float,default=0.20)
    ap.add_argument('--slow-alpha-max',type=float,default=0.20)
    ap.add_argument('--slow-feature-scale',type=float,default=1.50)
    ap.add_argument('--slow-state-bound',type=float,default=3.0)
    ap.add_argument('--slow-forcing-max',type=float,default=0.15)
    ap.add_argument('--slow-correction-bound',type=float,default=0.10)
    ap.add_argument('--slow-variance-scale',type=float,default=0.25)
    ap.add_argument('--slow-correction-reg-weight',type=float,default=5e-4)
    ap.add_argument('--slow-correction-ratio-target',type=float,default=0.05)
    ap.add_argument('--moment-loading-init',type=float,default=0.50)
    ap.add_argument('--jump-log-scale-init',type=float,default=-2.0)
    ap.add_argument('--slow-ema-rate',type=float,default=0.01)
    ap.add_argument('--slow-time-scale',type=float,default=0.10)
    ap.add_argument('--slow-gamma-scale',type=float,default=0.05)
    ap.add_argument('--slow-beta-scale',type=float,default=0.05)
    ap.add_argument('--moment-output-scale',type=float,default=1.0)
    ap.add_argument('--moment-curvature-max',type=float,default=0.50)
    ap.add_argument('--moment-correction-max',type=float,default=0.20)
    ap.add_argument('--slow-gate-bias-init',type=float,default=-2.50)
    ap.add_argument('--jump-intensity-bias-init',type=float,default=-2.5)
    ap.add_argument('--jump-sparsity-weight',type=float,default=2e-4)
    ap.add_argument('--beta',type=float,default=1e-3)
    ap.add_argument('--history-recon',type=float,default=0.1)
    ap.add_argument('--plvm-kl-weight',type=float,default=1e-3)
    ap.add_argument('--plvm-recon-weight',type=float,default=0.10)
    ap.add_argument('--psfa-slow-weight',type=float,default=0.05)
    ap.add_argument('--dmvaer-mix-weight',type=float,default=1e-3)
    ap.add_argument('--mixture-components',type=int,default=3)
    ap.add_argument('--data-root',default=str(ROOT/'data'))
    ap.add_argument('--out-root',default=str(ROOT/'result'))
    ap.add_argument('--max-train-windows-per-condition',type=int,default=0)
    ap.add_argument('--max-test-points-per-condition',type=int,default=0)
    ap.add_argument('--overwrite',action='store_true')
    args=ap.parse_args()

    set_seed(args.seed)
    if args.device.startswith('cuda') and not torch.cuda.is_available():
        print('[warn] CUDA unavailable; falling back to CPU'); args.device='cpu'
    suite=args.suite or infer_suite(args.model,args.variant)
    tag=f'{args.dataset}_H1_KNOWN_{args.model}_{args.variant}_s{args.seed}'
    out=Path(args.out_root)/tag
    if (out/'metrics.csv').exists() and not args.overwrite:
        print(f'[skip] completed result exists: {out/"metrics.csv"}'); return
    out=ensure_dir(out)

    bundle=load_dataset(args.data_root,args.dataset)
    scaler=ScalerPack().fit_conditions(bundle.train)
    train_c=scaler.transform_conditions(bundle.train)
    val_c=scaler.transform_conditions(bundle.val)
    test_c=scaler.transform_conditions(bundle.test)
    model=build_model(args,bundle.input_dim)

    # Fair paper ablation: every tts_oc_ndplvm variant uses one condition-balanced
    # chronological optimizer schedule. Legacy OC-NDPLVM keeps its original protocol.
    train_sets=make_window_datasets(train_c,args.history,args.horizon,args.max_train_windows_per_condition)
    train_ds,sampler=make_balanced_concat_sampler(train_sets)
    train_loader=DataLoader(train_ds,batch_size=args.batch_size,sampler=sampler,
        num_workers=args.num_workers,pin_memory=args.device.startswith('cuda'),
        persistent_workers=(args.num_workers>0))
    val_sets=make_window_datasets(val_c,args.history,args.horizon,
        max(0,args.max_train_windows_per_condition//4) if args.max_train_windows_per_condition else 0)
    val_loaders={name:DataLoader(ds,batch_size=args.batch_size,shuffle=False,
        num_workers=args.num_workers,pin_memory=args.device.startswith('cuda'),
        persistent_workers=(args.num_workers>0)) for name,ds in val_sets.items()}

    trainer=ExperimentTrainer(model,args.device,lr_fast=args.lr_fast,lr_slow=args.lr_slow,
        lr_jump=args.lr_jump,lr_value=args.lr_value,beta=args.beta,history_recon=args.history_recon,seed=args.seed)
    use_slow=bool(getattr(model,'requires_chronological_training',False) or getattr(model,'requires_persistent_context',False))
    train_desc=f'train_windows={sum(len(x) for x in train_sets.values())}'
    if use_slow: train_desc += f' chronological_tts=true balanced_tbptt={args.slow_tbptt}'
    print(f'[run] {tag} suite={suite} device={args.device} params={count_parameters(model):,} {train_desc} conditions={len(train_c)}')

    t0=time.time()
    hist=trainer.fit(train_loader,val_loaders,args.epochs,args.patience,
        train_conditions=train_c if use_slow else None,
        valid_conditions=val_c if use_slow else None,
        history=args.history,slow_tbptt=args.slow_tbptt,
        max_train_targets_per_condition=args.max_train_windows_per_condition if use_slow else 0)
    offline_state=trainer.snapshot_model_state()

    prefix_c=None
    if use_slow:
        prefix_c={}
        for name in train_c:
            prefix_c[name]=ConditionSeries(name=name,
                u=np.concatenate([train_c[name].u,val_c[name].u],axis=0),
                y=np.concatenate([train_c[name].y,val_c[name].y],axis=0))

    metrics,per_condition,detail=prequential_evaluate_conditions(
        trainer,test_c,args.history,args.horizon,scaler,
        max_test_points=args.max_test_points_per_condition,prefix_conditions=prefix_c)
    elapsed=time.time()-t0
    row={
        'dataset':args.dataset,'H':1,
        'condition_protocol':'all_csv_known; per-condition regime-balanced chronological split; no random shuffling',
        'suite':suite,'model':args.model,'variant':args.variant,'seed':args.seed,
        'online_parameter_update':False,'params':count_parameters(model),'seconds':elapsed,
        'model_family':getattr(model,'baseline_family','unknown'),
        'implementation_note':getattr(model,'fidelity_note','package implementation'),**metrics}
    pd.DataFrame([row]).to_csv(out/'metrics.csv',index=False)
    pd.DataFrame(per_condition).assign(dataset=args.dataset,model=args.model,variant=args.variant,seed=args.seed).to_csv(out/'per_condition_metrics.csv',index=False)

    pred_cols=['condition','t','true','pred','residual','jump_lambda','jump_var','jump_count',
        'slow_mean','slow_var','fast_var','control_var','control_norm','value_grad_norm','L_mean',
        'slow_context_norm','slow_correction_norm','base_transition_norm','slow_to_base_ratio',
        'slow_var_correction_norm','slowvar_to_base_var_ratio','jump_var_correction_norm','jump_to_base_var_ratio',
        'moment_output_correction','jump_innovation_norm','slow_input_ema_norm',
        'slow_gamma_deviation_norm','slow_beta_norm','slow_gate','slow_drift_score','moment_curvature_norm']
    pd.DataFrame({k:detail[k] for k in pred_cols}).rename(columns={'t':'t_in_test_split'}).to_csv(out/'predictions.csv',index=False)
    np.savez_compressed(out/'predictions.npz',**detail)
    pd.DataFrame(hist).to_csv(out/'training_history.csv',index=False)
    trainer.restore_model_state(offline_state,reset_optimizer=True)
    torch.save({'model':trainer.model.state_dict(),'args':vars(args),'suite':suite},out/'model.pt')
    save_json(row,out/'summary.json'); save_json({**vars(args),'suite':suite},out/'config.json')
    save_json({
        'train_conditions':{k:len(v.u) for k,v in bundle.train.items()},
        'val_conditions':{k:len(v.u) for k,v in bundle.val.items()},
        'test_conditions':{k:len(v.u) for k,v in bundle.test.items()},
        'scaler_fit':'train split only, pooled across known conditions',
        'original_source_policy':'reference_original/ and legacy/ are immutable copies of uploaded original code',
        'original_parameter_policy':'NOT frozen; selected model is jointly trained. Original architecture/source is unchanged.',
        'hamiltonian_policy':'Slow-decoupled convex V(z,xi), xi=[y_or_yhat,log(1+Var)]; P=RR^T+epsI; nu=-L^T grad_z V; controlled candidate z^-+dt*L*nu; current true target is never used at target time',
        'train_sampling':('TTS variants: matched condition-balanced chronological chunks across high-level ablations' if use_slow else 'legacy condition-balanced rolling-window sampler'),
        'persistent_training':use_slow,
        'slow_definition':'train-standardized low-pass process context u_bar drives a bounded mean-reverting slow SDE: dc=eps_s(-alpha*c+f_bounded(u_bar))dt+sqrt(eps_s)B(c)dW; c is numerically bounded',
        'slow_mean_path':'exact-zero-init residual path: c -> bounded gain/bias -> elementwise correction budget -> drift-selective gate -> fast prior',
        'slow_diffusion_path':'continuous slow covariance -> conservative slow_variance_scale * diag(G Sigma G^T) -> fast prior variance; Jump covariance remains unscaled',
        'slow_stability':{'state_bound':args.slow_state_bound,'forcing_max':args.slow_forcing_max,'correction_bound':args.slow_correction_bound,'variance_scale':args.slow_variance_scale,'correction_ratio_target':args.slow_correction_ratio_target,'correction_reg_weight':args.slow_correction_reg_weight},
        'jump_definition':'zero first moment; covariance=lambda(c, innovation)*sigma_J^2*dt with weak activity sparsity regularization',
        'jump_intensity':'lambda(c, x-u_bar); Jump-only uses c=0 with the same persistent condition-level EMA semantics as Full',
        'jump_variance_path':'jump covariance -> diag(G Sigma_jump G^T) -> fast prior variance -> bounded Taylor-style H=1 moment correction; never direct fast mean',
        'observation_path':'matched TTS decoder g(z)=linear(z)+0.5*sum kappa_i z_i^2; exact Gaussian moment E[g(z)]=linear(mu)+0.5*sum kappa_i(mu_i^2+Var_i); legacy baseline remains linear',
        'v2_mechanisms':{'slow_gate':getattr(model,'use_slow_gate',None),'moment_correction':getattr(model,'use_moment_correction',None),'jump_innovation':getattr(model,'use_jump_innovation',None),'jump_sparsity':getattr(model,'use_jump_sparsity',None)},
        'quality_metrics':['RMSE','MAE','MAPE','R2','SEP','Bias'],
        'standard_error':'condition-level SEM across known conditions; not seed-level SE',
        'allowed_method_extensions':['slow latent variable','compensated Levy/Poisson jump','Hamiltonian-consistent control'],
    },out/'protocol.json')
    print(json.dumps(row,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
