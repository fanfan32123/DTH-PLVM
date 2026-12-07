#!/usr/bin/env python
from __future__ import annotations

"""Slow-/Jump-specific H=1 evaluation for the paper.

This script does NOT retrain a model and does NOT use y to define regimes.
It derives two model-independent process scores from the measured x variables:

Slow drift score:
    || EMA_t(x) - EMA_{t-L}(x) ||_2 / sqrt(D)
Jump / abrupt score:
    || x_t - EMA_{t-1}(x) ||_2 / sqrt(D)

The process variables are standardized using TRAIN data only. Quantile thresholds
are also estimated on TRAIN only. Test targets are used only after the subsets are
fixed, to compute H=1 soft-sensing metrics.
"""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import load_dataset, ScalerPack
from src.metrics import regression_metrics, standard_error


def _safe_metrics(df: pd.DataFrame) -> dict:
    if len(df) == 0:
        return {k: np.nan for k in ['rmse','mae','mape','r2','sep','bias','bias_se']}
    return regression_metrics(df['true'].to_numpy(), df['pred'].to_numpy())


def _ema_process_scores(x: np.ndarray, ema_rate: float, slow_lag: int) -> tuple[np.ndarray, np.ndarray]:
    """Return model-independent slow-drift and abruptness scores for one trajectory."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or len(x) == 0:
        raise ValueError('x must be non-empty [T,D]')
    d = max(int(x.shape[1]), 1)
    scale = math.sqrt(d)
    ema = np.empty_like(x)
    jump = np.zeros(len(x), dtype=np.float64)
    ema[0] = x[0]
    jump[0] = 0.0
    for t in range(1, len(x)):
        # Innovation is measured against the PRE-update low-frequency baseline.
        jump[t] = np.linalg.norm(x[t] - ema[t-1]) / scale
        ema[t] = (1.0 - ema_rate) * ema[t-1] + ema_rate * x[t]
    slow = np.full(len(x), np.nan, dtype=np.float64)
    lag = max(int(slow_lag), 1)
    for t in range(lag, len(x)):
        slow[t] = np.linalg.norm(ema[t] - ema[t-lag]) / scale
    return slow, jump


def build_process_reference(data_root: Path, dataset: str, ema_rate: float, slow_lag: int,
                            slow_q50: float, slow_q90: float,
                            jump_q90: float, jump_q95: float) -> tuple[pd.DataFrame, dict]:
    """Build test process scores and TRAIN-only thresholds for one dataset."""
    bundle = load_dataset(data_root, dataset)
    scaler = ScalerPack().fit_conditions(bundle.train)

    train_slow, train_jump = [], []
    test_rows = []

    for name in sorted(bundle.train):
        tr = scaler.tx(bundle.train[name].u)
        va = scaler.tx(bundle.val[name].u)
        te = scaler.tx(bundle.test[name].u)

        # Training reference scores: only train data is used for thresholds.
        s_tr, j_tr = _ema_process_scores(tr, ema_rate, slow_lag)
        train_slow.extend(s_tr[np.isfinite(s_tr)].tolist())
        train_jump.extend(j_tr[np.isfinite(j_tr)].tolist())

        # Test scores are warmed chronologically by train+val process inputs only.
        all_x = np.concatenate([tr, va, te], axis=0)
        s_all, j_all = _ema_process_scores(all_x, ema_rate, slow_lag)
        off = len(tr) + len(va)
        s_te = s_all[off:off+len(te)]
        j_te = j_all[off:off+len(te)]
        for t, (ss, js) in enumerate(zip(s_te, j_te)):
            test_rows.append({
                'condition': name,
                't_in_test_split': int(t),
                'process_slow_drift_score': float(ss) if np.isfinite(ss) else np.nan,
                'process_jump_score': float(js),
            })

    if not train_slow or not train_jump:
        raise RuntimeError(f'not enough training samples to define regimes for {dataset}')

    thresholds = {
        'dataset': dataset,
        'definition': 'process-only; x standardized on train; thresholds from train only',
        'ema_rate': float(ema_rate),
        'slow_lag': int(slow_lag),
        'slow_q50': float(np.quantile(train_slow, slow_q50)),
        'slow_q90': float(np.quantile(train_slow, slow_q90)),
        'jump_q90': float(np.quantile(train_jump, jump_q90)),
        'jump_q95': float(np.quantile(train_jump, jump_q95)),
    }
    ref = pd.DataFrame(test_rows)
    ref['slow_regime'] = np.select(
        [ref['process_slow_drift_score'] <= thresholds['slow_q50'],
         ref['process_slow_drift_score'] <= thresholds['slow_q90']],
        ['low_drift', 'medium_drift'], default='high_drift')
    ref.loc[~np.isfinite(ref['process_slow_drift_score']), 'slow_regime'] = 'unscored'
    ref['jump_regime'] = np.select(
        [ref['process_jump_score'] <= thresholds['jump_q90'],
         ref['process_jump_score'] <= thresholds['jump_q95']],
        ['normal', 'transition'], default='abrupt')
    return ref, thresholds


def discover_runs(result_root: Path) -> Dict[tuple, dict]:
    runs: Dict[tuple, dict] = {}
    for p in sorted(result_root.glob('*/predictions.csv')):
        cfgp = p.parent / 'config.json'
        if not cfgp.exists():
            continue
        try:
            cfg = json.loads(cfgp.read_text(encoding='utf-8'))
            df = pd.read_csv(p)
        except Exception as e:
            print(f'[warn] skip {p}: {e}')
            continue
        needed = {'condition','t_in_test_split','true','pred'}
        if not needed.issubset(df.columns):
            print(f'[warn] skip {p}: missing {sorted(needed-set(df.columns))}')
            continue
        key = (str(cfg.get('dataset')), str(cfg.get('model')), str(cfg.get('variant')), int(cfg.get('seed', 0)))
        # Prefer the most recently modified duplicate run.
        prev = runs.get(key)
        if prev is None or p.stat().st_mtime >= prev['path'].stat().st_mtime:
            runs[key] = {'config': cfg, 'pred': df, 'path': p}
    return runs


def _selector(model: str, variant: str):
    return model, variant


PAIR_SPECS = [
    # Slow contribution at three increasingly strong contexts.
    ('slow', 'Matched Original -> Slow only', _selector('tts_oc_ndplvm','base_reproduction'), _selector('tts_oc_ndplvm','slow_only')),
    ('slow', 'Hamiltonian -> Slow+Hamiltonian', _selector('tts_oc_ndplvm','hamiltonian_only'), _selector('tts_oc_ndplvm','no_jump')),
    ('slow', 'Jump+Hamiltonian -> Full', _selector('tts_oc_ndplvm','no_slow'), _selector('tts_oc_ndplvm','full')),
    # Jump contribution with/without Slow.
    ('jump', 'Matched Original -> Jump only', _selector('tts_oc_ndplvm','base_reproduction'), _selector('tts_oc_ndplvm','jump_only')),
    ('jump', 'Hamiltonian -> Jump+Hamiltonian', _selector('tts_oc_ndplvm','hamiltonian_only'), _selector('tts_oc_ndplvm','no_slow')),
    ('jump', 'Slow+Hamiltonian -> Full', _selector('tts_oc_ndplvm','no_jump'), _selector('tts_oc_ndplvm','full')),
]


def add_reference(pred: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    out = pred.merge(ref, on=['condition','t_in_test_split'], how='left', validate='one_to_one')
    if out['process_jump_score'].isna().any():
        n = int(out['process_jump_score'].isna().sum())
        raise ValueError(f'{n} predictions could not be aligned to process scores')
    return out


def subset_metric_rows(dataset: str, model: str, variant: str, seed: int, df: pd.DataFrame) -> list[dict]:
    rows = []
    families = [
        ('all', [('all', np.ones(len(df), dtype=bool))], None),
        ('slow', [(x, df['slow_regime'].eq(x).to_numpy()) for x in ['low_drift','medium_drift','high_drift']], 'process_slow_drift_score'),
        ('jump', [(x, df['jump_regime'].eq(x).to_numpy()) for x in ['normal','transition','abrupt']], 'process_jump_score'),
    ]
    for family, subsets, score_col in families:
        for subset, mask in subsets:
            d = df.loc[mask].copy()
            if len(d) == 0:
                continue
            m = _safe_metrics(d)
            rows.append({
                'dataset':dataset,'model':model,'variant':variant,'seed':seed,
                'subset_family':family,'subset':subset,'n':len(d),
                'n_conditions':d['condition'].nunique(),
                'score_mean':float(d[score_col].mean()) if score_col else np.nan,
                **m,
            })
    return rows


def paired_gain_rows(dataset: str, seed: int, family: str, comparison: str,
                     base: pd.DataFrame, cand: pd.DataFrame) -> list[dict]:
    keep = ['condition','t_in_test_split','true','pred','slow_regime','jump_regime',
            'process_slow_drift_score','process_jump_score']
    b = base[keep].rename(columns={'pred':'pred_base','true':'true_base'})
    c = cand[['condition','t_in_test_split','true','pred']].rename(columns={'pred':'pred_cand','true':'true_cand'})
    m = b.merge(c, on=['condition','t_in_test_split'], how='inner', validate='one_to_one')
    if len(m) == 0:
        return []
    if not np.allclose(m['true_base'], m['true_cand'], rtol=1e-6, atol=1e-8):
        raise ValueError(f'target mismatch in paired comparison {dataset} {comparison} seed={seed}')
    m = m.rename(columns={'true_base':'true'})
    subsets = [('all', np.ones(len(m), dtype=bool))]
    if family == 'slow':
        subsets += [(s, m['slow_regime'].eq(s).to_numpy()) for s in ['low_drift','medium_drift','high_drift']]
    else:
        subsets += [(s, m['jump_regime'].eq(s).to_numpy()) for s in ['normal','transition','abrupt']]
    rows = []
    for subset, mask in subsets:
        d = m.loc[mask]
        if len(d) == 0:
            continue
        mb = regression_metrics(d['true'], d['pred_base'])
        mc = regression_metrics(d['true'], d['pred_cand'])
        gain = 100.0 * (mb['rmse'] - mc['rmse']) / max(mb['rmse'], 1e-12)
        rows.append({
            'dataset':dataset,'seed':seed,'mechanism':family,'comparison':comparison,
            'subset':subset,'n':len(d),'n_conditions':d['condition'].nunique(),
            'baseline_rmse':mb['rmse'],'candidate_rmse':mc['rmse'],'rmse_gain_pct':gain,
            'baseline_mae':mb['mae'],'candidate_mae':mc['mae'],
            'baseline_sep':mb['sep'],'candidate_sep':mc['sep'],
            'baseline_bias':mb['bias'],'candidate_bias':mc['bias'],
        })
    return rows


def mechanism_rows(dataset: str, model: str, variant: str, seed: int, df: pd.DataFrame) -> list[dict]:
    rows = []
    # Jump: is learned activity concentrated in abrupt process regions?
    if 'jump_lambda' in df and np.isfinite(df['jump_lambda']).any():
        normal = df[df['jump_regime']=='normal']
        abrupt = df[df['jump_regime']=='abrupt']
        if len(normal) and len(abrupt):
            nmean = float(normal['jump_lambda'].mean())
            amean = float(abrupt['jump_lambda'].mean())
            corr = float(df[['process_jump_score','jump_lambda']].corr(method='spearman').iloc[0,1])
            row = {
                'dataset':dataset,'model':model,'variant':variant,'seed':seed,'mechanism':'jump',
                'activation_metric':'jump_lambda','normal_mean':nmean,'target_regime_mean':amean,
                'target_to_normal_ratio':amean/max(abs(nmean),1e-12),'spearman_score_activation':corr,
            }
            if 'jump_to_base_var_ratio' in df:
                row['normal_aux_mean'] = float(normal['jump_to_base_var_ratio'].mean())
                row['target_aux_mean'] = float(abrupt['jump_to_base_var_ratio'].mean())
            rows.append(row)
    # Slow: is Slow modulation stronger in high-drift process regions?
    if 'slow_to_base_ratio' in df and np.isfinite(df['slow_to_base_ratio']).any():
        low = df[df['slow_regime']=='low_drift']
        high = df[df['slow_regime']=='high_drift']
        if len(low) and len(high):
            lmean = float(low['slow_to_base_ratio'].mean())
            hmean = float(high['slow_to_base_ratio'].mean())
            valid = df[np.isfinite(df['process_slow_drift_score'])]
            corr = float(valid[['process_slow_drift_score','slow_to_base_ratio']].corr(method='spearman').iloc[0,1]) if len(valid)>2 else np.nan
            row = {
                'dataset':dataset,'model':model,'variant':variant,'seed':seed,'mechanism':'slow',
                'activation_metric':'slow_to_base_ratio','normal_mean':lmean,'target_regime_mean':hmean,
                'target_to_normal_ratio':hmean/max(abs(lmean),1e-12),'spearman_score_activation':corr,
            }
            if 'slow_gate' in df:
                row['normal_aux_mean'] = float(low['slow_gate'].mean())
                row['target_aux_mean'] = float(high['slow_gate'].mean())
            rows.append(row)
        # Scalar slow summary smoothness diagnostic. This is supportive, not a replacement for RMSE.
        if 'slow_mean' in df:
            acs, tvs = [], []
            for _, g in df.sort_values(['condition','t_in_test_split']).groupby('condition'):
                s = g['slow_mean'].to_numpy(dtype=float)
                s = s[np.isfinite(s)]
                if len(s) > 2 and np.std(s[:-1]) > 1e-12 and np.std(s[1:]) > 1e-12:
                    acs.append(np.corrcoef(s[:-1],s[1:])[0,1])
                    tvs.append(np.mean(np.abs(np.diff(s))))
            if acs:
                rows.append({
                    'dataset':dataset,'model':model,'variant':variant,'seed':seed,'mechanism':'slow',
                    'activation_metric':'slow_state_temporal_smoothness',
                    'normal_mean':np.nan,'target_regime_mean':np.nan,'target_to_normal_ratio':np.nan,
                    'spearman_score_activation':np.nan,
                    'slow_mean_lag1_autocorr':float(np.nanmean(acs)),
                    'slow_mean_total_variation':float(np.nanmean(tvs)),
                })
    return rows


def aggregate_seed_gains(gains: pd.DataFrame) -> pd.DataFrame:
    if gains.empty:
        return pd.DataFrame()
    rows=[]
    for keys,g in gains.groupby(['dataset','mechanism','comparison','subset'], dropna=False):
        vals=g['rmse_gain_pct'].to_numpy(dtype=float)
        rows.append({
            'dataset':keys[0],'mechanism':keys[1],'comparison':keys[2],'subset':keys[3],
            'n_seeds':g['seed'].nunique(),
            'mean_rmse_gain_pct':float(np.nanmean(vals)),
            'seed_sem_rmse_gain_pct':standard_error(vals),
            'mean_baseline_rmse':float(g['baseline_rmse'].mean()),
            'mean_candidate_rmse':float(g['candidate_rmse'].mean()),
            'mean_n':float(g['n'].mean()),
        })
    return pd.DataFrame(rows)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data-root', type=Path, default=ROOT/'data')
    ap.add_argument('--result-root', type=Path, default=ROOT/'result')
    ap.add_argument('--ema-rate', type=float, default=0.05)
    ap.add_argument('--slow-lag', type=int, default=50)
    ap.add_argument('--slow-q50', type=float, default=0.50)
    ap.add_argument('--slow-q90', type=float, default=0.90)
    ap.add_argument('--jump-q90', type=float, default=0.90)
    ap.add_argument('--jump-q95', type=float, default=0.95)
    args=ap.parse_args()

    runs=discover_runs(args.result_root)
    if not runs:
        print('No predictions.csv runs found under result/. Run experiments first.')
        return

    datasets=sorted({k[0] for k in runs})
    refs, thresholds = {}, {}
    for ds in datasets:
        try:
            refs[ds], thresholds[ds] = build_process_reference(
                args.data_root, ds, args.ema_rate, args.slow_lag,
                args.slow_q50, args.slow_q90, args.jump_q90, args.jump_q95)
        except Exception as e:
            print(f'[warn] cannot build process reference for {ds}: {e}')

    merged_runs={}
    metric_rows=[]
    activation=[]
    for key,run in runs.items():
        ds,model,variant,seed=key
        if ds not in refs:
            continue
        try:
            d=add_reference(run['pred'],refs[ds])
        except Exception as e:
            print(f'[warn] skip {key}: {e}')
            continue
        merged_runs[key]=d
        metric_rows += subset_metric_rows(ds,model,variant,seed,d)
        activation += mechanism_rows(ds,model,variant,seed,d)

    gains=[]
    for ds in sorted(refs):
        seeds=sorted({k[3] for k in merged_runs if k[0]==ds})
        for seed in seeds:
            for family,comp,bsel,csel in PAIR_SPECS:
                bk=(ds,bsel[0],bsel[1],seed); ck=(ds,csel[0],csel[1],seed)
                if bk not in merged_runs or ck not in merged_runs:
                    continue
                gains += paired_gain_rows(ds,seed,family,comp,merged_runs[bk],merged_runs[ck])

    out_metrics=pd.DataFrame(metric_rows)
    out_gains=pd.DataFrame(gains)
    out_activation=pd.DataFrame(activation)
    out_summary=aggregate_seed_gains(out_gains)

    args.result_root.mkdir(parents=True,exist_ok=True)
    out_metrics.to_csv(args.result_root/'REGIME_METRICS.csv',index=False)
    out_gains.to_csv(args.result_root/'REGIME_PAIRED_GAINS.csv',index=False)
    out_activation.to_csv(args.result_root/'MECHANISM_ACTIVATION.csv',index=False)
    out_summary.to_csv(args.result_root/'REGIME_GAIN_SUMMARY.csv',index=False)
    (args.result_root/'REGIME_THRESHOLDS.json').write_text(json.dumps(thresholds,ensure_ascii=False,indent=2),encoding='utf-8')

    print('\n=== TRAIN-DEFINED PROCESS REGIME THRESHOLDS ===')
    print(json.dumps(thresholds,ensure_ascii=False,indent=2))
    if not out_gains.empty:
        focus=out_gains[out_gains['subset'].isin(['high_drift','abrupt','all'])]
        print('\n=== SLOW / JUMP PAIRED H=1 GAINS (positive = candidate lower RMSE) ===')
        print(focus.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    if not out_activation.empty:
        print('\n=== MECHANISM ACTIVATION DIAGNOSTICS ===')
        print(out_activation.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
    print('\nWrote:')
    for f in ['REGIME_METRICS.csv','REGIME_PAIRED_GAINS.csv','MECHANISM_ACTIVATION.csv','REGIME_GAIN_SUMMARY.csv','REGIME_THRESHOLDS.json']:
        print(' -', args.result_root/f)


if __name__=='__main__':
    main()
