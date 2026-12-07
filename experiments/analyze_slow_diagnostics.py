#!/usr/bin/env python
from __future__ import annotations
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / 'result'


def main():
    rows=[]
    for p in sorted(RESULT.glob('*/predictions.csv')):
        try:
            df=pd.read_csv(p)
        except Exception:
            continue
        cfg=p.parent/'config.json'
        if not cfg.exists():
            continue
        import json
        c=json.loads(cfg.read_text(encoding='utf-8'))
        if c.get('model')!='tts_oc_ndplvm':
            continue
        if 'slow_to_base_ratio' not in df.columns:
            continue
        rows.append({
            'dataset':c.get('dataset'), 'variant':c.get('variant'),
            'mean_abs_slow_state':df['slow_mean'].abs().mean() if 'slow_mean' in df else float('nan'),
            'mean_slow_var':df['slow_var'].mean() if 'slow_var' in df else float('nan'),
            'mean_slow_correction_norm':df['slow_correction_norm'].mean(),
            'mean_base_transition_norm':df['base_transition_norm'].mean(),
            'mean_slow_to_base_ratio':df['slow_to_base_ratio'].mean(),
            'p95_slow_to_base_ratio':df['slow_to_base_ratio'].quantile(.95),
            'max_slow_to_base_ratio':df['slow_to_base_ratio'].max(),
            'mean_slow_var_correction_norm':df['slow_var_correction_norm'].mean() if 'slow_var_correction_norm' in df else float('nan'),
            'mean_slowvar_to_base_var_ratio':df['slowvar_to_base_var_ratio'].mean() if 'slowvar_to_base_var_ratio' in df else float('nan'),
            'p95_slowvar_to_base_var_ratio':df['slowvar_to_base_var_ratio'].quantile(.95) if 'slowvar_to_base_var_ratio' in df else float('nan'),
            'max_slowvar_to_base_var_ratio':df['slowvar_to_base_var_ratio'].max() if 'slowvar_to_base_var_ratio' in df else float('nan'),
            'mean_jump_var_correction_norm':df['jump_var_correction_norm'].mean() if 'jump_var_correction_norm' in df else float('nan'),
            'mean_jump_to_base_var_ratio':df['jump_to_base_var_ratio'].mean() if 'jump_to_base_var_ratio' in df else float('nan'),
            'p95_jump_to_base_var_ratio':df['jump_to_base_var_ratio'].quantile(.95) if 'jump_to_base_var_ratio' in df else float('nan'),
            'max_jump_to_base_var_ratio':df['jump_to_base_var_ratio'].max() if 'jump_to_base_var_ratio' in df else float('nan'),
            'mean_moment_output_correction':df['moment_output_correction'].mean() if 'moment_output_correction' in df else float('nan'),
            'mean_jump_innovation_norm':df['jump_innovation_norm'].mean() if 'jump_innovation_norm' in df else float('nan'),
            'mean_slow_input_ema_norm':df['slow_input_ema_norm'].mean() if 'slow_input_ema_norm' in df else float('nan'),
            'mean_slow_gamma_deviation_norm':df['slow_gamma_deviation_norm'].mean() if 'slow_gamma_deviation_norm' in df else float('nan'),
            'mean_slow_beta_norm':df['slow_beta_norm'].mean() if 'slow_beta_norm' in df else float('nan'),
            'mean_slow_gate':df['slow_gate'].mean() if 'slow_gate' in df else float('nan'),
            'p95_slow_gate':df['slow_gate'].quantile(.95) if 'slow_gate' in df else float('nan'),
            'mean_slow_drift_score':df['slow_drift_score'].mean() if 'slow_drift_score' in df else float('nan'),
            'mean_moment_curvature_norm':df['moment_curvature_norm'].mean() if 'moment_curvature_norm' in df else float('nan'),
        })
    if not rows:
        print('No slow diagnostic predictions found yet.')
        return
    out=pd.DataFrame(rows).sort_values(['dataset','variant'])
    out.to_csv(RESULT/'SLOW_DIAGNOSTICS.csv',index=False)
    print('\n=== SLOW / JUMP NUMERICAL DIAGNOSTICS ===')
    print(out.to_string(index=False, float_format=lambda x:f'{x:.6f}'))
    print('\nWrote result/SLOW_DIAGNOSTICS.csv')

if __name__=='__main__':
    main()
