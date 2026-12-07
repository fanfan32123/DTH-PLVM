#!/usr/bin/env python
from __future__ import annotations
from pathlib import Path
import math
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'result'


def _f(x, n=6):
    try:
        if pd.isna(x):
            return ''
        return f'{float(x):.{n}f}'
    except Exception:
        return str(x)


def _v(row, key, default=math.nan):
    try:
        x = row.get(key, default)
        return float(x) if not pd.isna(x) else default
    except Exception:
        return default


def _collect():
    rows, pc_rows = [], []
    for p in sorted(RESULTS.glob('*/metrics.csv')):
        try:
            rows.append(pd.read_csv(p))
            pc = p.parent / 'per_condition_metrics.csv'
            if pc.exists():
                pc_rows.append(pd.read_csv(pc))
        except Exception as e:
            print('[aggregate skip]', p, e)
    if not rows:
        return None, None
    df = pd.concat(rows, ignore_index=True)
    sort_cols = [c for c in ['dataset', 'suite', 'model', 'variant', 'seed'] if c in df.columns]
    df = df.sort_values(sort_cols).reset_index(drop=True)
    pcdf = pd.concat(pc_rows, ignore_index=True) if pc_rows else None
    return df, pcdf


def _pick(df, dataset, model, variant='full'):
    x = df[(df.dataset == dataset) & (df.model == model) & (df.variant == variant)]
    if x.empty:
        return None
    if 'seed' in x.columns and (x['seed'] == 2048).any():
        return x[x['seed'] == 2048].iloc[-1]
    return x.iloc[-1]


def _final_table(df, dataset):
    specs = [
        ('External baseline', 'Original OC-NDPLVM (legacy protocol)', 'legacy_oc_ndplvm', 'full'),
        ('Component addition', 'Original OC-NDPLVM (matched protocol)', 'tts_oc_ndplvm', 'base_reproduction'),
        ('Component addition', 'Original + Slow', 'tts_oc_ndplvm', 'slow_only'),
        ('Component addition', 'Original + Jump', 'tts_oc_ndplvm', 'jump_only'),
        ('Component addition', 'Original + Hamiltonian', 'tts_oc_ndplvm', 'hamiltonian_only'),
        ('Full / subtraction ablation', 'Full = Slow + Jump + Hamiltonian', 'tts_oc_ndplvm', 'full'),
        ('Full / subtraction ablation', 'Full - Slow = Jump + Hamiltonian', 'tts_oc_ndplvm', 'no_slow'),
        ('Full / subtraction ablation', 'Full - Jump = Slow + Hamiltonian', 'tts_oc_ndplvm', 'no_jump'),
        ('Full / subtraction ablation', 'Full - Hamiltonian = Slow + Jump', 'tts_oc_ndplvm', 'no_hamiltonian'),
        ('Comparison', 'NDPLVM', 'ndplvm', 'full'),
        ('Comparison', 'DPLVM', 'dplvm', 'full'),
        ('Comparison', 'NPLVR', 'nplvr', 'full'),
        ('Comparison', 'PDTM', 'pdtm', 'full'),
        ('Comparison', 'DBPSFA', 'dbpsfa', 'full'),
        ('Comparison', 'DMVAER', 'dmvaer', 'full'),
    ]
    orig = _pick(df, dataset, 'legacy_oc_ndplvm', 'full')
    matched = _pick(df, dataset, 'tts_oc_ndplvm', 'base_reproduction')
    full = _pick(df, dataset, 'tts_oc_ndplvm', 'full')
    orig_rmse = _v(orig, 'macro_rmse') if orig is not None else math.nan
    matched_rmse = _v(matched, 'macro_rmse') if matched is not None else math.nan
    full_rmse = _v(full, 'macro_rmse') if full is not None else math.nan
    out = []
    metric_cols = [
        'macro_rmse', 'macro_rmse_se', 'macro_mae', 'macro_mae_se',
        'macro_mape', 'macro_mape_se', 'macro_r2', 'macro_r2_se',
        'macro_sep', 'macro_sep_se', 'macro_bias', 'macro_bias_se',
        'pooled_rmse', 'pooled_mae', 'pooled_mape', 'pooled_r2',
        'pooled_sep', 'pooled_bias', 'pooled_bias_se',
    ]
    for group, label, model, variant in specs:
        r = _pick(df, dataset, model, variant)
        if r is None:
            continue
        rmse = _v(r, 'macro_rmse')
        vs_orig = (rmse / orig_rmse - 1.0) * 100.0 if math.isfinite(orig_rmse) and orig_rmse else math.nan
        vs_full = (rmse / full_rmse - 1.0) * 100.0 if math.isfinite(full_rmse) and full_rmse else math.nan
        row = {
            'group': group,
            'experiment': label,
            'model': model,
            'variant': variant,
            'rmse_change_vs_original_pct': vs_orig,
            'rmse_change_vs_matched_base_pct': (
                (rmse / matched_rmse - 1.0) * 100.0
                if math.isfinite(matched_rmse) and matched_rmse else math.nan
            ),
            'rmse_change_vs_full_pct': vs_full,
        }
        for c in metric_cols:
            row[c] = _v(r, c)
        out.append(row)
    return pd.DataFrame(out)


def _pm(mean, se):
    if pd.isna(mean):
        return ''
    if pd.isna(se):
        return _f(mean)
    return f'{float(mean):.6f} ± {float(se):.6f}'


def _print_table(dataset, table):
    print('\n' + '=' * 178)
    print(f'{dataset} FINAL QUALITY-PREDICTION RESULTS  |  H=1, seed=2048, regime-balanced chronological split')
    print('=' * 178)
    if table.empty:
        print('No completed rows.')
        return
    show = pd.DataFrame({
        'Group': table['group'],
        'Experiment': table['experiment'],
        'Macro RMSE ± SE': [_pm(m, s) for m, s in zip(table['macro_rmse'], table['macro_rmse_se'])],
        'Macro MAE ± SE': [_pm(m, s) for m, s in zip(table['macro_mae'], table['macro_mae_se'])],
        'Macro SEP ± SE': [_pm(m, s) for m, s in zip(table['macro_sep'], table['macro_sep_se'])],
        'Macro MAPE %': table['macro_mape'],
        'Pooled R2': table['pooled_r2'],
        'Pooled SEP': table['pooled_sep'],
        'Bias': table['pooled_bias'],
        'RMSE vs Legacy Original %': table['rmse_change_vs_original_pct'],
        'RMSE vs Matched Base %': table['rmse_change_vs_matched_base_pct'],
        'RMSE vs Full %': table['rmse_change_vs_full_pct'],
    })
    print(show.to_string(index=False, formatters={
        'Macro MAPE %': lambda x: _f(x, 3),
        'Pooled R2': lambda x: _f(x),
        'Pooled SEP': lambda x: _f(x),
        'Bias': lambda x: _f(x),
        'RMSE vs Legacy Original %': lambda x: _f(x, 2),
        'RMSE vs Matched Base %': lambda x: _f(x, 2),
        'RMSE vs Full %': lambda x: _f(x, 2),
    }))

    by_name = {r['experiment']: r for _, r in table.iterrows()}
    print('\n[automatic reading]')
    print('- SE after Macro RMSE/MAE/SEP is condition-level SEM across known conditions, not seed-level SE.')
    print('- SEP = standard error of prediction = residual spread after removing mean bias.')
    if 'Full = Slow + Jump + Hamiltonian' in by_name and 'Original OC-NDPLVM (legacy protocol)' in by_name:
        a = float(by_name['Original OC-NDPLVM (legacy protocol)']['macro_rmse'])
        b = float(by_name['Full = Slow + Jump + Hamiltonian']['macro_rmse'])
        print(f'- Full vs legacy Original: RMSE {a:.6f} -> {b:.6f} ({(b/a-1)*100:+.2f}%).')
    if 'Full = Slow + Jump + Hamiltonian' in by_name and 'Original OC-NDPLVM (matched protocol)' in by_name:
        a = float(by_name['Original OC-NDPLVM (matched protocol)']['macro_rmse'])
        b = float(by_name['Full = Slow + Jump + Hamiltonian']['macro_rmse'])
        print(f'- Full vs matched base: RMSE {a:.6f} -> {b:.6f} ({(b/a-1)*100:+.2f}%).')
    for label in ['Original + Slow','Original + Jump','Original + Hamiltonian']:
        if label in by_name and 'Original OC-NDPLVM (matched protocol)' in by_name:
            a = float(by_name['Original OC-NDPLVM (matched protocol)']['macro_rmse'])
            b = float(by_name[label]['macro_rmse'])
            print(f'- {label}: RMSE change vs matched base {(b/a-1)*100:+.2f}%.')
    if 'Full = Slow + Jump + Hamiltonian' in by_name:
        f = float(by_name['Full = Slow + Jump + Hamiltonian']['macro_rmse'])
        for label in ['Full - Slow = Jump + Hamiltonian','Full - Jump = Slow + Hamiltonian',
                      'Full - Hamiltonian = Slow + Jump']:
            if label in by_name:
                b = float(by_name[label]['macro_rmse'])
                print(f'- {label}: removing this module changes RMSE by {(b/f-1)*100:+.2f}% vs Full.')


def main():
    df, pcdf = _collect()
    if df is None:
        print('No result files found.')
        return
    df.to_csv(RESULTS / 'ALL_RESULTS.csv', index=False)
    if pcdf is not None:
        pcdf = pcdf.sort_values(['dataset','model','variant','condition']).reset_index(drop=True)
        pcdf.to_csv(RESULTS / 'ALL_PER_CONDITION_RESULTS.csv', index=False)

    df[(df.model == 'tts_oc_ndplvm') & (df.variant == 'full')].to_csv(RESULTS / 'TABLE_MAIN.csv', index=False)
    df[(df.model == 'tts_oc_ndplvm') & (df.variant.isin(['full','no_slow','no_jump','no_hamiltonian']))].to_csv(
        RESULTS / 'TABLE_ABLATION.csv', index=False)
    mechanism_variants=['full','full_no_slow_gate','full_no_moment','full_no_jump_innovation','full_no_jump_sparsity']
    df[(df.model == 'tts_oc_ndplvm') & (df.variant.isin(mechanism_variants))].to_csv(
        RESULTS / 'TABLE_MECHANISM_ABLATION.csv', index=False)
    complete_variants=['base_reproduction','slow_only','jump_only','hamiltonian_only','slow_jump',
        'no_slow','no_jump','no_hamiltonian','full','full_no_slow_gate','full_no_moment',
        'full_no_jump_innovation','full_no_jump_sparsity']
    df[((df.model == 'tts_oc_ndplvm') & (df.variant.isin(complete_variants))) |
       (df.model == 'legacy_oc_ndplvm')].to_csv(RESULTS / 'TABLE_COMPLETE_ABLATION.csv', index=False)
    df[((df.model == 'tts_oc_ndplvm') & (df.variant.isin(['slow_only','jump_only','hamiltonian_only']))) |
       (df.model == 'legacy_oc_ndplvm')].to_csv(RESULTS / 'TABLE_COMPONENTS.csv', index=False)
    df[(df.suite == 'comparison') | ((df.model == 'tts_oc_ndplvm') & (df.variant == 'full'))].to_csv(
        RESULTS / 'TABLE_COMPARISON.csv', index=False)

    datasets = sorted(str(x) for x in df['dataset'].dropna().unique())
    per_dataset_files = []
    for ds in datasets:
        tab = _final_table(df, ds)
        safe = ''.join(ch if (ch.isalnum() or ch in '-_') else '_' for ch in ds)
        p1 = RESULTS / f'TABLE_{safe}.csv'
        p2 = RESULTS / f'TABLE_{safe}_QUALITY_METRICS.csv'
        tab.to_csv(p1, index=False)
        tab.to_csv(p2, index=False)
        per_dataset_files.extend([p1.name, p2.name])
        _print_table(ds, tab)

    print('\nFinal files:')
    if per_dataset_files:
        print(' - per-dataset tables: ' + ', '.join(per_dataset_files))
    print(' - result/TABLE_COMPONENTS.csv  (Original + one module)')
    print(' - result/TABLE_ABLATION.csv    (Full minus one high-level module)')
    print(' - result/TABLE_MECHANISM_ABLATION.csv (V2 internal mechanisms)')
    print(' - result/TABLE_COMPLETE_ABLATION.csv  (complete decomposition)')
    print(' - result/TABLE_COMPARISON.csv  (comparison models)')
    print(' - result/ALL_PER_CONDITION_RESULTS.csv')


if __name__ == '__main__':
    main()
