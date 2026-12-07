#!/usr/bin/env python
from __future__ import annotations

"""Prepare the four teacher-provided industrial datasets for the existing H=1 pipeline.

The original uploaded ZIP files are stored unchanged under data_raw/teacher_uploads/.
This script converts their numeric matrices into the same per-condition chronological
60/20/20 CSV layout already used by HLT/PD:

    data/<DATASET>/train/<condition>.csv
    data/<DATASET>/val/<condition>.csv
    data/<DATASET>/test/<condition>.csv

No random shuffling is performed.  Scalers are still fit by run_experiment.py on the
training split only, exactly as for the existing datasets.
"""

import argparse
import io
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data_raw' / 'teacher_uploads'
DATA = ROOT / 'data'

DATASET_CODES = ('REFORMER', 'HLT4', 'CO2ABS', 'CO2COMP')

REFORMER_FEATURES = [
    'FR03001.PV','FR03002.PV','PC03002.PV','PC03007.PV','TI03001.PV','TI03009.PV',
    'TR03012.PV','TI03013.PV','TI03014.PV','TR03015.PV','TR03016.PV','TR03017.PV','TR03020.PV',
]
CO2COMP_FEATURES = [
    'FI3024','PDI3012','PIC3030','TI3037','TI3038','TI4043','PI4043',
    'FIC3004','FI4040','PI4040','TI4040','TI4042','PI4042',
]


def _member(zf: zipfile.ZipFile, suffix: str) -> str:
    hits = [n for n in zf.namelist() if n.lower().endswith(suffix.lower())]
    if len(hits) != 1:
        raise RuntimeError(f'Expected one ZIP member ending with {suffix!r}, got {hits}')
    return hits[0]


def _load_mat_from_zip(zip_path: Path, suffix: str, key: str) -> np.ndarray:
    with zipfile.ZipFile(zip_path) as zf:
        name = _member(zf, suffix)
        with zf.open(name) as f:
            blob = f.read()
    mat = loadmat(io.BytesIO(blob))
    if key not in mat:
        raise KeyError(f'{key!r} not found in {zip_path.name}:{suffix}; keys={list(mat)}')
    arr = np.asarray(mat[key], dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 20:
        raise ValueError(f'Unexpected matrix shape for {key}: {arr.shape}')
    if not np.isfinite(arr).all():
        raise FloatingPointError(f'Non-finite values found in {zip_path.name}:{key}')
    return arr


def _chronological_split(arr: np.ndarray):
    n = len(arr)
    n_train = int(np.floor(0.60 * n))
    n_val = int(np.floor(0.20 * n))
    if min(n_train, n_val, n - n_train - n_val) <= 8:
        raise ValueError(f'Trajectory too short for 60/20/20 split: n={n}')
    return arr[:n_train], arr[n_train:n_train+n_val], arr[n_train+n_val:]


def _write_dataset(code: str, conditions: dict[str, np.ndarray], columns: list[str], meta: dict, force: bool):
    out = DATA / code
    if out.exists() and force:
        shutil.rmtree(out)
    if out.exists() and all((out / s).exists() for s in ('train','val','test')):
        print(f'[skip] {code}: already prepared at {out}')
        return None
    for s in ('train','val','test'):
        (out / s).mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    for cname, arr in conditions.items():
        if arr.shape[1] != len(columns):
            raise ValueError(f'{code}/{cname}: {arr.shape[1]} columns != {len(columns)} names')
        tr, va, te = _chronological_split(arr)
        for split, x in [('train',tr),('val',va),('test',te)]:
            df = pd.DataFrame(x, columns=columns)
            p = out / split / f'{cname}.csv'
            df.to_csv(p, index=False, float_format='%.9g')
            manifest_rows.append({
                'dataset':code,'condition':cname,'split':split,'rows':len(x),
                'input_dim':len(columns)-1,'target':columns[-1],
            })
    meta = dict(meta)
    meta.update({
        'dataset_code': code,
        'protocol': 'per-condition chronological 60/20/20; no random shuffling; no condition crossing',
        'input_dim': len(columns)-1,
        'target_column_in_prepared_csv': columns[-1],
        'columns': columns,
        'conditions': {k:int(len(v)) for k,v in conditions.items()},
    })
    (out / 'dataset_info.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[ok] prepared {code}: conditions={len(conditions)} rows={sum(len(v) for v in conditions.values())} input_dim={len(columns)-1}')
    return manifest_rows


def build_reformer(force=False):
    zp = RAW / '一段炉.zip'
    arr = _load_mat_from_zip(zp, 'Unit03_1_5_select_3.mat', 'Unit03_1_5_select_3')
    # Source note says the last column is the quality variable.  The accompanying
    # documentation identifies it as AR03001.PV oxygen content.
    cols = REFORMER_FEATURES + ['AR03001.PV']
    return _write_dataset('REFORMER', {'state1':arr}, cols, {
        'display_name':'一段炉 / Primary Reformer',
        'source_zip':zp.name,
        'source_matrix':'Unit03_1_5_select_3',
        'source_shape':list(arr.shape),
        'target_rule':'teacher source: last column is quality variable; documentation: AR03001.PV oxygen content',
        'note':'13 process variables + 1 oxygen-content quality variable.',
    }, force)


def build_hlt4(force=False):
    zp = RAW / '高低变单元.zip'
    with zipfile.ZipFile(zp) as zf:
        name = _member(zf, 'HLTData4modes.mat')
        mat = loadmat(io.BytesIO(zf.read(name)))
    conditions = {f'mode{i}':np.asarray(mat[f'dA{i}'], dtype=np.float64) for i in range(1,5)}
    for k,a in conditions.items():
        if a.shape[1] != 27 or not np.isfinite(a).all():
            raise ValueError(f'HLT4/{k}: expected finite [N,27], got {a.shape}')
    # Teacher marker file explicitly states the 12th column (1-based) is quality.
    # Move that column to the end so the existing loader can keep its unchanged
    # convention: features first, target last.
    out_conditions = {}
    for k,a in conditions.items():
        y = a[:, 11:12]
        x = np.concatenate([a[:, :11], a[:, 12:]], axis=1)
        out_conditions[k] = np.concatenate([x,y], axis=1)
    cols = [f'x{i:02d}' for i in range(1,27)] + ['residual_CO_quality']
    return _write_dataset('HLT4', out_conditions, cols, {
        'display_name':'高低变单元 / High-Low Transformer (4 modes)',
        'source_zip':zp.name,
        'source_matrix':'HLTData4modes.mat: dA1,dA2,dA3,dA4',
        'source_shapes':{k:list(v.shape) for k,v in conditions.items()},
        'target_rule':'teacher marker: 12th column (1-based) is the quality variable',
        'note':'dA is exactly the concatenation of dA1..dA4 and is intentionally not used as an extra condition.',
    }, force)


def build_co2abs(force=False):
    zp = RAW / 'CO2吸收塔.zip'
    arr = _load_mat_from_zip(zp, 'CO2_Absorption_pv_simulation_data_1.mat', 'CO2_Absorption_pv_simulation_data_1')
    cols = [f'x{i:02d}' for i in range(1,12)] + ['quality_last_column']
    return _write_dataset('CO2ABS', {'state1':arr}, cols, {
        'display_name':'CO2吸收塔 / CO2 Absorption Column',
        'source_zip':zp.name,
        'source_matrix':'CO2_Absorption_pv_simulation_data_1',
        'source_shape':list(arr.shape),
        'target_rule':'teacher source marker: last column is the quality variable',
        'note':'11 process variables + 1 quality variable.  Source material does not explicitly name the last-column tag.',
    }, force)


def build_co2comp(force=False):
    zp = RAW / '二氧化碳四段压缩装置-氧气含量数据.zip'
    conditions = {}
    for i in range(1,5):
        conditions[f'state{i}'] = _load_mat_from_zip(zp, f'State{i}.mat', f'state{i}')
        if conditions[f'state{i}'].shape[1] != 14:
            raise ValueError(f'CO2COMP/state{i}: expected 14 numeric columns')
    cols = CO2COMP_FEATURES + ['AI3012']
    return _write_dataset('CO2COMP', conditions, cols, {
        'display_name':'二氧化碳四段压缩装置-氧气含量',
        'source_zip':zp.name,
        'source_matrix':'State1.mat..State4.mat',
        'source_shapes':{k:list(v.shape) for k,v in conditions.items()},
        'target_rule':'source 数据说明.md: first 13 tags are auxiliary variables; AI3012 is the quality variable',
        'sampling':'1 minute in source description',
        'continuity_note':'source notes that some corrected periods may be discontinuous and state3/state4 are not continuous; states are kept as independent trajectories and windows never cross state boundaries.',
        'timestamp_note':'source CSV files include timestamps; the MAT files contain the same 14 numeric channels without timestamp. Model inputs use numeric process channels only.',
    }, force)


BUILDERS = {'REFORMER':build_reformer, 'HLT4':build_hlt4, 'CO2ABS':build_co2abs, 'CO2COMP':build_co2comp}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', default=','.join(DATASET_CODES), help='comma-separated dataset codes')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    selected = [x.strip().upper() for x in args.datasets.split(',') if x.strip()]
    bad = [x for x in selected if x not in BUILDERS]
    if bad:
        raise SystemExit(f'Unknown datasets {bad}; choices={list(BUILDERS)}')
    all_rows = []
    for code in selected:
        # Prepared teacher datasets are shipped with the runnable package.
        # Do not touch the original teacher-upload ZIPs unless an actual rebuild
        # is requested.  Previously each builder opened its raw ZIP before
        # _write_dataset() had a chance to notice that data/<CODE> was already
        # complete, which made a ready-to-run package fail when data_raw was not
        # distributed.
        base = DATA / code
        prepared = (base / 'dataset_info.json').exists() and all(
            (base / split).is_dir() and any((base / split).glob('*.csv'))
            for split in ('train', 'val', 'test')
        )
        if prepared and not args.force:
            print(f'[skip] {code}: prepared CSV splits already exist at {base}; raw teacher ZIP not required')
            continue
        rows = BUILDERS[code](args.force)
        if rows:
            all_rows.extend(rows)
    # Rebuild a central manifest from all prepared teacher datasets.
    rows = []
    for code in DATASET_CODES:
        base = DATA / code
        if not base.exists():
            continue
        info = json.loads((base/'dataset_info.json').read_text(encoding='utf-8'))
        for split in ('train','val','test'):
            for p in sorted((base/split).glob('*.csv')):
                n = sum(1 for _ in p.open('r', encoding='utf-8')) - 1
                rows.append({
                    'dataset':code,'display_name':info.get('display_name',code),
                    'condition':p.stem,'split':split,'rows':n,
                    'input_dim':info['input_dim'],'target':info['target_column_in_prepared_csv'],
                })
    if rows:
        pd.DataFrame(rows).to_csv(DATA/'TEACHER_DATASET_MANIFEST.csv', index=False)
        print(f'[ok] wrote {DATA/"TEACHER_DATASET_MANIFEST.csv"}')

if __name__ == '__main__':
    main()
