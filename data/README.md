# Data

The CSVs are **not** redistributed. Recreate them with `experiments/prepare_teacher_datasets.py`
(needs the original plant archives) or place existing files as below.

```
data/CO2ABS/{train,val,test}/state1.csv
data/CO2COMP/{train,val,test}/state{1,2,3,4}.csv
data/HLT4/{train,val,test}/state{1,2}.csv   # HLT two-regime subset (CLI compatibility id: HLT4)
data/REFORMER/{train,val,test}/state1.csv
```

Each CSV carries a header row. **The last column is the quality variable, every preceding column is
a process feature** (`src/data.py` enforces this and requires identical headers and identical regime
name sets across train/val/test). The file stem is the regime/condition name.

`<DATASET>/dataset_info.json` records the column tags, shapes, quality-target rule and split strategy
for that dataset. `README_REGIME_BALANCED_SPLIT.txt` defines the process-only jump score, the
train-prefix q95 threshold and the boundary adjustment rule.

`experiments/prepare_teacher_datasets.py` also writes the derived split manifests
(`REGIME_BALANCED_SPLIT_MANIFEST.csv`, `TEACHER_DATASET_MANIFEST.csv`,
`JUMP_THRESHOLDS_TRAIN_ONLY.csv`, `SHA256_SPLIT_CSVS.txt`) when it runs; they record the realized
splits and are regenerated rather than shipped.

`legacy_data/` and `data_raw/` from the original working tree are intentionally excluded.
