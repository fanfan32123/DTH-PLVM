# Data

The CSVs are **not** redistributed. Recreate them with `experiments/prepare_teacher_datasets.py`
(needs the original plant archives) or place existing files as below.

```
data/CO2ABS/{train,val,test}/state1.csv
data/CO2COMP/{train,val,test}/state{1,2,3,4}.csv
data/HLT4/{train,val,test}/mode{1,2,3,4}.csv
data/REFORMER/{train,val,test}/state1.csv
```

Each CSV carries a header row. **The last column is the quality variable, every preceding column is
a process feature** (`src/data.py` enforces this and requires identical headers and identical regime
name sets across train/val/test). The file stem is the regime/condition name.

`dataset_info.json` per dataset records column tags, shapes and the split rule. `README_REGIME_BALANCED_SPLIT.txt`
defines the process-only jump score and the boundary adjustment rule. `REGIME_BALANCED_SPLIT_MANIFEST.csv`
gives the realized per-regime split ratios and q95 jump-episode counts, `JUMP_THRESHOLDS_TRAIN_ONLY.csv`
the train-only thresholds, and `SHA256_SPLIT_CSVS.txt` lets you verify you hold the exact CSVs used
in the paper. `TEACHER_DATASET_MANIFEST.csv` summarises the four datasets ("teacher" = the colleague
who contributed the datasets, not teacher-student learning).

`legacy_data/` and `data_raw/` from the original working tree are intentionally excluded.
