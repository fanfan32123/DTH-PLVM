from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, ConcatDataset, WeightedRandomSampler
from sklearn.preprocessing import StandardScaler


@dataclass
class ConditionSeries:
    name: str
    u: np.ndarray
    y: np.ndarray


@dataclass
class DatasetBundle:
    train: Dict[str, ConditionSeries]
    val: Dict[str, ConditionSeries]
    test: Dict[str, ConditionSeries]
    input_dim: int
    target_name: str
    feature_names: list[str]


def _read_split(split_dir: Path, target: str | None = None, features: list[str] | None = None):
    files = sorted(split_dir.glob('*.csv'))
    if not files:
        raise FileNotFoundError(f'No CSV files found in {split_dir}')
    out: Dict[str, ConditionSeries] = {}
    target_name = target
    feature_names = features
    for p in files:
        df = pd.read_csv(p)
        if target_name is None:
            target_name = str(df.columns[-1])
            feature_names = [str(x) for x in df.columns[:-1]]
        expected = list(feature_names) + [target_name]
        got = [str(x) for x in df.columns]
        if got != expected:
            raise ValueError(f'Column mismatch in {p}: expected {expected}, got {got}')
        out[p.stem] = ConditionSeries(
            name=p.stem,
            u=df.iloc[:, :-1].to_numpy(np.float32),
            y=df.iloc[:, -1:].to_numpy(np.float32),
        )
    return out, target_name, feature_names


def load_dataset(root: str | Path, name: str) -> DatasetBundle:
    """Load the fixed multi-known-condition 60/20/20 split.

    Directory layout:
      data/<dataset>/train/state*.csv
      data/<dataset>/val/state*.csv
      data/<dataset>/test/state*.csv

    Each CSV is an independent trajectory.  No concatenation is performed here.
    """
    base = Path(root) / name
    train, target, features = _read_split(base / 'train')
    val, _, _ = _read_split(base / 'val', target, features)
    test, _, _ = _read_split(base / 'test', target, features)
    if set(train) != set(val) or set(train) != set(test):
        raise ValueError(
            f'Condition names must match across train/val/test for {name}: '
            f'{sorted(train)}, {sorted(val)}, {sorted(test)}'
        )
    return DatasetBundle(
        train=train,
        val=val,
        test=test,
        input_dim=len(features),
        target_name=str(target),
        feature_names=list(features),
    )


class ScalerPack:
    def __init__(self):
        self.x = StandardScaler()
        self.y = StandardScaler()

    def fit_conditions(self, conditions: Dict[str, ConditionSeries]):
        x = np.concatenate([s.u for s in conditions.values()], axis=0)
        y = np.concatenate([s.y for s in conditions.values()], axis=0)
        self.x.fit(x)
        self.y.fit(y)
        return self

    def tx(self, x):
        return self.x.transform(x).astype(np.float32)

    def ty(self, y):
        return self.y.transform(y).astype(np.float32)

    def iy(self, y):
        arr = np.asarray(y)
        shape = arr.shape
        return self.y.inverse_transform(arr.reshape(-1, 1)).reshape(shape)

    def transform_conditions(self, conditions: Dict[str, ConditionSeries]):
        return {
            k: ConditionSeries(k, self.tx(v.u), self.ty(v.y))
            for k, v in conditions.items()
        }


class WindowDataset(Dataset):
    """Sliding windows from exactly one trajectory.

    Constructing one WindowDataset per condition guarantees that no window can
    cross a condition boundary or a train/validation/test boundary.
    """
    def __init__(self, u, y, history: int, horizon: int = 1, stride: int = 1):
        self.u = np.asarray(u, np.float32)
        self.y = np.asarray(y, np.float32)
        self.T = int(history)
        self.H = int(horizon)
        n = len(self.u) - self.T - self.H + 1
        self.starts = np.arange(0, max(0, n), stride, dtype=np.int64)

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        s = int(self.starts[i])
        t = s + self.T
        e = t + self.H
        return (
            torch.from_numpy(self.u[s:t]),
            torch.from_numpy(self.y[s:t]),
            torch.from_numpy(self.u[t:e]),
            torch.from_numpy(self.y[t:e]),
        )


def make_window_datasets(
    conditions: Dict[str, ConditionSeries],
    history: int,
    horizon: int = 1,
    max_windows_per_condition: int = 0,
):
    out = {}
    for name, s in conditions.items():
        ds = WindowDataset(s.u, s.y, history, horizon)
        if max_windows_per_condition > 0 and len(ds) > max_windows_per_condition:
            # Deterministic prefix subset is used only by smoke/debug runs.
            ds = torch.utils.data.Subset(ds, range(max_windows_per_condition))
        out[name] = ds
    return out


def make_balanced_concat_sampler(datasets: Dict[str, Dataset]):
    """Condition-balanced sampling for unequal trajectory lengths.

    Every condition receives the same expected probability mass per epoch.
    Sampling is with replacement; the total number of draws equals the total
    number of available windows across conditions.
    """
    names = list(datasets)
    ds_list = [datasets[n] for n in names]
    if any(len(ds) == 0 for ds in ds_list):
        empty = [n for n, ds in zip(names, ds_list) if len(ds) == 0]
        raise ValueError(f'Not enough samples for history/horizon in conditions: {empty}')
    concat = ConcatDataset(ds_list)
    weights = []
    for ds in ds_list:
        weights.extend([1.0 / len(ds)] * len(ds))
    sampler = WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(weights),
        replacement=True,
    )
    return concat, sampler


def completed_window(u, y, end_idx_inclusive: int, history: int, horizon: int = 1):
    """Most recent fully observed H-step window ending at end_idx_inclusive."""
    fut_end = end_idx_inclusive + 1
    fut_start = fut_end - horizon
    past_start = fut_start - history
    if past_start < 0:
        return None
    return (
        u[past_start:fut_start],
        y[past_start:fut_start],
        u[fut_start:fut_end],
        y[fut_start:fut_end],
    )
