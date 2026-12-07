from __future__ import annotations
import math
import numpy as np


def _finite_1d(x, name: str):
    a = np.asarray(x, dtype=float).reshape(-1)
    if a.size == 0:
        raise ValueError(f'{name} is empty')
    if not np.isfinite(a).all():
        bad = np.flatnonzero(~np.isfinite(a))[:5]
        raise FloatingPointError(f'non-finite values in {name} at indices {bad.tolist()}')
    return a


def regression_metrics(y_true, y_pred):
    """Quality-prediction metrics in the original target units.

    SEP is the standard error of prediction used in chemometrics/soft-sensing:
        SEP = sqrt(sum((e_i - bias)^2)/(n-1)),  e_i = y_pred_i - y_true_i.
    It measures residual spread after removing systematic bias.
    """
    y_true = _finite_1d(y_true, 'y_true')
    y_pred = _finite_1d(y_pred, 'y_pred')
    if y_true.shape != y_pred.shape:
        raise ValueError(f'y_true/y_pred shape mismatch: {y_true.shape} vs {y_pred.shape}')

    err = y_pred - y_true
    n = int(err.size)
    bias = float(np.mean(err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    denom = np.where(np.abs(y_true) > 1e-8, np.abs(y_true), np.mean(np.abs(y_true)) + 1e-8)
    mape = float(np.mean(np.abs(err) / denom) * 100.0)
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / (ss_tot + 1e-12)
    sep = float(np.sqrt(np.sum((err - bias) ** 2) / max(n - 1, 1)))
    # SE of the mean prediction error (bias), useful as an additional uncertainty descriptor.
    bias_se = float(sep / math.sqrt(max(n, 1)))
    return {
        'rmse': rmse,
        'mae': mae,
        'mape': mape,
        'r2': r2,
        'sep': sep,
        'bias': bias,
        'bias_se': bias_se,
    }


def standard_error(values):
    """Sample standard error of a macro metric across independent conditions."""
    a = np.asarray(values, dtype=float).reshape(-1)
    a = a[np.isfinite(a)]
    if a.size <= 1:
        return 0.0
    return float(np.std(a, ddof=1) / np.sqrt(a.size))


def horizon_metrics(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.ndim == 1:
        y_true = y_true[:, None]
    if y_pred.ndim == 1:
        y_pred = y_pred[:, None]
    out = {}
    for h in range(y_true.shape[1]):
        m = regression_metrics(y_true[:, h], y_pred[:, h])
        for k, v in m.items():
            out[f'{k}@{h+1}'] = v
    return out
