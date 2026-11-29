"""Forecast metrics.

These functions are the only place a metric is computed. They take arrays or
a saved prediction table, never a training log. ``formula_ref`` returns the
qualified name and source hash stored next to every metric row, so a number
can be traced to the exact formula that produced it.
"""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd

from .hashing import sha256_text_normalized


def _check(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} vs {y_pred.shape}")
    if y_true.size == 0:
        raise ValueError("empty input")
    if not (np.isfinite(y_true).all() and np.isfinite(y_pred).all()):
        raise ValueError("NaN or infinity in input")
    return y_true, y_pred


def mse(y_true, y_pred) -> float:
    """Mean squared error over every element."""
    y_true, y_pred = _check(y_true, y_pred)
    return float(np.mean((y_true - y_pred) ** 2))


def mae(y_true, y_pred) -> float:
    """Mean absolute error over every element."""
    y_true, y_pred = _check(y_true, y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred) -> float:
    """Root mean squared error."""
    return float(np.sqrt(mse(y_true, y_pred)))


def smape(y_true, y_pred) -> float:
    """Symmetric MAPE in percent. Elements where both values are zero contribute zero."""
    y_true, y_pred = _check(y_true, y_pred)
    denominator = np.abs(y_true) + np.abs(y_pred)
    ratio = np.where(denominator == 0, 0.0, 2.0 * np.abs(y_true - y_pred) / np.where(denominator == 0, 1.0, denominator))
    return float(100.0 * np.mean(ratio))


def mase(y_true, y_pred, insample, period: int = 1) -> float:
    """Mean absolute scaled error: MAE divided by the in-sample seasonal-naive MAE."""
    y_true, y_pred = _check(y_true, y_pred)
    insample = np.asarray(insample, dtype=np.float64)
    if len(insample) <= period:
        raise ValueError("in-sample series shorter than the seasonal period")
    scale = float(np.mean(np.abs(insample[period:] - insample[:-period])))
    if scale == 0:
        raise ValueError("in-sample naive error is zero; MASE is undefined")
    return float(np.mean(np.abs(y_true - y_pred)) / scale)


METRICS = {"mse": mse, "mae": mae, "rmse": rmse, "smape": smape}


def formula_ref(name: str) -> tuple[str, str]:
    """(qualified name, sha256 of the function source) for a metric."""
    function = METRICS[name]
    source = inspect.getsource(function)
    return f"{function.__module__}.{function.__qualname__}", sha256_text_normalized(source)


def from_predictions(frame: pd.DataFrame, names=("mse", "mae")) -> dict[str, dict]:
    """Recompute metrics from a saved prediction table."""
    y_true = frame["y_true"].to_numpy()
    y_pred = frame["y_pred"].to_numpy()
    out = {}
    for name in names:
        reference, digest = formula_ref(name)
        out[name] = {
            "value": METRICS[name](y_true, y_pred),
            "n_obs": int(len(frame)),
            "formula_ref": reference,
            "formula_sha256": digest,
        }
    return out


def origin_losses(frame: pd.DataFrame, loss: str = "squared_error") -> pd.Series:
    """One loss per forecast origin (mean over horizon steps and channels), ordered by origin."""
    error = frame["y_true"].to_numpy() - frame["y_pred"].to_numpy()
    if loss == "squared_error":
        values = error ** 2
    elif loss == "absolute_error":
        values = np.abs(error)
    else:
        raise ValueError(f"unknown loss: {loss}")
    return pd.Series(values).groupby(frame["t0"].to_numpy()).mean().sort_index()
