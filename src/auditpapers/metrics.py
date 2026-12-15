"""Forecast metrics.

These functions are the only place a metric is computed. They take arrays or
a saved prediction table, never a training log. ``formula_ref`` returns the
qualified name and source hash stored next to every metric row, so a number
can be traced to the exact formula that produced it.
"""

from __future__ import annotations

import inspect
import math
from decimal import Decimal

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


def _mean(values: np.ndarray) -> float:
    """Sum binary64 contributions in logical row order for replay of saved evidence."""
    terms = values.ravel(order="C")
    if not np.isfinite(terms).all():
        raise FloatingPointError("metric contribution exceeds the binary64 range")
    try:
        return math.fsum(terms) / terms.size
    except OverflowError:
        shift = (int(terms.size) - 1).bit_length()
        return math.fsum(np.ldexp(terms, -shift)) * ((2**shift) / terms.size)


def mse(y_true, y_pred) -> float:
    """Mean squared error over every element."""
    y_true, y_pred = _check(y_true, y_pred)
    with np.errstate(over="raise"):
        return _mean((y_true - y_pred) ** 2)


def mae(y_true, y_pred) -> float:
    """Mean absolute error over every element."""
    y_true, y_pred = _check(y_true, y_pred)
    with np.errstate(over="raise"):
        return _mean(np.abs(y_true - y_pred))


def rmse(y_true, y_pred) -> float:
    """Root mean squared error."""
    return float(np.sqrt(mse(y_true, y_pred)))


def smape(y_true, y_pred) -> float:
    """Symmetric MAPE in percent. Elements where both values are zero contribute zero."""
    y_true, y_pred = _check(y_true, y_pred)
    scale = np.maximum(np.abs(y_true), np.abs(y_pred))
    scale = np.where(scale == 0, 1.0, scale)
    actual, forecast = y_true / scale, y_pred / scale
    denominator = np.abs(actual) + np.abs(forecast)
    return 100.0 * _mean(2.0 * np.abs(actual - forecast) / np.where(denominator == 0, 1., denominator))


def mase(y_true, y_pred, insample, period: int = 1) -> float:
    """Mean absolute scaled error: MAE divided by the in-sample seasonal-naive MAE."""
    y_true, y_pred = _check(y_true, y_pred)
    insample = np.asarray(insample, dtype=np.float64)
    if not isinstance(period, (int, np.integer)) or period < 1 or not np.isfinite(insample).all():
        raise ValueError("MASE requires finite training data and a positive integer period")
    if len(insample) <= period:
        raise ValueError("in-sample series shorter than the seasonal period")
    scale = mae(insample[period:], insample[:-period])
    if scale == 0:
        raise ValueError("in-sample naive error is zero; MASE is undefined")
    return mae(y_true, y_pred) / scale


METRICS = {"mse": mse, "mae": mae, "rmse": rmse, "smape": smape}


def formula_ref(name: str) -> tuple[str, str]:
    """(qualified name, sha256 of the function source) for a metric."""
    function = METRICS[name]
    dependencies = (_check, _mean, mse, function) if name == "rmse" else (_check, _mean, function)
    source = "\n".join(inspect.getsource(item) for item in dependencies)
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
            "n_obs": len(frame),
            "formula_ref": reference,
            "formula_sha256": digest,
        }
    return out


def within_tolerance(obtained: float, published: float, tolerance: dict) -> bool:
    """Compare the reported binary64 value to the protocol's inclusive decimal bounds."""
    target = Decimal(str(published))
    limit = Decimal(str(tolerance["value"]))
    if tolerance["kind"] == "relative":
        limit *= abs(target)
    return abs(Decimal(str(obtained)) - target) <= limit


def tolerance_bounds(published: float, tolerance: dict) -> tuple[Decimal, Decimal]:
    """The inclusive decimal interval that `within_tolerance` accepts."""
    target = Decimal(str(published))
    limit = Decimal(str(tolerance["value"]))
    if tolerance["kind"] == "relative":
        limit *= abs(target)
    return target - limit, target + limit


def describe_tolerance(published: float, tolerance: dict) -> str:
    """Human-readable tolerance with the interval it accepts, e.g. '±4% (0.36 to 0.39)'."""
    low, high = tolerance_bounds(published, tolerance)
    if tolerance["kind"] == "relative":
        size = f"±{(Decimal(str(tolerance['value'])) * 100).normalize():f}%"
    else:
        size = f"±{tolerance['value']}"
    return f"{size} ({low.normalize():f} to {high.normalize():f})"


def origin_losses(frame: pd.DataFrame, loss: str = "squared_error") -> pd.Series:
    """One loss per forecast origin (mean over horizon steps and channels), ordered by origin."""
    actual, forecast = _check(frame["y_true"], frame["y_pred"])
    error = actual - forecast
    if loss == "squared_error":
        values = error ** 2
    elif loss == "absolute_error":
        values = np.abs(error)
    else:
        raise ValueError(f"unknown loss: {loss}")
    return pd.Series(values).groupby(frame["t0"].to_numpy()).mean().sort_index()


BREAKDOWNS = ("step", "channel", "period")
PERIODS = 3


def error_breakdown(frame: pd.DataFrame, by: str, loss: str = "squared_error") -> pd.Series:
    """Where the error lies: the mean loss of each forecast step, each channel, or each period.

    ``period``: the forecast origins in order, cut in three parts (the earlier ones take the
    origins left over); the index is 1, 2, 3. Fewer than three origins cannot be cut.
    """
    if by not in BREAKDOWNS:
        raise ValueError(f"unknown breakdown: {by}")
    column = "t0" if by == "period" else by
    if column not in frame.columns:
        raise ValueError(f"the prediction table has no column '{column}': the error cannot be read by {by}")
    actual, forecast = _check(frame["y_true"], frame["y_pred"])
    error = actual - forecast
    if loss == "squared_error":
        values = error ** 2
    elif loss == "absolute_error":
        values = np.abs(error)
    else:
        raise ValueError(f"unknown loss: {loss}")
    keys = frame[column].to_numpy()
    if by == "period":
        origins = np.unique(keys)
        if len(origins) < PERIODS:
            raise ValueError(f"{len(origins)} forecast origin(s): fewer than the three a period needs")
        part = np.empty(len(origins), dtype=np.int64)
        for number, chunk in enumerate(np.array_split(np.arange(len(origins)), PERIODS), start=1):
            part[chunk] = number
        keys = part[np.searchsorted(origins, keys)]
    return pd.Series(values).groupby(keys).mean().sort_index()
