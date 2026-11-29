"""Naive baselines. No parameters, fully deterministic."""

from __future__ import annotations

import numpy as np


def repeat_last(inputs: np.ndarray, horizon: int) -> np.ndarray:
    """Repeat the last observed value across the horizon ("Repeat" in the LTSF literature)."""
    return np.repeat(inputs[:, -1:, :], horizon, axis=1)


def seasonal_naive(inputs: np.ndarray, horizon: int, period: int = 24) -> np.ndarray:
    """Repeat the last full season."""
    lookback = inputs.shape[1]
    if lookback < period:
        raise ValueError("lookback shorter than the seasonal period")
    index = lookback - period + (np.arange(horizon) % period)
    return inputs[:, index, :]
