"""Build the long-format prediction table saved for every run."""

from __future__ import annotations

import numpy as np
import pandas as pd

# The types of the columns of a prediction table read back from CSV, where nothing records
# them: a channel such as "07" stays text and every value keeps its float64 bits. The other
# columns (window_id, t0, step) are read as integers by inference.
CSV_TYPES = {"run_id": str, "model": str, "channel": str, "y_true": "float64", "y_pred": "float64"}


def predictions_frame(
    run_id: str, model: str, origins: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, channels: list[str]
) -> pd.DataFrame:
    """One row per (forecast origin, horizon step, channel)."""
    origins = np.asarray(origins)
    if origins.ndim != 1 or not np.issubdtype(origins.dtype, np.integer):
        raise ValueError("forecast origins must be integer row indices")
    n, horizon, n_channels = y_true.shape
    if y_pred.shape != y_true.shape or len(origins) != n or len(channels) != n_channels:
        raise ValueError("inconsistent shapes for the prediction table")
    # Rows follow reshape(-1) on (window, step, channel): window_id and t0 repeat per step * channel,
    # step repeats per channel and tiles per window, channel tiles per window * step.
    return pd.DataFrame(
        {
            "run_id": run_id,
            "model": model,
            "window_id": np.repeat(np.arange(n, dtype=np.int64), horizon * n_channels),
            "t0": np.repeat(np.asarray(origins, dtype=np.int64), horizon * n_channels),
            "step": np.tile(np.repeat(np.arange(1, horizon + 1, dtype=np.int64), n_channels), n),
            "channel": np.tile(np.asarray(channels, dtype=object), n * horizon),
            "y_true": y_true.reshape(-1).astype(np.float64),
            "y_pred": y_pred.reshape(-1).astype(np.float64),
        }
    )
