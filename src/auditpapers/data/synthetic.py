"""Synthetic hourly series with the shape of ETTh1.

Used for smoke tests and for demonstrating the full cycle where the real
dataset is not available. A run on synthetic data can prove the *system*
works. It says nothing about reproducing the paper.

This file judges nothing; each caller does. The pilot and an agents' execution record a
deviation (pilot.py, agentrun.py), which makes the pilot's outcome inconclusive, and a
conclusion grades a claim that rests on data that is not real as refuted (conclusions.py).
"""

from __future__ import annotations

import numpy as np

from .ett import ETT_COLUMNS


def make_series(n_rows: int = 2400, n_channels: int = len(ETT_COLUMNS), seed: int = 0) -> np.ndarray:
    """A float64 array ``[n_rows, n_channels]`` of hourly values.

    Each channel is a level of ``10 + 3 * channel``, a daily sine (period 24 rows, amplitude
    ``1 + 0.3 * channel``), a weekly sine (period 168, amplitude 0.6), a linear trend of
    ``0.0015 * (channel - n_channels / 2)`` per row and AR(1) noise (coefficient 0.8, shocks of
    standard deviation 0.35). The two phases and the shocks are drawn from ``seed``: the same
    arguments give the same bytes, and callers pin those bytes (the pilot and the agents'
    execution record their sha256 as the dataset's; gridrun compares it with the manifest's).
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_rows, dtype=np.float64)
    out = np.empty((n_rows, n_channels))
    for channel in range(n_channels):
        daily = (1.0 + 0.3 * channel) * np.sin(2 * np.pi * t / 24 + rng.uniform(0, 2 * np.pi))
        weekly = 0.6 * np.sin(2 * np.pi * t / 168 + rng.uniform(0, 2 * np.pi))
        trend = 0.0015 * (channel - n_channels / 2) * t
        noise = np.zeros(n_rows)
        shocks = rng.normal(0, 0.35, n_rows)
        for i in range(1, n_rows):  # AR(1) noise
            noise[i] = 0.8 * noise[i - 1] + shocks[i]
        out[:, channel] = 10 + 3 * channel + daily + weekly + trend + noise
    return out
