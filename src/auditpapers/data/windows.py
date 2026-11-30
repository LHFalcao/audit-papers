"""Temporal split, train-only scaling and sliding windows.

Index convention: a forecast origin ``t`` means inputs are rows ``[t - L, t)``
and targets are rows ``[t, t + H)``. A split lists, per segment, the half-open
range of rows that may be used as *targets*. Inputs of the validation and test
segments may reach back into earlier rows: that is past data, not leakage.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Split:
    train: tuple[int, int]
    val: tuple[int, int]
    test: tuple[int, int]

    def to_dict(self) -> dict:
        return {"train": list(self.train), "val": list(self.val), "test": list(self.test)}

    @classmethod
    def from_dict(cls, data: dict) -> "Split":
        return cls(tuple(data["train"]), tuple(data["val"]), tuple(data["test"]))


def proportional_split(n_rows: int, ratios: tuple[float, float, float] = (0.6, 0.2, 0.2)) -> Split:
    a = int(n_rows * ratios[0])
    b = int(n_rows * (ratios[0] + ratios[1]))
    return Split((0, a), (a, b), (b, n_rows))


@dataclass(frozen=True)
class StandardScaler:
    mean: np.ndarray
    std: np.ndarray
    fit_range: tuple[int, int]

    @classmethod
    def fit(cls, values: np.ndarray, fit_range: tuple[int, int]) -> "StandardScaler":
        # Same memory layout whatever the caller passed: the sums below depend on it bit for bit.
        segment = np.ascontiguousarray(values[fit_range[0]:fit_range[1]], dtype=np.float64)
        mean = segment.mean(axis=0)
        std = segment.std(axis=0)  # population std, as in the usual StandardScaler
        std = np.where(std == 0, 1.0, std)
        return cls(mean, std, (int(fit_range[0]), int(fit_range[1])))

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / self.std

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist(), "fit_range": list(self.fit_range)}


LEAK_VARIANTS = ("scaler_full", "future_input", "split_overlap")


@dataclass
class Prepared:
    """A dataset ready for windowing. ``input_offset`` is 0 for a causal pipeline."""

    scaled: np.ndarray
    scaler: StandardScaler
    split: Split
    lookback: int
    horizon: int
    input_offset: int = 0
    leak_variant: str | None = None

    def origins(self, segment: str) -> np.ndarray:
        start, end = getattr(self.split, segment)
        first = start + self.lookback if segment == "train" else max(start, self.lookback)
        last = end - self.horizon
        if last < first:
            return np.empty(0, dtype=np.int64)
        return np.arange(first, last + 1, dtype=np.int64)

    def inputs(self, origins: np.ndarray) -> np.ndarray:
        offsets = np.arange(-self.lookback, 0) + self.input_offset
        return self.scaled[np.asarray(origins)[:, None] + offsets[None, :]]

    def targets(self, origins: np.ndarray) -> np.ndarray:
        return self.scaled[np.asarray(origins)[:, None] + np.arange(self.horizon)[None, :]]


def prepare(
    values: np.ndarray, split: Split, lookback: int, horizon: int, *, leak: str | None = None
) -> Prepared:
    """Scale with train-only statistics and expose causal windows.

    ``leak`` plants a known temporal leak, used only to prove the detector works:
      scaler_full   - scaler fitted on the whole series (uses validation and test rows)
      future_input  - input windows shifted forward, overlapping the target block
      split_overlap - test targets moved back so they overlap the training targets
    """
    if leak is not None and leak not in LEAK_VARIANTS:
        raise ValueError(f"unknown leak variant: {leak}")
    values = np.ascontiguousarray(values, dtype=np.float64)
    fit_range = (0, len(values)) if leak == "scaler_full" else split.train
    scaler = StandardScaler.fit(values, fit_range)
    offset = 4 if leak == "future_input" else 0
    if leak == "split_overlap":
        length = split.test[1] - split.test[0]
        start = max(lookback, split.train[1] - length // 2)
        split = Split(split.train, split.val, (start, start + length))
    return Prepared(scaler.transform(values), scaler, split, lookback, horizon, offset, leak)
