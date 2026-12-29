"""Temporal-leakage detector.

The checks look at evidence and behaviour, not at what a run says about
itself:

  split           target ranges are ordered in time and do not overlap
  scaler          the scaling statistics equal the ones recomputed from the
                  training rows only
  future          perturbing rows at or after a forecast origin must not change
                  that origin's inputs (a behavioural test of causality)
  predictions     saved targets sit inside the protocol's test range and the grid
                  is the protocol's (every row is read); a fixed-seed sample of at
                  most TARGET_SAMPLE_ROWS rows equals the dataset values scaled
                  with train-only statistics

The predictions check recomputes the grid from the protocol's split and the raw values,
not from `Prepared.origins`, so the detector does not trust the code it checks.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .data.windows import Prepared, Split, StandardScaler

# How many saved targets `check_predictions` compares in value (the rest are checked for range and grid only).
TARGET_SAMPLE_ROWS = 20_000


@dataclass(frozen=True)
class LeakFinding:
    """One thing a check found: the check's name, a sentence, and the numbers that show it."""

    check: str
    message: str
    evidence: dict


@dataclass
class LeakReport:
    """What the checks run and found; `passed` is true when nothing was found."""

    findings: list[LeakFinding] = field(default_factory=list)
    checks_run: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.findings

    def add(self, check: str, findings: list[LeakFinding]) -> None:
        """Take what one check found: its findings that are not already here, and its name once."""
        self.findings += [found for found in findings if found not in self.findings]
        if check not in self.checks_run:
            self.checks_run.append(check)

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "checks_run": self.checks_run,
            "findings": [
                {"check": f.check, "message": f.message, "evidence": f.evidence} for f in self.findings
            ],
        }


def check_split(split: Split, n_rows: int, lookback: int, horizon: int) -> list[LeakFinding]:
    """The three ranges lie inside the dataset, follow one another without overlap, and the
    training range holds at least one window."""
    found = []
    segments = [("train", split.train), ("val", split.val), ("test", split.test)]
    for name, (start, end) in segments:
        if not (0 <= start < end <= n_rows):
            found.append(LeakFinding("split", f"{name} range is outside the dataset",
                                     {"segment": name, "range": [start, end], "rows": n_rows}))
    for (name_a, a), (name_b, b) in itertools.pairwise(segments):
        if a[1] > b[0]:
            found.append(LeakFinding(
                "split",
                f"{name_b} targets overlap or precede {name_a} targets",
                {name_a: list(a), name_b: list(b), "overlap_rows": int(a[1] - b[0])},
            ))
    if split.train[1] - split.train[0] < lookback + horizon:
        found.append(LeakFinding("split", "training range shorter than lookback + horizon",
                                 {"train": list(split.train), "lookback": lookback, "horizon": horizon}))
    return found


def check_scaler(values: np.ndarray, split: Split, scaler: StandardScaler) -> list[LeakFinding]:
    """``scaler`` was fitted on the training range of ``split`` and has the statistics of those rows."""
    expected = StandardScaler.fit(values, split.train)
    if scaler.fit_range == split.train and np.allclose(scaler.mean, expected.mean, rtol=1e-9, atol=1e-12) and np.allclose(
        scaler.std, expected.std, rtol=1e-9, atol=1e-12
    ):
        return []
    full = StandardScaler.fit(values, (0, len(values)))
    on_full = np.allclose(scaler.mean, full.mean, rtol=1e-9, atol=1e-12)
    message = (
        "scaler was fitted on the whole series, including validation and test rows"
        if on_full
        else "scaler statistics differ from the ones computed on the training rows"
    )
    return [LeakFinding("scaler", message, {
        "declared_fit_range": list(scaler.fit_range),
        "train_range": list(split.train),
        "max_abs_mean_difference": float(np.max(np.abs(scaler.mean - expected.mean))),
    })]


def check_future_invariance(
    prepare_fn: Callable[[np.ndarray], Prepared], values: np.ndarray, *, n_probes: int = 6, seed: int = 0
) -> list[LeakFinding]:
    """Inputs of an origin after the training range must ignore rows at or after that origin."""
    if n_probes < 1:
        raise ValueError("at least one forecast origin must be probed")
    values = np.asarray(values, dtype=np.float64)
    baseline = prepare_fn(values)
    candidates = np.concatenate([baseline.origins("val"), baseline.origins("test")])
    candidates = candidates[candidates >= baseline.split.train[1]]
    if len(candidates) == 0:
        return [LeakFinding("future", "no forecast origin after the training range to probe", {})]
    rng = np.random.default_rng(seed)
    probes = rng.choice(candidates, size=min(n_probes, len(candidates)), replace=False)
    scale = float(np.std(values)) or 1.0
    for origin in sorted(int(p) for p in probes):
        perturbed = values.copy()
        perturbed[origin:] += rng.normal(0.0, 10.0 * scale, perturbed[origin:].shape)
        other = prepare_fn(perturbed)
        before = baseline.inputs(np.array([origin]))
        after = other.inputs(np.array([origin]))
        if not np.array_equal(before, after):
            scaler_moved = not np.allclose(baseline.scaler.mean, other.scaler.mean)
            return [LeakFinding(
                "future",
                "inputs of a forecast origin change when rows at or after it are perturbed"
                + (" (through the scaling statistics)" if scaler_moved else " (through the input window)"),
                {"origin": origin, "scaler_changed": bool(scaler_moved),
                 "changed_cells": int(np.sum(before != after))},
            )]
    return []


def check_predictions(
    frame: pd.DataFrame,
    values: np.ndarray,
    split: Split,
    lookback: int,
    horizon: int,
    channels: list[str],
    *,
    sample: int = TARGET_SAMPLE_ROWS,
    seed: int = 0,
) -> list[LeakFinding]:
    """``split`` is the protocol's split, not the one the run claims to have used.

    The range, grid and lookback checks read every row of ``frame``; the comparison of
    ``y_true`` with the scaled dataset is made on a sample of at most ``sample`` rows drawn
    with ``seed``.
    """
    found = []
    if sample < 1:
        raise ValueError("at least one saved target must be checked")
    t0 = frame["t0"].to_numpy()
    target_row = t0 + frame["step"].to_numpy() - 1  # `step` counts from 1
    outside = (t0 < split.test[0]) | (target_row >= split.test[1])
    if outside.any():
        in_train = int(((t0 < split.train[1]) & outside).sum())
        found.append(LeakFinding(
            "predictions",
            "saved targets fall outside the protocol's test range",
            {"rows_outside": int(outside.sum()), "rows_inside_train_range": in_train,
             "test_range": list(split.test), "t0_min": int(t0.min()), "t0_max": int(t0.max())},
        ))
    # The grid is recomputed from the protocol's split, not taken from `Prepared`.
    first_origin = max(lookback, split.test[0])
    expected_origins = np.arange(first_origin, split.test[1] - horizon + 1)
    if (not np.array_equal(np.unique(t0), expected_origins)
            or len(frame) != len(expected_origins) * horizon * len(channels)
            or set(frame["channel"]) != set(channels)):
        found.append(LeakFinding("predictions", "prediction table omits or changes the protocol grid", {}))
    if (t0 - lookback < 0).any():
        found.append(LeakFinding("predictions", "a forecast origin has no full lookback window", {}))
    scaler = StandardScaler.fit(values, split.train)
    rng = np.random.default_rng(seed)
    index = rng.choice(len(frame), size=min(sample, len(frame)), replace=False)
    rows = frame.iloc[index]
    channel_index = rows["channel"].map({name: i for i, name in enumerate(channels)}).to_numpy()
    if np.isnan(channel_index.astype(float)).any():
        found.append(LeakFinding("predictions", "unknown channel name in the prediction table", {}))
        return found
    channel_index = channel_index.astype(int)
    target_rows = target_row[index]
    valid = (target_rows >= 0) & (target_rows < len(values))
    expected = (values[target_rows[valid], channel_index[valid]] - scaler.mean[channel_index[valid]]) / scaler.std[
        channel_index[valid]
    ]
    saved = rows["y_true"].to_numpy()[valid]
    mismatch = ~np.isclose(saved, expected, rtol=1e-9, atol=1e-9)
    if mismatch.any():
        found.append(LeakFinding(
            "predictions",
            "saved targets differ from the dataset scaled with train-only statistics "
            "(misaligned targets or leaked scaling)",
            {"rows_checked": int(valid.sum()), "rows_mismatched": int(mismatch.sum()),
             "max_abs_difference": float(np.max(np.abs(saved - expected)))},
        ))
    return found


def run_all(
    values: np.ndarray,
    prepare_fn: Callable[[np.ndarray], Prepared],
    protocol_split: Split,
    channels: list[str],
    frame: pd.DataFrame | None = None,
) -> LeakReport:
    """Run the checks. `check_split` reads the split the pipeline used (``prepared.split``);
    `check_scaler` and `check_predictions` read the protocol's, so a pipeline that drifted from
    the protocol is caught. The prediction check runs only when ``frame`` is given."""
    report = LeakReport()
    prepared = prepare_fn(values)
    report.checks_run.append("split")
    report.findings += check_split(prepared.split, len(values), prepared.lookback, prepared.horizon)
    report.checks_run.append("scaler")
    report.findings += check_scaler(values, protocol_split, prepared.scaler)
    report.checks_run.append("future")
    report.findings += check_future_invariance(prepare_fn, values)
    if frame is not None:
        report.add("predictions", check_predictions(
            frame, values, protocol_split, prepared.lookback, prepared.horizon, channels))
    return report
