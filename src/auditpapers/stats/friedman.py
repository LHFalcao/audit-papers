"""Friedman test with the Nemenyi post-hoc, for several models over several datasets.

Follows Demsar (2006), "Statistical Comparisons of Classifiers over Multiple
Data Sets", JMLR 7. Rows are independent datasets, columns are models.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from .dist import chi2_sf, f_sf

# Critical values q_alpha for the two-tailed Nemenyi test (Demsar 2006, Table 5a).
_Q = {
    0.05: {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164},
    0.10: {2: 1.645, 3: 2.052, 4: 2.291, 5: 2.459, 6: 2.589, 7: 2.693, 8: 2.780, 9: 2.855, 10: 2.920},
}


@dataclass(frozen=True)
class FriedmanResult:
    n_datasets: int
    n_models: int
    mean_ranks: list[float]
    chi2: float
    p_chi2: float
    f_statistic: float
    p_f: float

    def to_dict(self) -> dict:
        return asdict(self)


def rank_rows(scores: np.ndarray, *, higher_is_better: bool = False) -> np.ndarray:
    """Rank models within each dataset (1 = best), averaging ties."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2:
        raise ValueError("scores must be a datasets x models matrix")
    if not np.isfinite(scores).all():
        raise ValueError("NaN or infinity in scores")
    keyed = -scores if higher_is_better else scores
    ranks = np.empty_like(keyed)
    for i, row in enumerate(keyed):
        order = np.argsort(row, kind="mergesort")
        sorted_row = row[order]
        position = np.arange(1, len(row) + 1, dtype=np.float64)
        start = 0
        while start < len(row):
            end = start
            while end + 1 < len(row) and sorted_row[end + 1] == sorted_row[start]:
                end += 1
            position[start:end + 1] = (start + end + 2) / 2.0
            start = end + 1
        ranks[i, order] = position
    return ranks


def friedman_from_mean_ranks(mean_ranks, n_datasets: int, *, tie_factor: float = 1.0) -> FriedmanResult:
    ranks = [float(r) for r in mean_ranks]
    k, n = len(ranks), int(n_datasets)
    if k < 2 or n < 2:
        raise ValueError("need at least 2 models and 2 datasets")
    chi2 = 12.0 * n / (k * (k + 1)) * (sum(r * r for r in ranks) - k * (k + 1) ** 2 / 4.0)
    chi2 = max(0.0, chi2 / tie_factor) if tie_factor else 0.0
    denominator = n * (k - 1) - chi2
    f_statistic = math.inf if denominator <= 0 else (n - 1) * chi2 / denominator
    p_f = 0.0 if math.isinf(f_statistic) else f_sf(f_statistic, k - 1, (k - 1) * (n - 1))
    return FriedmanResult(n, k, ranks, float(chi2), chi2_sf(chi2, k - 1), float(f_statistic), float(p_f))


def friedman(scores, *, higher_is_better: bool = False) -> FriedmanResult:
    ranks = rank_rows(np.asarray(scores), higher_is_better=higher_is_better)
    n, k = ranks.shape
    if n < 2 or k < 2:
        raise ValueError("need at least 2 models and 2 datasets")
    tie_sum = 0
    for row in ranks:
        _, counts = np.unique(row, return_counts=True)
        tie_sum += int(np.sum(counts**3 - counts))
    factor = 1.0 - tie_sum / (n * (k**3 - k))
    return friedman_from_mean_ranks(ranks.mean(axis=0), n, tie_factor=factor)


def nemenyi_critical_difference(n_models: int, n_datasets: int, alpha: float = 0.05) -> float:
    if alpha not in _Q:
        raise ValueError("alpha must be 0.05 or 0.10")
    if n_models not in _Q[alpha]:
        raise ValueError("Nemenyi critical values are tabulated for 2 to 10 models")
    return _Q[alpha][n_models] * math.sqrt(n_models * (n_models + 1) / (6.0 * n_datasets))


def nemenyi(scores, names: list[str], *, alpha: float = 0.05, higher_is_better: bool = False) -> dict:
    """Pairs whose mean ranks differ by at least the critical difference."""
    result = friedman(scores, higher_is_better=higher_is_better)
    if len(names) != result.n_models:
        raise ValueError("one name per model is required")
    cd = nemenyi_critical_difference(result.n_models, result.n_datasets, alpha)
    pairs = []
    for i in range(result.n_models):
        for j in range(i + 1, result.n_models):
            gap = abs(result.mean_ranks[i] - result.mean_ranks[j])
            pairs.append({"a": names[i], "b": names[j], "rank_difference": gap, "significant": gap >= cd})
    return {"critical_difference": cd, "alpha": alpha, "pairs": pairs, "friedman": result.to_dict()}
