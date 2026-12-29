"""Friedman test with the Nemenyi post-hoc, for several models over several datasets.

Follows Demsar (2006), "Statistical Comparisons of Classifiers over Multiple
Data Sets", JMLR 7. Rows are independent datasets, columns are models.

ADR-042: the chi-square statistic of a score matrix is SciPy's (`friedmanchisquare`), checked
against the own arithmetic below; the tails are SciPy's, checked against `dist.py`
(`checked.py`). SciPy's function needs three models and divides by zero when every dataset
ties every model: there, and for published mean ranks, the own statistic stands alone. The
Iman-Davenport F and the Nemenyi critical difference are own code.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from . import checked

# Critical values q_alpha for the two-tailed Nemenyi test (Demsar 2006, Table 5a).
_Q = {
    0.05: {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164},
    0.10: {2: 1.645, 3: 2.052, 4: 2.291, 5: 2.459, 6: 2.589, 7: 2.693, 8: 2.780, 9: 2.855, 10: 2.920},
}
# The most models the table holds: both of its columns end at the same number of models.
MAX_MODELS = max(_Q[0.05])


@dataclass(frozen=True)
class FriedmanResult:
    """The Friedman test of ``n_datasets`` datasets and ``n_models`` models, with the Iman-Davenport F."""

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


def _chi2(ranks: list[float], n: int, tie_factor: float) -> float:
    """The own Friedman statistic from the mean ranks, corrected for ties."""
    k = len(ranks)
    chi2 = 12.0 * n / (k * (k + 1)) * (sum(r * r for r in ranks) - k * (k + 1) ** 2 / 4.0)
    return max(0.0, chi2 / tie_factor) if tie_factor else 0.0


# The chi-square of datasets that all rank the models alike is n(k-1), its maximum, and the
# Iman-Davenport denominator n(k-1) - chi2 is zero; computed, it can be a few units in the last
# place off either way (SciPy's gives 34.99999999999997 for n = 7, k = 6). A denominator within
# this share of n(k-1) is that zero, and the chi-square is recorded as its maximum. The next value
# below the maximum (one dataset swapping two neighbours) is 24 (n - 1) / (n^2 k (k^2 - 1)) of it
# below (a tie of the two, a quarter of that): 1.9e-9 at n = 100,000 and k = 50, far above this
# threshold of 1.4e-14.
_AT_MAXIMUM = 64.0 * 2.0**-52


def _result(ranks: list[float], n: int, chi2: float) -> FriedmanResult:
    """The Friedman result of a chi-square statistic: its tail, and the Iman-Davenport F with its tail."""
    k = len(ranks)
    denominator = n * (k - 1) - chi2
    if abs(denominator) <= _AT_MAXIMUM * n * (k - 1):
        chi2, denominator = float(n * (k - 1)), 0.0
    f_statistic = math.inf if denominator <= 0 else (n - 1) * chi2 / denominator
    p_f = 0.0 if math.isinf(f_statistic) else checked.f_sf(f_statistic, k - 1, (k - 1) * (n - 1))
    return FriedmanResult(n, k, ranks, float(chi2), checked.chi2_sf(chi2, k - 1), float(f_statistic), float(p_f))


def friedman_from_mean_ranks(mean_ranks, n_datasets: int, *, tie_factor: float = 1.0) -> FriedmanResult:
    """From published mean ranks: SciPy has no function for this, so the statistic is own code."""
    ranks = [float(r) for r in mean_ranks]
    k, n = len(ranks), int(n_datasets)
    if k < 2 or n < 2:
        raise ValueError("need at least 2 models and 2 datasets")
    # No data gives a mean rank outside [1, k], and a rank rounded for print stays inside it (1 and
    # k are printed exactly at any number of decimals), so this check needs no tolerance.
    if not all(1.0 <= r <= k for r in ranks):
        raise ValueError(f"a mean rank of {k} models lies between 1 and k: {ranks}")
    return _result(ranks, n, _chi2(ranks, n, tie_factor))


def friedman(scores, *, higher_is_better: bool = False) -> FriedmanResult:
    """The Friedman test of a datasets x models score matrix (ADR-042).

    SciPy's statistic is used, confirmed by the own one, from three models on when the ranks do not
    all tie; otherwise the own statistic stands alone.
    """
    ranks = rank_rows(np.asarray(scores), higher_is_better=higher_is_better)
    n, k = ranks.shape
    if n < 2 or k < 2:
        raise ValueError("need at least 2 models and 2 datasets")
    tie_sum = 0
    for row in ranks:
        _, counts = np.unique(row, return_counts=True)
        tie_sum += int(np.sum(counts**3 - counts))
    factor = 1.0 - tie_sum / (n * (k**3 - k))
    mean_ranks = [float(r) for r in ranks.mean(axis=0)]
    chi2 = _chi2(mean_ranks, n, factor)
    if k >= 3 and factor > 0:
        # ADR-042: SciPy's statistic (it ranks again, which leaves ranks as they are), the own as its check.
        said = checked.scipy_stats().friedmanchisquare(*ranks.T)
        chi2 = checked.confirm("friedman_chi2", (n, k), said.statistic, chi2, scale=1.0)
    return _result(mean_ranks, n, chi2)


def nemenyi_critical_difference(n_models: int, n_datasets: int, alpha: float = 0.05) -> float:
    if alpha not in _Q:
        raise ValueError("alpha must be 0.05 or 0.10")
    if n_models not in _Q[alpha]:
        raise ValueError("Nemenyi critical values are tabulated for 2 to 10 models")
    return _Q[alpha][n_models] * math.sqrt(n_models * (n_models + 1) / (6.0 * n_datasets))


def nemenyi(scores, names: list[str], *, alpha: float = 0.05, higher_is_better: bool = False) -> dict:
    """Every pair, its rank difference and whether it reaches the critical difference.

    The flag does not look at the Friedman test: read it only when p_f is below alpha (``run`` of
    contract.py reports that as reject_h0).
    """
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
