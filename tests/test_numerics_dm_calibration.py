"""Where the calibration figures in the docstring of stats/dm.py come from (numerics-P1, -R6).

A vectorised copy of the statistic, under a null with exactly the dependence the test assumes:
the loss differential at origin t is the mean of h consecutive independent normal rows, so it
is (h-1)-dependent with mean zero. n is the number of test origins of ETTh1 with the
registered split (2880 - H + 1) and h = H, as the pilot and a study call the test.

The copy computes the autocovariances by FFT, not by the loop of dm.py, so it is checked here
against `diebold_mariano` replicate by replicate. One tail is checked in the suite (H = 96,
p < 1e-3). The full table is printed by running this file as a script:

    PYTHONPATH=src .venv/bin/python tests/test_numerics_dm_calibration.py H REPLICATES SEED

The docstring quotes runs of 100,000 replicates at H = 24 and 336, 400,000 at H = 96 and 50,000
at H = 720; another seed gives the same figures within Monte Carlo error (a rate r measured on
N replicates has a standard error of about sqrt(r / N)).
"""
import sys
import unittest

import numpy as np

try:
    from _util import ROOT  # noqa: F401
except ImportError:          # run as a script, with PYTHONPATH=src
    pass

from auditpapers.stats.dm import diebold_mariano


def null_differentials(rng: np.random.Generator, replicates: int, n: int, h: int) -> np.ndarray:
    """``replicates`` rows of n origins: each the mean of h consecutive standard normal rows."""
    rows = rng.normal(size=(replicates, n + h - 1))
    total = np.concatenate([np.zeros((replicates, 1)), np.cumsum(rows, axis=1)], axis=1)
    return (total[:, h:h + n] - total[:, :n]) / h


def statistics(d: np.ndarray, h: int) -> np.ndarray:
    """The HLN-corrected statistic of dm.py for each row of ``d``, autocovariances by FFT."""
    n = d.shape[1]
    centered = d - d.mean(axis=1, keepdims=True)
    size = 1 << int(np.ceil(np.log2(n + h)))        # no wrap-around reaches the lags below h
    spectrum = np.fft.rfft(centered, size, axis=1)
    gammas = np.fft.irfft(spectrum * np.conj(spectrum), size, axis=1)[:, :h] / n
    rectangular = (gammas[:, 0] + 2 * gammas[:, 1:].sum(axis=1)) / n
    bartlett = (gammas[:, 0] + 2 * (gammas[:, 1:] * (1 - np.arange(1, h) / h)).sum(axis=1)) / n
    variance = np.where(rectangular > 0, rectangular, bartlett)
    correction = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return d.mean(axis=1) / np.sqrt(variance) * correction


def two_sided_p_values(horizon: int, replicates: int, seed: int, batch: int = 2_000) -> np.ndarray:
    from scipy import stats

    n = 2880 - horizon + 1
    rng = np.random.default_rng(seed)
    found = []
    for start in range(0, replicates, batch):
        statistic = statistics(null_differentials(rng, min(batch, replicates - start), n, horizon), horizon)
        found.append(2 * stats.t.sf(np.abs(statistic), n - 1))
    return np.concatenate(found)


class TheCopyIsTheTest(unittest.TestCase):
    def test_the_vectorised_statistic_is_the_one_of_dm_py(self):
        rng = np.random.default_rng(5)
        for horizon in (24, 96, 336):
            n = 2880 - horizon + 1
            d = null_differentials(rng, 6, n, horizon)
            copied = statistics(d, horizon)
            for row, value in zip(d, copied):
                with self.subTest(horizon=horizon):
                    own = diebold_mariano(row, np.zeros(n), h=horizon).statistic
                    self.assertAlmostEqual(value / own, 1.0, delta=1e-9)


class TheTail(unittest.TestCase):
    def test_at_h_96_p_below_1e_3_turns_up_several_times_too_often(self):
        # At 400,000 replicates the table this file prints when run as a script gave about 3.9 times
        # the nominal count (the docstring of stats/dm.py gives the ratios at p < 1e-4 only).
        # On 6,000 replicates that is about 23
        # null rejections at 1e-3 where 6 are due (this seed gives 23); the band is about three
        # standard errors of the count, and its floor is above what a calibrated test would give.
        p = two_sided_p_values(96, 6_000, seed=96)
        count = int((p < 1e-3).sum())
        self.assertTrue(10 < count < 45, count)
        self.assertAlmostEqual(float((p < 0.05).mean()), 0.066, delta=0.01)


def main(argv: list[str]) -> None:
    horizon, replicates, seed = int(argv[1]), int(argv[2]), int(argv[3])
    p = two_sided_p_values(horizon, replicates, seed)
    print(f"H={horizon} n={2880 - horizon + 1} replicates={len(p)} seed={seed} (two-sided)")
    for level in (0.05, 0.01, 1e-3, 1e-4, 1e-5, 1e-6):
        count = int((p < level).sum())
        print(f"  p<{level:g}: {count} ({count / len(p):.3g}), {count / len(p) / level:.3g} times nominal")


if __name__ == "__main__":
    if len(sys.argv) == 4 and all(argument.isdigit() for argument in sys.argv[1:]):
        main(sys.argv)
    else:
        unittest.main()
