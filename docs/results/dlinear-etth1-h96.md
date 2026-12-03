<!--
Copy of the one-page report written by the run `pip_01m8qfh24e2tfntw3veamj` on 2026-12-01.
The text below the line is the report as generated; nothing in it was edited by hand.
The prediction tables and the database it points to stay on the machine that ran it.
What the result supports, and what it does not, is discussed in ../../README.md.
-->

# Pilot report: dlinear-etth1-h96

Run `pip_01m8qfh24e2tfntw3veamj` · data: **real** (ETTh1) · lookback 336 · horizon 96

## Scientific result

**Classification: reproduced** — every central cell fell within the pre-registered tolerance.

| Cell | Published | Obtained | Std across seeds | Min to max | Tolerance | Within? | Claim |
|---|---:|---:|---:|---:|---:|:---:|---|
| T2-ETTh1-96-DLinear-MSE (central) | 0.3750 | 0.3782 | 0.0073 (n=5) | 0.3718 to 0.3919 | ±4% (0.36 to 0.39) | yes | `clm_01m8qfpagp1a0hxcn6aarh` |
| T2-ETTh1-96-DLinear-MAE (central) | 0.3990 | 0.4009 | 0.0077 (n=5) | 0.3935 to 0.4149 | ±4% (0.38304 to 0.41496) | yes | `clm_01m8qfpagz5br7qjz8a0pr` |
| T2-ETTh1-96-Repeat-MSE | 1.2950 | 1.2944 | 0.0000 (n=1) | 1.2944 to 1.2944 | ±0.005 (1.29 to 1.3) | yes | `clm_01m8qfpah35a844tcs5382` |
| T2-ETTh1-96-Repeat-MAE | 0.7130 | 0.7132 | 0.0000 (n=1) | 0.7132 to 0.7132 | ±0.005 (0.708 to 0.718) | yes | `clm_01m8qfpah44mvz58tgn8tc` |

## Statistical analysis

Diebold–Mariano, DLinear (seed 2021) against Repeat, loss per forecast origin: statistic -7.5838, p = 4.55e-14, n = 2785 origins, dependence up to lag 95. **Confirmatory** analysis.

## Exploratory analyses (outside the protocol)

Extra runs, with no claim attached. *Linear* is DLinear without the trend decomposition; *SeasonalNaive* repeats the last day.

| Model | MSE (mean) | MSE (std) | MAE (mean) | Runs |
|---|---:|---:|---:|---:|
| DLinear | 0.3782 | 0.0073 | 0.4009 | 5 |
| Linear | 0.3786 | 0.0046 | 0.4018 | 5 |
| SeasonalNaive | 0.5122 | 0.0000 | 0.4333 | 1 |

## Temporal leakage

The detector found nothing. Checks: split, scaler, future, predictions.

## System result

**Accepted**: the run completed, predictions were saved and validated, metrics were recomputed from the files and the evidence chain is intact.

## Limitations and deviations

- Deviation from the paper, stated in the protocol: NumPy implementation with a hand-written gradient and float64, instead of the authors' framework.
- Deviation from the paper, stated in the protocol: Test metrics use every test window; no trailing partial batch is dropped.
- Deviation from the paper, stated in the protocol: Validation loss for early stopping is computed over every validation window.
- Deviation from the paper, stated in the protocol: Five seeds with mean and spread, instead of a single run.
- Deviation from the paper, stated in the protocol: Hyperparameters the paper text does not state were set from prior knowledge of the public implementation, so this reproduction is registered as assisted, not as evaluation mode.

## Evidence

- Protocol: sha256 `6ed8db5735c979cc718ac95424b31567f561529c18bac9354f5494feb4862337` (signed: yes)
- Dataset: sha256 `f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066`
- Code: ecb609c5843a42222ce1182b5bc669764e7b9d12 · source-tree hash `20b279825acf777a587aa23c1b3b9dfe0c88b620025b08d9fe28f69c6cfc7b59`

| Run | Model | Seed | MSE | MAE | Predictions (sha256) |
|---|---|---:|---:|---:|---|
| `run_01m8qfh2gy3qq25kxjh5kv` | Repeat | 0 | 1.2944 | 0.7132 | `b41367c9152aa427…` |
| `run_01m8qfh5kq174bsp1kv9yt` | DLinear | 2021 | 0.3919 | 0.4149 | `75ff03734b0fc0eb…` |
| `run_01m8qfhhek10c1csczzrd5` | DLinear | 2022 | 0.3739 | 0.3966 | `dfc06795b802109d…` |
| `run_01m8qfj0sj13ezkem3x7xe` | DLinear | 2023 | 0.3742 | 0.3960 | `9b8022a7251d4323…` |
| `run_01m8qfjj9z7yad2nhzja8p` | DLinear | 2024 | 0.3794 | 0.4034 | `7d131655a8bc93a2…` |
| `run_01m8qfk3ab4sbc1bep3b19` | DLinear | 2025 | 0.3718 | 0.3935 | `25e4c68dd2953552…` |
| `run_01m8qfkm7b3mh7gke94ph8` | SeasonalNaive (exploratory) | 0 | 0.5122 | 0.4333 | `33328f182275956f…` |
| `run_01m8qfkqjx1tecykx86y54` | Linear (exploratory) | 2021 | 0.3854 | 0.4097 | `28291d66d60f6f04…` |
| `run_01m8qfm3t94nf4g0gyfefz` | Linear (exploratory) | 2022 | 0.3743 | 0.3967 | `e4c3b869288761bc…` |
| `run_01m8qfmv515z4pm7zn383v` | Linear (exploratory) | 2023 | 0.3810 | 0.4050 | `7c1446f8e13a5b3f…` |
| `run_01m8qfn75h58z4gvgjvbnv` | Linear (exploratory) | 2024 | 0.3795 | 0.4031 | `95f63f94fdd0d489…` |
| `run_01m8qfnm1f2e5wdkfs9jdy` | Linear (exploratory) | 2025 | 0.3728 | 0.3945 | `37215fa8940d2975…` |

To see the full chain behind a claim, and to re-check it against the files:

```
auditpapers lineage show <claim id> --project dlinear-etth1-h96
auditpapers lineage verify <claim id> --project dlinear-etth1-h96
```
