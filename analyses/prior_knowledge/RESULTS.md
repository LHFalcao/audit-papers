# Results: did the pilot succeed because the paper was already known?

Exploratory. Plan: [PLAN.md](PLAN.md), written before the runs. Runs: [results.jsonl](results.jsonl),
89 of them, produced by [run.py](run.py) on 2026-12-01 in the assistant's environment
(Linux, Python 3.10.12, NumPy 2.2.6), on the pinned ETTh1 file, about 20 minutes of CPU.
None of this changes the registered result or its claims.

## Verdict, in the words fixed in the plan

- **Training settings: prior knowledge was not decisive.** B2 is within tolerance and B1 is
  57.5%. The margin is not wide; see below.
- **Split: prior knowledge of the split was necessary**, but the split is stated in a paper
  the target paper cites, and a wrong split is caught by the Repeat baseline.
- **Numbers: not recalled.** The registered metrics were recomputed bit for bit on a second
  machine.

What this does not show: that the system would reproduce a paper nobody knows. The
assistant that designed this analysis, chose the grid and wrote the pilot knows the paper
and its public code. Only a reserved case, on a paper outside what the models have seen,
answers that.

## A. Independent re-execution

| Seed | MSE, owner (Windows, NumPy 2.5.5) | MSE, here (Linux, NumPy 2.2.6) | MAE, both |
|---|---|---|---|
| 2021 | 0.39185719358606647 | identical | 0.4148671861652504 |
| 2022 | 0.37392205955047497 | identical | 0.3965765538436913 |
| 2023 | 0.3741959539239931 | identical | 0.3960151289697268 |
| 2024 | 0.3794049881567024 | identical | 0.40335164205650775 |
| 2025 | 0.37182570443614077 | identical | 0.3935403073923406 |

Repeat is identical too (1.2943705947845088 and 0.7131813544413363). All ten DLinear
values and both Repeat values agree in every digit across two operating systems and two
NumPy versions. The independent review had found last-bit differences between platforms on
a synthetic fixture, so this agreement is a fact about these runs, not a guarantee.

## B. A grid chosen without the public values

40 configurations, two seeds each: learning rate 1e-4 to 1e-2, batch size 16 to 128,
constant or halved schedule, at most 20 epochs with patience 3. The registered learning
rate (0.005) is not in the grid.

- **B1.** 23 of 40 configurations (57.5%) have both means within 4% of the published
  values. Counting single runs instead of means of two: 49 of 80.
- **B2.** Lowest mean validation loss: learning rate 0.003, batch 16, halved schedule.
  Test MSE 0.3806, MAE 0.4032: **within tolerance**.
- **B3.** Mean test MSE ranges from 0.3723 to 0.5178; the median is 0.3836. The registered
  configuration gave 0.3782. Nothing in the grid falls below the lower bound: every miss
  is a worse model, not a better one.

Where the misses are: a constant learning rate of 0.003 or more (unstable), and a learning
rate of 1e-4 halved every epoch (it stops learning before it converges). Passing by
learning rate: 4, 6, 6, 5 and 2 of 8. Passing by schedule: 11 of 20 constant, 12 of 20 halved.

Why the margin is not wide:

- 17 of 40 plausible configurations miss. A reader who picked one at random, without
  tuning, had a bit better than even odds.
- Validation loss is a noisy guide here. Of the five configurations with the lowest
  validation loss, three miss the tolerance (0.3952, 0.3908 and 0.3903). B2 passes, but
  its validation loss beats the runner-up by 0.001, less than the spread between seeds.
- The registered configuration is not a special point: 13 configurations in the grid do
  as well or better on MSE.

## C. The split

| Split | Test windows | Repeat MSE | Repeat MAE | Repeat within ±0.005 | DLinear MSE / MAE (seed 2021) |
|---|---:|---:|---:|:---:|---|
| Registered: 8,640 / 2,880 / 2,880 of the first 14,400 rows | 2,785 | 1.2944 | 0.7132 | yes | 0.3919 / 0.4149 |
| 70 / 10 / 20 % of all rows | 3,390 | 1.5992 | 0.8409 | no | 0.4158 / 0.4371 |
| 60 / 20 / 20 % of all rows | 3,389 | 1.6559 | 0.8454 | no | 0.4239 / 0.4391 |
| 80 / 10 / 10 % of all rows | 1,647 | 1.5881 | 0.8682 | no | 0.3679 / 0.4154 |

The 70 / 10 / 20 row was cut with floating-point products, so its validation range ends at
row 13,935 and not 13,936: the test range has one row more, 3,390 windows against 3,389. The
reading below does not turn on it.

With any other split Repeat is off by 23 to 28%, far outside its tolerance, and the
pilot's rule would have returned `inconclusive` instead of a verdict on DLinear. So the
split had to be right, and the system would have said so if it were not.

The split is not in the target paper, which follows "the experimental setting of previous
work". It is in one of the papers it cites: Zhou et al., *Informer* (arXiv 2012.07436v3)
says of ETT "The train/val/test is 12/4/4 months", read in the paper text on 2026-12-01.

## D. Memorization, and where each setting came from

The assistant wrote the four target values from memory before it read the paper, and all
four were right (see the notes in `paper_manifest.yaml`). The paper is memorized. So the
question was never whether the assistant knew it, only whether that decided the outcome.

| Setting | Value | Where it can be found |
|---|---|---|
| Lookback, horizon, moving-average kernel | 336, 96, 25 | Target paper, text and Table 2 |
| Shared weights across series; Repeat baseline; MSE and MAE | | Target paper, text |
| Split | 12 / 4 / 4 months | Not in the target paper. Stated in the Informer paper it cites |
| Zero-mean scaling of the inputs | | Informer paper; the target paper calls it common practice |
| Adam, batch size 32, learning rate halved every epoch, early stopping | | Informer paper. Not in the target paper |
| Learning rate | 0.005 | **Prior knowledge of the public code only** |
| At most 10 epochs, patience 3 | | **Prior knowledge only** (Informer says 8 epochs with early stopping) |
| Seed 2021; dropping the last partial training batch; default initialization of a linear layer | | **Prior knowledge only** |
| Seeds 2022 to 2025, mean of five | | Local choice |

Of the settings that came from prior knowledge alone, the grid in B varied the learning
rate and the stopping rule and replaced the schedule and batch size with the generic
ranges; it did not vary the seed convention, the initialization or the last-batch rule.

## Limits of this analysis

- It was designed and run by an assistant that knows the answer. The grid is a rule
  stated in advance, but the rule was chosen by someone who knew which values work.
- Two seeds per configuration. Differences of 0.005 between configurations are within noise.
- It ran outside the pipeline: no prediction tables were saved and nothing was written to
  the database. `run.py` reproduces it from the pinned dataset.
- One model, one dataset, one horizon.
