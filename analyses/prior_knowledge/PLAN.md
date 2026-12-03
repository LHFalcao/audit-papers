# Did the pilot succeed because the paper was already known?

Exploratory analysis, outside the signed protocol. Written on 2026-12-01, **before** any
of the runs below, and after the registered pilot had already been classified as
reproduced. Nothing here changes that classification or the claims behind it.

## The question

The registered run used training settings the paper does not state (learning rate, batch
size, schedule, number of epochs) and a split the paper only refers to. They came from
prior knowledge of the public implementation. Would the result have been reached without
that knowledge?

## A. Independent re-execution

The registered configuration and the five registered seeds, run by the assistant in a
different environment (Linux, NumPy 2.2.6) on the same pinned file. Reported next to the
owner's numbers (Windows, NumPy 2.5.5).

## B. Grid a reader without the public code could have chosen

Fixed as stated in the paper: lookback 336, horizon 96, moving-average kernel 25, MSE and
MAE on the standardized test windows. Fixed as registered: the split, the scaling, Adam,
MSE loss, the weight initialization.

Varied, by a rule that does not use the public values:

- learning rate: 1e-4, 3e-4, 1e-3, 3e-3, 1e-2 (half-decade steps around Adam's default 1e-3;
  the registered 0.005 is not in the grid)
- batch size: 16, 32, 64, 128
- schedule: constant, or halved every epoch
- stopping: at most 20 epochs, patience 3 on the validation loss
- seeds: 2021 and 2022

That is 40 configurations and 80 runs.

Measures, fixed now:

- **B1** share of the 40 configurations whose mean test MSE and mean test MAE over the two
  seeds are both within the registered 4% of the published values;
- **B2** the configuration with the lowest mean validation loss, which is the one a reader
  tuning honestly on validation data would have picked, and whether it is within tolerance;
- **B3** the range of the mean test MSE over the grid.

## C. The split

Repeat has no parameters, so it isolates the split. Repeat on the test windows under:

- the registered split: 8,640 / 2,880 / 2,880 rows of the first 14,400;
- 70 / 10 / 20 % of all 17,420 rows;
- 60 / 20 / 20 % of all rows;
- 80 / 10 / 10 % of all rows.

For information, DLinear with the registered settings and seed 2021 under each split.

## D. Memorization

No run. What the record already shows about what the assistant knew before reading the paper.

## How the verdict will be worded

- Training settings: prior knowledge was **not decisive** if B2 is within tolerance and B1
  is at least half; **decisive** if B2 is outside tolerance; **partly** otherwise.
- Split: prior knowledge was **necessary** if no alternative split brings Repeat within
  ±0.005 of the published values.
- In every case the result is described as exploratory, obtained by an assistant that
  knows the paper, with a grid chosen by that same assistant.
