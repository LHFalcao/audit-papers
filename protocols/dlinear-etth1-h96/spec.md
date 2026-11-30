# Specification of the pilot experiment

**Status:** draft written by the assistant. The plan asks for a human specification
(E1-04): this text has to be read, corrected and owned by the project owner before the
protocol is signed.

## What is to be reproduced

One cell of the main table of Zeng et al., "Are Transformers Effective for Time Series
Forecasting?" (arXiv:2205.13504v3, AAAI 2023): the error of DLinear on ETTh1,
multivariate forecasting, horizon of 96 steps, in MSE and MAE. Together with it, the
row of the Repeat baseline on the same dataset and horizon.

| Cell | Model | Metric | Published value |
|---|---|---|---:|
| T2-ETTh1-96-DLinear-MSE | DLinear | MSE | 0.375 |
| T2-ETTh1-96-DLinear-MAE | DLinear | MAE | 0.399 |
| T2-ETTh1-96-Repeat-MSE | Repeat | MSE | 1.295 |
| T2-ETTh1-96-Repeat-MAE | Repeat | MAE | 0.713 |

The four values were checked by the assistant against the text extracted from the v3 PDF
on arXiv (row ETTh1, horizon 96, of Table 2) and they match. The check used extracted
text, not the rendered PDF. The owner still has to open the hash-pinned PDF, confirm the
four cells and fill in the page in `paper_manifest.yaml`.

## Data

ETTh1, seven hourly series from an electricity transformer, downloaded from the official
ETDataset repository. The file has 17,420 rows and the split uses the first 14,400, in
chronological order: 8,640 for training, 2,880 for validation and 2,880 for test.

## Task

Given the last 336 hours of the seven series, forecast the next 96 hours of the seven
series. There is no covariate known in the future: the model only sees the past.

## Preparation

Standardization per series, with mean and standard deviation computed on the training
rows only. Validation and test windows may start in rows before their segment, because
that is the past; targets never leave the segment.

## Model

DLinear: the input window is split into a trend (moving average of 25 points, with the
edges replicated) and a remainder. Each part goes through a linear layer from 336 to 96,
with the same weights for the seven series, and the two outputs are added.

## Training

Adam, learning rate 0.005 halved every epoch, batches of 32 shuffled windows, MSE loss,
at most 10 epochs, early stopping with patience 3 on the validation loss, weights of the
best epoch restored.

## Evaluation

MSE and MAE over every element (window, step and series) of the test predictions, on the
standardized scale. Metrics are recomputed from the saved predictions by tested code.

Five seeds for DLinear. The goal is the mean over seeds within the tolerance.

For DLinear the tolerance is 4% of the published value, set by the project owner: MSE
between 0.360 and 0.390, MAE between 0.38304 and 0.41496, limits included. For Repeat it
is ±0.005 in absolute terms (1.290 to 1.300 and 0.708 to 0.718). Repeat has no training
and no randomness, so its tolerance only absorbs differences in how the test windows are
counted; a larger miss means the data handling differs from the paper's, and then the
DLinear numbers cannot be interpreted.

## Confirmatory analysis

Diebold–Mariano test between DLinear (seed 2021) and Repeat, squared loss per forecast
origin, α = 0.05, with dependence up to lag 95 and the Harvey–Leybourne–Newbold correction.

## Evaluation mode

Assisted. The official code was not consulted to write this implementation, but the
assistant that wrote it knows the official repository from training, and the
hyper-parameters the paper text does not state came from that knowledge. So the pilot
cannot count as a reproduction "without access to the official code".
