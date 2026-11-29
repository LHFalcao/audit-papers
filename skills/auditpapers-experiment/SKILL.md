---
name: auditpapers-experiment
description: Use when writing or changing experiment code in an audit.papers project. Covers which deterministic tools to call instead of re-implementing them, the prediction-table contract and what must never be done.
metadata:
  origin: audit.papers repository, skills/auditpapers-experiment
  version: 0.1.0
  status: written, never loaded by a client
---

# Writing an experiment for audit.papers

Read `AGENTS.md` first. It is the single source of rules; this skill only adds the how.

## Use the tools, do not rewrite them

| Need | Call | Never |
|---|---|---|
| MSE, MAE and any other metric | `auditpapers.metrics.from_predictions(frame)` | a local `mse()` / `mae()` |
| File or tree hash | `auditpapers.hashing.sha256_file`, `sha256_tree` | `hashlib` in the script |
| Windows, split, scaling | `auditpapers.data.windows.prepare(values, split, lookback, horizon)` | a scaler fitted outside it |
| Prediction table | `auditpapers.predictions.predictions_frame(...)` + `auditpapers.tables.write_table` | ad-hoc CSV |
| Statistical test | `auditpapers.stats.contract.run(design, losses)` | choosing the test by hand |
| Leak check | `auditpapers.leakage.run_all(...)` | skipping it |

## The script must

1. Take lookback, horizon, split and seeds from the signed protocol, not from constants.
2. Fix every seed it uses.
3. Write one prediction table per run with columns `run_id, model, t0, step, channel, y_true, y_pred`.
4. Write only inside the output directory it was given.
5. Report no number of its own: metrics are recomputed from the saved table.

## The script must not

Open the network, start a process, read environment variables, read the official code of
the target paper in evaluation mode, or touch the test range before the final evaluation.

## When done

Ask for gate 2 (code) and stop. Do not approve, do not submit, do not edit the protocol.
