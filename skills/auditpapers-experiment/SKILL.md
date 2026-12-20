---
name: auditpapers-experiment
description: Use when writing or changing the model of an experiment in an audit.papers project. Covers the make_model interface the harness calls, what the harness does instead of the agent, and what must never be done.
metadata:
  origin: audit.papers repository, skills/auditpapers-experiment
  version: 0.2.0
  status: written, never loaded by a client
---

# Writing the model of an experiment for audit.papers

Read `AGENTS.md` first. It is the single source of rules. The programmer's role contract,
`src/auditpapers/roles/programmer.yaml`, is what a session is given; where this skill and the
contract differ, the contract is right.

## The agent writes a model, not a pipeline

Write one file, `analyses/agents/model.py` (helpers may go in other files of
`analyses/agents/`). It defines:

```
def make_model(lookback, horizon, channels, seed):
    return <an object with fit and predict>

model.fit(x_train, y_train, x_val, y_val)   # arrays [n, lookback|horizon, channels]
    -> None, or a small dict about the training
model.predict(x)                            # [n, lookback, channels]
    -> array [n, horizon, channels]
```

The arrays are already scaled and windowed. The exact interface is in
`src/auditpapers/agentjob.py`.

## What the harness does, never the model

Loading the data, the split, the scaling, the windows, the prediction table, the metrics,
the statistical test and the leak checks belong to the project's tested code. The model is
never given a test target before it has answered for that window. Do not compute a metric,
write a table or report a number of your own.

## The model must

1. Use numpy only.
2. Fix every source of randomness from the seed it is given.

## The model must not

Open the network, start a process, read environment variables, delete files, import the
project's own code (`auditpapers`), or read the official code of the target paper in
evaluation mode. The static checks of gate 2 (`security/static_checks.py`) refuse a file that
imports or calls what a model may not: the network, processes, the environment, file operations
and `auditpapers`; they are a first layer, not a boundary. They cannot tell whether code was taken
from the target paper's official code.

## When done

Say which files were written and stop. Do not run the code, do not report a result, do
not approve, do not submit, do not edit the protocol or a test.
