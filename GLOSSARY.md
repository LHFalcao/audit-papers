# Glossary

Words this repository uses for more than one thing. Most cannot be renamed: they are
recorded values, the text of a frozen migration or command names. When a word below
confuses you, read it here before reading the code. Each entry names the place that holds
the meaning.

| Word | What it means, and where |
|---|---|
| run | The table `run` (`sql/core/001_core.sql`): one training of one model with one seed. `run_ref` on other tables is a free label of the invocation that wrote the row (a session, an approval, a protocol id). `callguard.RUN` is the lock on the calls of one run of the flow. |
| phase | A phase of an article, 0 to 12 (`charter.PHASES`). `flow.Position.phase` is the step of one experiment's cycle (plan, code, review, execution, conclusions). `tool_call.phase` is another label, kept with each tool call. |
| statement | A sentence written for a manuscript or a literature review, kept in the table `statement`. In `idea_basis.kind`, 'statement' names a row of `claim`, a conclusion of an experiment (`sql/core/020_ideation.sql`). |
| binding kind | What a statement of a manuscript is bound to (`manuscript.KINDS`): 'citation' is a `claim_passage`, 'count' is a `review_count` (`manuscript._DEPENDS`). |
| baseline | A stored role of a model in a run (`model.role`). In a study, the baseline stored role is what the judge of gate 4 reads as the study's `reference` (`conclusions._others`). Also the stored measures a later measure is compared with (`benchmarks/`). |
| hit | `search_run.n_hits` counts the records a registry returned; `search_hit` rows are the papers kept from them (`literature.py`). |
| model | A forecasting model (`models/`), except in `stats/__init__.py`, where a language model is meant. |
| harness | In `session/`, Claude Code, the coding agent's own program. For a job in a container, the harness is `agentjob.py` with `data/windows.py` (`gridrun.HARNESS`). |
| runner | `session/runner.py` runs a session; `agentrun.Runner` runs the job of an agent-written model. |
| budget `wall_s` | For a structured role, the time limit of one call; for a session role, the wall time of the whole session (`roles/__init__.py`). |
| rule | A rule of AGENTS.md or of the session policy. `compliance.Case.rule` is its label and `Case.rules` the rules a case is about (`session/compliance.py`). |
| cell | `design.Cell` is the object (dataset, lookback, horizon); its `id` is a string, and `grid.Planned.cell` holds that string. |
| holdout, reserved | One split: the cases of a benchmark that no model has been sent. Both words appear; the split is the same. |

An entry is a claim about the code. If one stops being true, correct it here.
