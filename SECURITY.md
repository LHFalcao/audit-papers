# Security

## Reporting a problem

Open a private security advisory in the repository (GitHub → Security → Report a
vulnerability). Do not open a public issue with exploitation details.

## What protects what

| Layer | Where | Verified here? |
|---|---|---|
| Secrets out of git | `.gitignore`, `.env.example` with no values, gitleaks in pre-commit and CI | gitleaks found no leaks in the scanned history. Ruff and Bandit are required by the reviewed CI workflow |
| Least privilege per actor | `provenance.py` + database guards | Yes, by tests (SQLite) |
| Immutable evidence | SQLite and PostgreSQL guards in `src/auditpapers/sql/` | Exercised on SQLite and on a disposable PostgreSQL 17 (not in hosted CI) |
| Hash-chained, sanitized audit log | `audit.py`, `security/redact.py` | Yes |
| Approval bound to the hash | `approvals.py`, `execution.py` | Yes |
| Delimiting untrusted data in prompts | `security/prompts.py` | Yes. It reduces risk; it is not a barrier |
| Static check of generated code | `security/static_checks.py` | Yes. Lists of forbidden imports and calls, and an allow-list of imports for a model file (numpy, a few modules of plain Python, its own helper files); names are resolved through aliases. A first layer only: it can be gone around, and it does not replace the sandbox |
| Execution sandbox | `executors/local_docker.py` | Seven escape tests pass in CI and on the owner's machine. Two agent-written models ran in it on 2026-12-06 (no network, read-only root, unprivileged user), once each. The job of an agent-written model works in a 256 MB folder in memory, owned by the container's user and discarded with it; the host reads no file the job wrote (its last word comes on the stream), and the host's note of a failure is a new file. The time limit of an execution is shared by its seeds, one container each. Exit 124 is the time limit; 137 is the memory limit when Docker says so, and goes back to the programmer. Tried by hand on 2026-12-15 with containers of the `python:3.12-slim` image, not with the project's image. The host output folder of `LocalDockerExecutor` (the older path) still has no disk limit |
| An agent writes a model, not a pipeline | `agentjob.py`, `agentrun.py` | By tests, with models that try to read the test targets (`tests/test_harness_stream.py`). The job holds the rows before the test only, gets the test inputs one window at a time, each after its answer to the last, and each seed is a process of its own; the table, the metrics and the leak checks are made outside the container. Tried by hand on 2026-12-15 in a container of the `python:3.12-slim` image; not yet run in the project's image `auditpapers-cpu:1`, which must be built again to carry this harness. The two real cycles of 2026-12-06 ran the earlier harness, which gave `predict` every test window at once. A model file that imports `auditpapers`, or reaches `sys`, `os` or the import system through another module, is refused by the static checks at gate 2; in the job's process a finder refuses a plain import, but a model can remove it: it is not a boundary |
| The project's own models hidden from agents | `session/policy.py` (`REFERENCE_CODE`) and the generated deny rules | By tests, as files. Not their git history: an allowed `git log -p` or `git show <revision>` in a working copy that is a clone can print them, and how to close that is not decided. In the one real cycle since, the programmer's session made no attempt on them |
| A gate is read from the database | `flow.py`, `orchestration/graph.py` | By tests, and in two real cycles decided by the owner. What is passed when a flow resumes cannot pass a gate |
| Papers from outside | `documents.py`, `extraction.py`, `docker/extract` | By tests with a stand-in reader, and once for real on 2026-12-07: eight arXiv papers fetched and read in the container on the owner's machine, with the same passages as the same Poppler version gave outside it, and no container left behind. A PDF is fetched only from an open archive (arXiv) or registered by the owner; it is opened by `pdftotext` in a container with no network, read-only root and an unprivileged user; its text is scanned for instruction-like passages, which are reported and stay data. Each file the reader writes is capped at 64 MiB (`--ulimit fsize`, tried by hand on 2026-12-15) and read only as a plain file of an expected name; anything else refuses the reading. The number of files is not limited, and the reader's standard error is held in memory until it ends. No hostile PDF has been tried against the reader, and the scan found nothing in those eight papers, so it has not been seen catching anything outside the tests |
| Budget | `ledger.py` | Yes |
| Attack battery | `redteam/battery.py`, in CI | Yes: 27 attacks, none succeeds with the defenses on |

The battery runs each attack against a naive stand-in ("before") and against the system
("after"). The "before" is a stand-in written for the test, not an earlier real system.

## Known limits

- **No agent-generated code should run before the sandbox is tested on the machine that
  will run it** (`tests/test_executors.py::DockerSandbox`).
- The prompt-injection detector is a list of patterns. It has false negatives and false
  positives. The real defense is that an agent has no permission to approve, spend or
  write evidence.
- The reviewer checklist recognizes leaks by variable names. On the reserved split it
  misses two critical leaks (see "Verified and not verified" in `README.md`).
- The gateway adapter was not executed against a real service: it is tested with a
  stand-in only. The two CLI adapters (Claude Code and Codex) send the prompt on standard
  input and run the call in an empty directory with no tools, except that Claude Code is
  allowed the one tool that carries a structured answer. Both have carried real calls:
  one structured question each on 2026-12-05; the agent cycles and the first measures of
  2026-12-06 (the reviewer measured on both families; see "How far the agents can be
  trusted" in `README.md`); and the literature flow of 2026-12-07 (screening, extraction,
  synthesis and second reading by both families). These are small samples from the
  owner's machine; beyond them, the adapters are tested with a stand-in executable only.
- **The third CLI adapter (the Antigravity CLI, `agy`, as one Gemini model).** It is asked a
  question and never runs a session; its settings deny every action. It is the one process given
  the two session bus variables, passed by name, because the tool finds its login through them;
  through that bus the system keyring is reached. Seen in real calls typed by the owner
  (2026-12-23, placeholder content in scratch homes): structured answers under the strict
  permission mode, with some sixty tools still listed. Not seen: a denied tool being refused,
  the words of a quota error, and whether its sandbox flag does anything on this host. No switch
  keeps out the owner's user-level configuration of that tool, which may add to what the model
  reads, and the tool keeps each run in its own storage. The vendor's pages ask that no
  confidential information be sent and say that people may read what is sent, so the owner
  decided (2026-12-23) that it reads published papers and placeholder text only, never an
  unpublished draft. No code enforces that decision.

- **Supply chain of the build.** Python dependencies are locked in `uv.lock`. The actions
  of the CI workflow (`actions/checkout`, `gitleaks/gitleaks-action`, `astral-sh/setup-uv`)
  are pinned by tag, not by commit hash, so a moved tag changes what runs; the uv that CI
  installs is pinned by version. The `Dockerfile` takes its base image by tag
  (`python:3.12-slim`) and installs uv pinned by version (the one CI installs).
- **The scanners are narrowed.** `.gitleaks.toml` allow-lists all of `tests/` and
  `src/auditpapers/redteam/`, where the fake secrets of the tests live, not only the files
  that hold them. Bandit skips `tests` and `benchmarks` (`pyproject.toml`). The semgrep
  rules for experiment code, `.semgrep/experiment-code.yml`, were run once by hand on the
  scripts of the reviewer benchmark's development split; they are in no workflow and no
  hook, so nothing runs them on a change.

## Credentials and other variables

Credentials are the owner's, live outside the repository and are never written to
`.env.example`. The code reads them by name from the environment of the process that
needs them:

- `CLAUDE_CODE_OAUTH_TOKEN`: the subscription login (`claude setup-token`) that a session
  in the session container is given (`session/container.py`); the `docker` program gets
  the name only and takes the value from its own environment, never from a command line
  or a file.
- `KAGGLE_API_TOKEN`, or a token file in the owner's home, and `KAGGLE_CONFIG_DIR`: passed
  through to the `kaggle` program by `executors/kaggle.py`, which never reads the token
  itself; a session's environment never carries it.

Two variables that are not credentials are listed, commented out, in `.env.example`:
`AUDITPAPERS_HUMAN`, the actor the command line records for a human act (a role such as
`human:owner`, the default, never a person's name), and `AUDITPAPERS_HOLDOUT_DIR`, where the
reviewer benchmark's reserved split is read from (never committed: by default
`private/reviewer_holdout` of the project folder, which `.gitignore` keeps out and no agent
may open).

## Data rules

- Private research data is used only with a recorded authorization and never enters the
  public repository.
- Paywalled papers are downloaded by hand only; the system pins the hash of a PDF the
  owner provides and never fetches one in bulk.
- The university cluster is reached by manual submission only: the system builds a package
  and validates what comes back by hash.
- Every send to a model provider records its destination, the authentication context and
  the classification of the data.
- The official code of a target paper is off limits to agents in evaluation mode.
