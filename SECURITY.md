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
| Static check of generated code | `security/static_checks.py` | Yes. It does not replace the sandbox |
| Execution sandbox | `executors/local_docker.py` | Seven escape tests pass in CI and on the owner's machine. Two agent-written models ran in it on 2026-12-06 (no network, read-only root, unprivileged user), once each |
| An agent writes a model, not a pipeline | `agentjob.py`, `agentrun.py` | Yes, by tests, and in two real cycles. The model gets training and validation windows and never the test targets; the table, the metrics and the leak checks are made outside the container |
| The project's own models hidden from agents | `session/policy.py` (`REFERENCE_CODE`) and the generated deny rules | By tests. In the one real cycle since, the programmer's session made no attempt on them |
| A gate is read from the database | `flow.py`, `orchestration/graph.py` | By tests, and in two real cycles decided by the owner. What is passed when a flow resumes cannot pass a gate |
| Papers from outside | `documents.py`, `extraction.py`, `docker/extract` | By tests with a stand-in reader, and once for real on 2026-12-07: eight arXiv papers fetched and read in the container on the owner's machine, with the same passages as the same Poppler version gave outside it, and no container left behind. A PDF is fetched only from an open archive (arXiv) or registered by the owner; it is opened by `pdftotext` in a container with no network, read-only root and an unprivileged user; its text is scanned for instruction-like passages, which are reported and stay data. No hostile PDF has been tried against the reader, and the scan found nothing in those eight papers, so it has not been seen catching anything outside the tests |
| Budget | `ledger.py` | Yes |
| Attack battery | `redteam/battery.py`, in CI | Yes: 19 attacks, none succeeds with the defenses on |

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
- The gateway adapter was not executed against a real service; the Claude Code and
  Codex adapters each answered one real question. The two CLI adapters send the prompt on standard input
  and run the session in an empty directory with no tools, except that Claude Code is
  allowed the one tool that carries a structured answer. Apart from those two real
  calls, this is tested with a stand-in executable only.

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
