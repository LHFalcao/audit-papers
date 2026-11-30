# Security

## Reporting a problem

Open a private security advisory in the repository (GitHub → Security → Report a
vulnerability). Do not open a public issue with exploitation details.

## What protects what

| Layer | Where | Verified here? |
|---|---|---|
| Secrets out of git | `.gitignore`, `.env.example` with no values, gitleaks in pre-commit and CI | gitleaks found no leaks in the scanned history. Ruff and Bandit are required by the reviewed CI workflow |
| Least privilege per actor | `provenance.py` + database guards | Yes, by tests (SQLite) |
| Immutable evidence | SQLite and PostgreSQL guards in `src/auditpapers/sql/` | Exercised on SQLite and PostgreSQL 17. See [delivery status](docs/STATUS.md) |
| Hash-chained, sanitized audit log | `audit.py`, `security/redact.py` | Yes |
| Approval bound to the hash | `approvals.py`, `execution.py` | Yes |
| Delimiting untrusted data in prompts | `security/prompts.py` | Yes. It reduces risk; it is not a barrier |
| Static check of generated code | `security/static_checks.py` | Yes. It does not replace the sandbox |
| Execution sandbox | `executors/local_docker.py` | Seven escape tests pass in CI and on the owner's machine. Not yet with agent-written code |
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
  misses two critical leaks (see `docs/STATUS.md`).
- The Claude Code, Codex and gateway adapters were not executed.

The threat model is in [docs/threat-model.md](docs/threat-model.md) and the data rules
in [docs/data-rules.md](docs/data-rules.md).
