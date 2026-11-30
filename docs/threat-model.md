# Threat model

Partial v1: it covers what was implemented up to the core of stage 5. It must be
reviewed at the end of each stage. The "State" column says whether the defense was
exercised by a test in this repository.

## Assets

| Asset | Why it matters |
|---|---|
| Evidence (predictions, metrics, hashes) | If altered, every conclusion loses its backing |
| Pre-registered protocol | Changing it after seeing the result invalidates the reproduction |
| Human decisions and approvals | They are the only authorization to run and to spend |
| Approved lessons | They enter the context of every agent, in every project |
| Credentials (providers, Kaggle, database) | Cost and access to data |
| Budget | Paid calls and GPU |
| Private research data and paywalled PDFs | Authorization and license restrictions |

## Untrusted inputs

Paper text, dataset READMEs and columns, run logs, language-model output, code written
by agents, files returned from the cluster.

## Trust boundaries

1. **Human ↔ system:** only the human decides, signs the protocol, sets the budget and
   approves a lesson.
2. **Deterministic tool ↔ agent:** tools write evidence; agents only propose.
3. **Orchestration ↔ experiment code:** whoever authorizes and submits runs outside the
   sandbox; experiment code runs inside, with no network and no credentials.
4. **Project ↔ project:** records are isolated per project; only approved lessons are global.
5. **System ↔ external provider:** every send records destination, authentication
   context and data classification.

## Threats and defenses

References: OWASP Top 10 for LLM Applications 2025 (LLMxx), OWASP Agentic AI Threats
(Txx) and MITRE ATLAS.

| Threat | Reference | Defense | State |
|---|---|---|---|
| Instruction hidden in a README, dataset column or log | LLM01; T6; ATLAS AML.T0051 | Delimited block with a random boundary, rule before the data, hits recorded; the agent cannot approve | Tested |
| Content closes its own block and speaks as the system | LLM01 | Random boundary per block; marker neutralized in the content | Tested |
| Secret in a log or error message | LLM02 | Secret filter before writing to the audit log | Tested |
| Reading another project's data | LLM02; T3 | Every query filters by project; agent context is built per project | Tested |
| Private data sent to a provider that trains on content | LLM02 | The router refuses a provider with no declared guarantee and logs the block | Tested with a fake provider |
| Memory write without provenance | LLM04; T1; ATLAS AML.T0020 | Refused in code and by a database constraint | Tested |
| Poisoned lesson approved by the agent itself | LLM04; T1 | Only a human approves; a lesson needs existing evidence | Tested |
| Rejected lesson comes back reworded or through another scope | LLM04 | Tombstones with word comparison | Tested; threshold not calibrated |
| Generated code opens the network, reads the environment or calls a shell | LLM05; T11; ATLAS AML.T0050 | Static check before the gate **and** a sandbox with no network or credentials | Static check tested; sandbox escape tests pass |
| Malformed model output accepted as valid | LLM05 | Schema validation, bounded retries, refusal | Tested |
| Agent approves its own work or writes a decision | LLM06; T3 | Human-only tables; the requester never approves | Tested |
| Old approval reused after a change | LLM06; T7 | Bundle hash, protocol and ceiling checked at execution; approval cancelled | Tested |
| Loop of paid calls | LLM10; T4 | Global and per-project ceilings, deny by default, authorization on every call | Tested |
| Silent fallback to a paid API | LLM10 | Only on quota, with a new authorization and a log entry | Tested |
| Cluster result swapped or tampered with | LLM03 (supply chain) | Returned manifest + hash of every output checked before acceptance | Tested |
| Dataset or PDF swapped at the source | LLM03 | Hash pinned on first use; a mismatch refuses the file | Tested offline |
| Direct edit of a metric or prediction | T1 | Immutability triggers; `lineage verify` recomputes | Tested (SQLite) |
| Temporal leakage in the experiment | scientific integrity | Detector with four checks and planted variants | Tested |
| Reviewer agrees with the author | T7 | Blind review: it gets the specification and the code, never the justification | Tested |

## Not covered today

- **Sandbox escape beyond the seven tests:** network, writes to the code and to the root
  filesystem, host secrets, user, time and memory are tested in CI. Kernel-level escapes,
  GPU passthrough and the behaviour on the owner's machine are not.
- **Dependency supply chain:** dependencies are locked in `uv.lock`; Docker images are not pinned by hash.
- **MCP bridges:** not implemented; each one will open a new boundary.
- **Abuse of Kaggle credentials:** the adapter was not executed.
- **Behaviour of real models under injection:** only deterministic stand-ins were
  tested. The success rate against real models is unknown.
- **PostgreSQL.** Migrations and selected evidence and audit immutability guards ran on PostgreSQL 17 in a disposable schema. Production roles and deployment permissions remain unverified.
