# Study of Tars

Project: [fonsecabc/tars](https://github.com/fonsecabc/tars), "self hosted second
brain", MIT license.

**Scope of the reading:** the repository page (README and folder layout), `DECISIONS.md`
(phases 0 to 2 read in full; later phases only in part) and `docs/how-tars-works.md`.
The source code was not read. No Tars code was copied.

## What Tars is

A self-hosted memory server exposed over MCP. The data model has three pieces: entities,
observations with a date ("valid from") and a confidence, and directed relations between
entities, in Postgres with pgvector. Writing stores what was said, verbatim and dated,
with no model summary; the intelligence sits in the read path, which fuses keyword
search, vector search and graph expansion. A nightly routine ("Dream") consolidates,
links, reconciles contradictions by superseding the old fact without deleting it, and
prunes. The author measures retrieval on a public benchmark (LOCOMO) and separates
retrieval hit rate from answer accuracy.

## What was adopted

| Tars idea | Here |
|---|---|
| `DECISIONS.md` as a short record of "decision and reason" | `DECISIONS.md` |
| Migrations in plain SQL, no ORM, to stay close to the database | `sql/core/001_core.sql` |
| Data access separate from the write path, and the write path guarantees an audit row per action | `store.py` (access) and the domain modules; `store.insert` always writes to the log |
| A correction does not delete: the old row is closed and the new one points at it | `metric.supersedes_id`; `consolidation` cites the original observations |
| A mandatory `source` field on every write | Full provenance on every table |
| `AGENTS.md` and `CLAUDE.md` side by side; gitleaks in the repository | Same |
| Verbatim, dated writes, with no summary at write time | `observation` is immutable; `consolidation` summarizes while citing the originals |
| A contradiction resolved by superseding, with history preserved | A corrected metric supersedes the previous one; nothing is deleted |
| Measure the memory with a benchmark before trusting it, and separate retrieval from answering | Same stance: semantic search only comes in with a retrieval benchmark |
| Show the absolute date next to every returned fact | `observed_at` on every observation; the timeline returns the date |

## What was adapted

| Tars idea | Difference here | Reason |
|---|---|---|
| Generic entities and relations | Typed tables (run, metric, claim, decision, lesson) | The four kinds of information need different write rules |
| Bi-temporal history of observations | Immutable dated observations; what changes is the metric, by supersession | Here the question is "which number backed the claim", not "what was true at T" |
| Recoverable soft delete | Evidence is never deleted; it is marked stale with the reason | Audit |
| Integration tests against a real Postgres | Tests on SQLite, Postgres as the target | Run with no external service (proposal P-01) |

## What was avoided

| Tars idea | Why not |
|---|---|
| Open vocabulary: an unknown type or predicate is registered and accepted | Here the relations are four and fixed (`generated`, `uses`, `supports`, `contradicts`). A new predicate would change what lineage means |
| Hybrid search (keyword + vector, rank fusion) from the start | The plan only admits semantic search after a retrieval benchmark. Numbers come from SQL, never from vector search |
| Embeddings in the initial schema | Same reason. Embeddings will be a derived index |
| General-purpose personal memory | The scope here is the experiment and its evidence |
| Automatic nightly consolidation that infers unstated relations and reconciles contradictions by itself | Here an inferred relation would be an interpretation stored as a fact. A contradiction between lessons is only resolved by a human decision |
| Strengthening and forgetting by frequency ("trivia fades") | Evidence does not lose weight with time or gain it by repetition |
| A persona with an "honesty dial" as the abstention mechanism | Abstention here comes from a rule in code: with no current metric, the claim is refuted |

## Pending

Read the rest of `DECISIONS.md` and the `core` package, and revise this page.
