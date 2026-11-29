-- audit.papers core schema.
-- Portable DDL: runs unchanged on SQLite (development, tests, CI) and on
-- PostgreSQL (production). Conventions: text ids, ISO-8601 UTC timestamps
-- stored as TEXT, JSON stored as TEXT.
--
-- Every table carries provenance: actor (who), source (derived from what),
-- run_ref (which execution) and created_at (when). The write path refuses
-- rows without it and the NOT NULL / CHECK constraints are the second line.
--
-- The four kinds of information live in different tables and never merge:
--   original evidence      -> artifact, metric
--   proposed interpretation-> claim
--   human decision         -> decision
--   reusable lesson        -> lesson
-- Approving a claim inserts a decision. It never rewrites the claim.

CREATE TABLE project (
  id          TEXT PRIMARY KEY,
  name        TEXT NOT NULL UNIQUE,
  status      TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active','paused','archived')),
  actor       TEXT NOT NULL CHECK (length(actor) > 0),
  source      TEXT NOT NULL CHECK (length(source) > 0),
  run_ref     TEXT,
  created_at  TEXT NOT NULL
);

CREATE TABLE dataset (
  id          TEXT PRIMARY KEY,
  project_id  TEXT NOT NULL REFERENCES project(id),
  name        TEXT NOT NULL,
  kind        TEXT NOT NULL CHECK (kind IN ('real','synthetic')),
  sha256      TEXT NOT NULL,
  license     TEXT NOT NULL,
  origin      TEXT NOT NULL,
  split_json  TEXT NOT NULL,
  actor       TEXT NOT NULL CHECK (length(actor) > 0),
  source      TEXT NOT NULL CHECK (length(source) > 0),
  run_ref     TEXT,
  created_at  TEXT NOT NULL,
  UNIQUE (project_id, sha256)
);

CREATE TABLE protocol (
  id          TEXT PRIMARY KEY,
  project_id  TEXT NOT NULL REFERENCES project(id),
  name        TEXT NOT NULL,
  version     TEXT NOT NULL,
  sha256      TEXT NOT NULL,
  signed      INTEGER NOT NULL DEFAULT 0 CHECK (signed IN (0,1)),
  body_json   TEXT NOT NULL,
  actor       TEXT NOT NULL CHECK (length(actor) > 0),
  source      TEXT NOT NULL CHECK (length(source) > 0),
  run_ref     TEXT,
  created_at  TEXT NOT NULL,
  UNIQUE (project_id, sha256)
);

CREATE TABLE experiment (
  id          TEXT PRIMARY KEY,
  project_id  TEXT NOT NULL REFERENCES project(id),
  name        TEXT NOT NULL,
  protocol_id TEXT NOT NULL REFERENCES protocol(id),
  branch      TEXT,
  actor       TEXT NOT NULL CHECK (length(actor) > 0),
  source      TEXT NOT NULL CHECK (length(source) > 0),
  run_ref     TEXT,
  created_at  TEXT NOT NULL
);

CREATE TABLE model (
  id          TEXT PRIMARY KEY,
  project_id  TEXT NOT NULL REFERENCES project(id),
  name        TEXT NOT NULL,
  role        TEXT NOT NULL CHECK (role IN ('paper','baseline','ablation')),
  config_json TEXT NOT NULL,
  actor       TEXT NOT NULL CHECK (length(actor) > 0),
  source      TEXT NOT NULL CHECK (length(source) > 0),
  run_ref     TEXT,
  created_at  TEXT NOT NULL
);

CREATE TABLE run (
  id               TEXT PRIMARY KEY,
  project_id       TEXT NOT NULL REFERENCES project(id),
  experiment_id    TEXT NOT NULL REFERENCES experiment(id),
  model_id         TEXT NOT NULL REFERENCES model(id),
  dataset_id       TEXT NOT NULL REFERENCES dataset(id),
  status           TEXT NOT NULL CHECK (status IN ('running','completed','failed','cancelled')),
  seed             INTEGER NOT NULL,
  config_json      TEXT NOT NULL,
  config_sha256    TEXT NOT NULL,
  code_commit      TEXT,
  code_tree_sha256 TEXT NOT NULL,
  code_dirty       INTEGER NOT NULL CHECK (code_dirty IN (0,1)),
  env_json         TEXT NOT NULL,
  executor         TEXT NOT NULL,
  started_at       TEXT NOT NULL,
  finished_at      TEXT,
  actor            TEXT NOT NULL CHECK (length(actor) > 0),
  source           TEXT NOT NULL CHECK (length(source) > 0),
  run_ref          TEXT,
  created_at       TEXT NOT NULL
);

-- Original evidence. Immutable except for the staleness flag.
CREATE TABLE artifact (
  id           TEXT PRIMARY KEY,
  project_id   TEXT NOT NULL REFERENCES project(id),
  run_id       TEXT REFERENCES run(id),
  kind         TEXT NOT NULL CHECK (kind IN
               ('predictions','figure','report','log','model','dataset','paper','package','spec','review')),
  uri          TEXT NOT NULL,
  sha256       TEXT NOT NULL,
  format       TEXT NOT NULL,
  bytes        INTEGER NOT NULL,
  stale        INTEGER NOT NULL DEFAULT 0 CHECK (stale IN (0,1)),
  stale_reason TEXT,
  actor        TEXT NOT NULL CHECK (length(actor) > 0),
  source       TEXT NOT NULL CHECK (length(source) > 0),
  run_ref      TEXT,
  created_at   TEXT NOT NULL
);

-- Original evidence. A correction never edits a row: it inserts a new row
-- that supersedes the old one, so "what was believed at time T" stays queryable.
CREATE TABLE metric (
  id                      TEXT PRIMARY KEY,
  project_id              TEXT NOT NULL REFERENCES project(id),
  run_id                  TEXT NOT NULL REFERENCES run(id),
  predictions_artifact_id TEXT NOT NULL REFERENCES artifact(id),
  name                    TEXT NOT NULL,
  value                   REAL NOT NULL,
  scale                   TEXT NOT NULL,
  n_obs                   INTEGER NOT NULL,
  formula_ref             TEXT NOT NULL,
  formula_sha256          TEXT NOT NULL,
  status                  TEXT NOT NULL DEFAULT 'current' CHECK (status IN ('current','superseded')),
  supersedes_id           TEXT REFERENCES metric(id),
  correction_reason       TEXT,
  actor                   TEXT NOT NULL CHECK (length(actor) > 0),
  source                  TEXT NOT NULL CHECK (length(source) > 0),
  run_ref                 TEXT,
  created_at              TEXT NOT NULL
);

-- Proposed interpretation. 'assessment' is what the evidence review says
-- (devil's advocate), not a human decision.
CREATE TABLE claim (
  id            TEXT PRIMARY KEY,
  project_id    TEXT NOT NULL REFERENCES project(id),
  experiment_id TEXT REFERENCES experiment(id),
  text          TEXT NOT NULL,
  assessment    TEXT NOT NULL DEFAULT 'proposed'
                CHECK (assessment IN ('proposed','supported','weak','refuted')),
  stale         INTEGER NOT NULL DEFAULT 0 CHECK (stale IN (0,1)),
  stale_reason  TEXT,
  actor         TEXT NOT NULL CHECK (length(actor) > 0),
  source        TEXT NOT NULL CHECK (length(source) > 0),
  run_ref       TEXT,
  created_at    TEXT NOT NULL
);

CREATE TABLE claim_evidence (
  id          TEXT PRIMARY KEY,
  project_id  TEXT NOT NULL REFERENCES project(id),
  claim_id    TEXT NOT NULL REFERENCES claim(id),
  metric_id   TEXT REFERENCES metric(id),
  artifact_id TEXT REFERENCES artifact(id),
  relation    TEXT NOT NULL CHECK (relation IN ('supports','contradicts')),
  actor       TEXT NOT NULL CHECK (length(actor) > 0),
  source      TEXT NOT NULL CHECK (length(source) > 0),
  run_ref     TEXT,
  created_at  TEXT NOT NULL,
  CHECK (metric_id IS NOT NULL OR artifact_id IS NOT NULL)
);

-- Human decision. Only humans write here.
CREATE TABLE decision (
  id             TEXT PRIMARY KEY,
  project_id     TEXT NOT NULL REFERENCES project(id),
  subject_type   TEXT NOT NULL,
  subject_id     TEXT NOT NULL,
  subject_sha256 TEXT,
  verdict        TEXT NOT NULL CHECK (verdict IN ('approved','rejected','deferred','not_applicable')),
  rationale      TEXT,
  approval_id    TEXT,
  actor          TEXT NOT NULL CHECK (actor LIKE 'human:%'),
  source         TEXT NOT NULL CHECK (length(source) > 0),
  run_ref        TEXT,
  created_at     TEXT NOT NULL
);

-- Reusable lesson (procedural memory). Valid only after a human approves it.
CREATE TABLE lesson (
  id            TEXT PRIMARY KEY,
  scope         TEXT NOT NULL CHECK (scope IN ('project','global')),
  project_id    TEXT REFERENCES project(id),
  text          TEXT NOT NULL,
  conditions    TEXT NOT NULL,
  evidence_json TEXT NOT NULL,
  version       INTEGER NOT NULL DEFAULT 1,
  status        TEXT NOT NULL DEFAULT 'proposed'
                CHECK (status IN ('proposed','approved','rejected','revoked')),
  in_conflict   INTEGER NOT NULL DEFAULT 0 CHECK (in_conflict IN (0,1)),
  fingerprint   TEXT NOT NULL,
  supersedes_id TEXT REFERENCES lesson(id),
  decided_by    TEXT,
  decided_at    TEXT,
  status_reason TEXT,
  actor         TEXT NOT NULL CHECK (length(actor) > 0),
  source        TEXT NOT NULL CHECK (length(source) > 0),
  run_ref       TEXT,
  created_at    TEXT NOT NULL,
  CHECK (scope = 'global' OR project_id IS NOT NULL)
);

-- Tombstones: a rejected or revoked lesson cannot come back as a summary,
-- a paraphrase or a cached copy.
CREATE TABLE lesson_tombstone (
  fingerprint TEXT NOT NULL,
  scope_key   TEXT NOT NULL,
  lesson_id   TEXT NOT NULL REFERENCES lesson(id),
  tokens_json TEXT NOT NULL,
  actor       TEXT NOT NULL CHECK (length(actor) > 0),
  source      TEXT NOT NULL CHECK (length(source) > 0),
  run_ref     TEXT,
  created_at  TEXT NOT NULL,
  PRIMARY KEY (fingerprint, scope_key)
);

-- Semantic memory: typed relations over a closed vocabulary.
CREATE TABLE relation (
  id          TEXT PRIMARY KEY,
  project_id  TEXT NOT NULL REFERENCES project(id),
  src_type    TEXT NOT NULL,
  src_id      TEXT NOT NULL,
  predicate   TEXT NOT NULL CHECK (predicate IN ('generated','uses','supports','contradicts')),
  dst_type    TEXT NOT NULL,
  dst_id      TEXT NOT NULL,
  actor       TEXT NOT NULL CHECK (length(actor) > 0),
  source      TEXT NOT NULL CHECK (length(source) > 0),
  run_ref     TEXT,
  created_at  TEXT NOT NULL
);

-- Episodic memory: literal, dated observations. Append-only.
CREATE TABLE observation (
  id          TEXT PRIMARY KEY,
  project_id  TEXT NOT NULL REFERENCES project(id),
  text        TEXT NOT NULL,
  observed_at TEXT NOT NULL,
  actor       TEXT NOT NULL CHECK (length(actor) > 0),
  source      TEXT NOT NULL CHECK (length(source) > 0),
  run_ref     TEXT,
  created_at  TEXT NOT NULL
);

-- Consolidation summarizes observations without deleting them.
CREATE TABLE consolidation (
  id                   TEXT PRIMARY KEY,
  project_id           TEXT NOT NULL REFERENCES project(id),
  summary              TEXT NOT NULL,
  observation_ids_json TEXT NOT NULL,
  actor                TEXT NOT NULL CHECK (length(actor) > 0),
  source               TEXT NOT NULL CHECK (length(source) > 0),
  run_ref              TEXT,
  created_at           TEXT NOT NULL
);

-- What depends on what, for staleness propagation.
CREATE TABLE dependency (
  id              TEXT PRIMARY KEY,
  project_id      TEXT NOT NULL REFERENCES project(id),
  dependent_type  TEXT NOT NULL,
  dependent_id    TEXT NOT NULL,
  depends_on_type TEXT NOT NULL,
  depends_on_id   TEXT NOT NULL,
  actor           TEXT NOT NULL CHECK (length(actor) > 0),
  source          TEXT NOT NULL CHECK (length(source) > 0),
  run_ref         TEXT,
  created_at      TEXT NOT NULL
);

-- Every statistical analysis attempted, confirmatory or exploratory.
CREATE TABLE analysis (
  id              TEXT PRIMARY KEY,
  project_id      TEXT NOT NULL REFERENCES project(id),
  experiment_id   TEXT REFERENCES experiment(id),
  kind            TEXT NOT NULL CHECK (kind IN ('confirmatory','exploratory')),
  test            TEXT NOT NULL,
  design_json     TEXT NOT NULL,
  result_json     TEXT NOT NULL,
  protocol_sha256 TEXT NOT NULL,
  deviation       TEXT,
  actor           TEXT NOT NULL CHECK (length(actor) > 0),
  source          TEXT NOT NULL CHECK (length(source) > 0),
  run_ref         TEXT,
  created_at      TEXT NOT NULL,
  CHECK (kind = 'confirmatory' OR deviation IS NOT NULL)
);

-- Approval gates. The approval is bound to the exact artifact bundle.
CREATE TABLE approval (
  id                 TEXT PRIMARY KEY,
  project_id         TEXT NOT NULL REFERENCES project(id),
  gate               INTEGER NOT NULL CHECK (gate BETWEEN 1 AND 6),
  action             TEXT NOT NULL,
  subject_type       TEXT NOT NULL,
  subject_id         TEXT NOT NULL,
  bundle_json        TEXT NOT NULL,
  bundle_sha256      TEXT NOT NULL,
  max_budget_usd     REAL NOT NULL CHECK (max_budget_usd >= 0),
  estimated_cost_usd REAL NOT NULL DEFAULT 0 CHECK (estimated_cost_usd >= 0),
  protocol_sha256    TEXT NOT NULL,
  requested_by       TEXT NOT NULL,
  state              TEXT NOT NULL CHECK (state IN
                     ('waiting','rejected','approved','executing','failed','cancelled','completed')),
  state_reason       TEXT,
  decided_by         TEXT,
  decided_at         TEXT,
  review_seconds     REAL,
  idempotency_key    TEXT NOT NULL UNIQUE,
  actor              TEXT NOT NULL CHECK (length(actor) > 0),
  source             TEXT NOT NULL CHECK (length(source) > 0),
  run_ref            TEXT,
  created_at         TEXT NOT NULL
);

CREATE TABLE approval_event (
  id          TEXT PRIMARY KEY,
  approval_id TEXT NOT NULL REFERENCES approval(id),
  from_state  TEXT,
  to_state    TEXT NOT NULL,
  reason      TEXT,
  actor       TEXT NOT NULL CHECK (length(actor) > 0),
  source      TEXT NOT NULL CHECK (length(source) > 0),
  run_ref     TEXT,
  created_at  TEXT NOT NULL
);

-- One row per intended remote submission. The row is written before the
-- executor is called, so a crash after the send is reconciled, not resent.
CREATE TABLE submission (
  id              TEXT PRIMARY KEY,
  project_id      TEXT NOT NULL REFERENCES project(id),
  approval_id     TEXT NOT NULL REFERENCES approval(id),
  idempotency_key TEXT NOT NULL UNIQUE,
  executor        TEXT NOT NULL,
  remote_job_id   TEXT,
  state           TEXT NOT NULL CHECK (state IN
                  ('intent','submitted','running','completed','failed','cancelled')),
  result_json     TEXT,
  updated_at      TEXT NOT NULL,
  actor           TEXT NOT NULL CHECK (length(actor) > 0),
  source          TEXT NOT NULL CHECK (length(source) > 0),
  run_ref         TEXT,
  created_at      TEXT NOT NULL
);

-- Work waiting to run. Order: priority (higher first), then age. Only approved work enters.
CREATE TABLE queue_item (
  id           TEXT PRIMARY KEY,
  project_id   TEXT NOT NULL REFERENCES project(id),
  approval_id  TEXT NOT NULL UNIQUE REFERENCES approval(id),
  priority     INTEGER NOT NULL DEFAULT 0,
  state        TEXT NOT NULL DEFAULT 'queued' CHECK (state IN ('queued','started','done','cancelled')),
  state_reason TEXT,
  updated_at   TEXT NOT NULL,
  actor        TEXT NOT NULL CHECK (length(actor) > 0),
  source       TEXT NOT NULL CHECK (length(source) > 0),
  run_ref      TEXT,
  created_at   TEXT NOT NULL
);

-- Append-only, hash-chained audit log. Holds references and hashes, not content.
CREATE TABLE audit_log (
  seq          INTEGER PRIMARY KEY,
  ts           TEXT NOT NULL,
  actor        TEXT NOT NULL,
  action       TEXT NOT NULL,
  subject_type TEXT NOT NULL,
  subject_id   TEXT NOT NULL,
  project_id   TEXT,
  details_json TEXT NOT NULL,
  prev_hash    TEXT NOT NULL,
  entry_hash   TEXT NOT NULL UNIQUE
);

-- Cost ledger. Subscription usage, incremental API spend and GPU minutes
-- are separate billing kinds and are never summed into one number.
CREATE TABLE cost_entry (
  id            TEXT PRIMARY KEY,
  project_id    TEXT REFERENCES project(id),
  experiment_id TEXT,
  run_id        TEXT,
  agent         TEXT NOT NULL,
  provider      TEXT NOT NULL,
  model         TEXT,
  billing       TEXT NOT NULL CHECK (billing IN ('subscription','api','gpu')),
  tokens_in     INTEGER NOT NULL DEFAULT 0,
  tokens_out    INTEGER NOT NULL DEFAULT 0,
  usd           REAL NOT NULL DEFAULT 0 CHECK (usd >= 0),
  gpu_minutes   REAL NOT NULL DEFAULT 0 CHECK (gpu_minutes >= 0),
  call_id       TEXT NOT NULL,
  month         TEXT NOT NULL,
  actor         TEXT NOT NULL CHECK (length(actor) > 0),
  source        TEXT NOT NULL CHECK (length(source) > 0),
  run_ref       TEXT,
  created_at    TEXT NOT NULL
);

CREATE TABLE budget (
  id          TEXT PRIMARY KEY,
  scope       TEXT NOT NULL CHECK (scope IN ('global','project')),
  project_id  TEXT REFERENCES project(id),
  billing     TEXT NOT NULL CHECK (billing IN ('subscription','api','gpu')),
  limit_usd   REAL NOT NULL CHECK (limit_usd >= 0),
  actor       TEXT NOT NULL CHECK (actor LIKE 'human:%'),
  source      TEXT NOT NULL CHECK (length(source) > 0),
  run_ref     TEXT,
  created_at  TEXT NOT NULL
);

-- Anything that fails a data contract lands here instead of in the tables above.
CREATE TABLE quarantine_item (
  id          TEXT PRIMARY KEY,
  project_id  TEXT,
  contract    TEXT NOT NULL,
  errors_json TEXT NOT NULL,
  payload_uri TEXT,
  payload_sha256 TEXT NOT NULL,
  actor       TEXT NOT NULL CHECK (length(actor) > 0),
  source      TEXT NOT NULL CHECK (length(source) > 0),
  run_ref     TEXT,
  created_at  TEXT NOT NULL
);

-- The whole chain behind a claim, in one query:
--   claim -> metric -> formula -> predictions -> run (config, seed, commit) -> dataset hash -> protocol
CREATE VIEW v_claim_lineage AS
SELECT
  c.id   AS claim_id, c.project_id, c.text AS claim_text, c.assessment AS claim_assessment,
  c.stale AS claim_stale, ce.relation,
  m.id   AS metric_id, m.name AS metric_name, m.value AS metric_value, m.status AS metric_status,
  m.scale AS metric_scale, m.n_obs, m.formula_ref, m.formula_sha256,
  a.id   AS predictions_artifact_id, a.uri AS predictions_uri, a.sha256 AS predictions_sha256,
  a.format AS predictions_format,
  r.id   AS run_id, r.seed, r.config_sha256, r.config_json, r.code_commit,
  r.code_tree_sha256, r.code_dirty, r.executor,
  mo.name AS model_name, mo.role AS model_role,
  d.id   AS dataset_id, d.name AS dataset_name, d.kind AS dataset_kind,
  d.sha256 AS dataset_sha256, d.license AS dataset_license, d.origin AS dataset_origin,
  e.id   AS experiment_id, e.name AS experiment_name,
  p.id   AS protocol_id, p.sha256 AS protocol_sha256, p.signed AS protocol_signed
FROM claim c
JOIN claim_evidence ce ON ce.claim_id = c.id
JOIN metric m          ON m.id = ce.metric_id
JOIN artifact a        ON a.id = m.predictions_artifact_id
JOIN run r             ON r.id = m.run_id
JOIN model mo          ON mo.id = r.model_id
JOIN dataset d         ON d.id = r.dataset_id
JOIN experiment e      ON e.id = r.experiment_id
JOIN protocol p        ON p.id = e.protocol_id;

-- The four kinds of information, labelled.
CREATE VIEW v_information AS
SELECT 'evidence' AS info_type, 'metric' AS kind, id, project_id, created_at FROM metric
UNION ALL
SELECT 'evidence', 'artifact', id, project_id, created_at FROM artifact
UNION ALL
SELECT 'interpretation', 'claim', id, project_id, created_at FROM claim
UNION ALL
SELECT 'decision', 'decision', id, project_id, created_at FROM decision
UNION ALL
SELECT 'lesson', 'lesson', id, project_id, created_at FROM lesson;

CREATE INDEX idx_metric_run ON metric(run_id);
CREATE INDEX idx_claim_evidence_claim ON claim_evidence(claim_id);
CREATE INDEX idx_claim_evidence_metric ON claim_evidence(metric_id);
CREATE INDEX idx_dependency_on ON dependency(depends_on_type, depends_on_id);
CREATE INDEX idx_approval_state ON approval(state);
CREATE INDEX idx_cost_month ON cost_entry(month, billing);
