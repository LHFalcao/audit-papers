-- Literature layer: the data model behind "the model does not cite from memory".
-- Additive: no existing table, view or row is changed.
--
--   paper               a work as a registry or a human described it; never written by an agent
--   search_run / _hit   what was asked, where and when, and what came back
--   screening_decision  include, exclude or unsure, per stage; an agent's row is a proposal
--   document / passage  the text that was actually read, in matching form (see literature.py)
--   extraction          one field of one paper, with the verbatim quote it was read from
--   claim_passage       a claim tied to the passage that supports or contradicts it
--   citation_check      the four checks a citation passes before it may be used
--
-- Every reference carries the project, so a row cannot point across projects.

CREATE UNIQUE INDEX uq_claim_scope ON claim(project_id, id);
CREATE UNIQUE INDEX uq_protocol_scope ON protocol(project_id, id);
CREATE UNIQUE INDEX uq_artifact_scope ON artifact(project_id, id);

CREATE TABLE paper (
  id            TEXT PRIMARY KEY,
  project_id    TEXT NOT NULL REFERENCES project(id),
  dedup_key     TEXT NOT NULL CHECK (length(dedup_key) > 0),
  registry      TEXT NOT NULL CHECK (registry IN
                ('crossref','openalex','arxiv','semantic_scholar','manual')),
  doi           TEXT,
  arxiv_id      TEXT,
  openalex_id   TEXT,
  title         TEXT NOT NULL CHECK (length(title) > 0),
  year          INTEGER,
  venue         TEXT,
  authors_json  TEXT NOT NULL,
  abstract      TEXT,
  license       TEXT,
  open_access   INTEGER CHECK (open_access IN (0,1)),
  record_json   TEXT NOT NULL,
  record_sha256 TEXT NOT NULL,
  actor         TEXT NOT NULL CHECK (length(actor) > 0),
  source        TEXT NOT NULL CHECK (length(source) > 0),
  run_ref       TEXT,
  created_at    TEXT NOT NULL,
  UNIQUE (project_id, dedup_key),
  UNIQUE (project_id, id),
  -- A bibliographic record comes from a registry response or from a human. Never from a model.
  CHECK (actor NOT LIKE 'agent:%'),
  CHECK (registry <> 'manual' OR actor LIKE 'human:%')
);

CREATE TABLE search_run (
  id              TEXT PRIMARY KEY,
  project_id      TEXT NOT NULL REFERENCES project(id),
  protocol_id     TEXT NOT NULL,
  -- What the search tool saw on disk when it ran: no search before the protocol is signed.
  protocol_signed INTEGER NOT NULL CHECK (protocol_signed = 1),
  registry        TEXT NOT NULL CHECK (registry IN
                  ('crossref','openalex','arxiv','semantic_scholar')),
  query           TEXT NOT NULL CHECK (length(query) > 0),
  filters_json    TEXT NOT NULL,
  executed_at     TEXT NOT NULL,
  n_hits          INTEGER NOT NULL CHECK (n_hits >= 0),
  response_sha256 TEXT NOT NULL,
  response_uri    TEXT,
  actor           TEXT NOT NULL CHECK (length(actor) > 0),
  source          TEXT NOT NULL CHECK (length(source) > 0),
  run_ref         TEXT,
  created_at      TEXT NOT NULL,
  UNIQUE (project_id, id),
  FOREIGN KEY (project_id, protocol_id) REFERENCES protocol (project_id, id),
  CHECK (actor NOT LIKE 'agent:%')
);

CREATE TABLE search_hit (
  id            TEXT PRIMARY KEY,
  project_id    TEXT NOT NULL REFERENCES project(id),
  search_run_id TEXT NOT NULL,
  paper_id      TEXT NOT NULL,
  hit_rank      INTEGER NOT NULL CHECK (hit_rank >= 1),
  actor         TEXT NOT NULL CHECK (length(actor) > 0),
  source        TEXT NOT NULL CHECK (length(source) > 0),
  run_ref       TEXT,
  created_at    TEXT NOT NULL,
  UNIQUE (search_run_id, paper_id),
  FOREIGN KEY (project_id, search_run_id) REFERENCES search_run (project_id, id),
  FOREIGN KEY (project_id, paper_id) REFERENCES paper (project_id, id),
  CHECK (actor NOT LIKE 'agent:%')
);

CREATE TABLE screening_decision (
  id          TEXT PRIMARY KEY,
  project_id  TEXT NOT NULL REFERENCES project(id),
  protocol_id TEXT NOT NULL,
  paper_id    TEXT NOT NULL,
  stage       TEXT NOT NULL CHECK (stage IN ('title_abstract','full_text')),
  verdict     TEXT NOT NULL CHECK (verdict IN ('include','exclude','unsure')),
  criterion   TEXT,
  rationale   TEXT,
  actor       TEXT NOT NULL CHECK (length(actor) > 0),
  source      TEXT NOT NULL CHECK (length(source) > 0),
  run_ref     TEXT,
  created_at  TEXT NOT NULL,
  FOREIGN KEY (project_id, protocol_id) REFERENCES protocol (project_id, id),
  FOREIGN KEY (project_id, paper_id) REFERENCES paper (project_id, id),
  -- An exclusion names the pre-registered criterion it applies.
  CHECK (verdict <> 'exclude' OR (criterion IS NOT NULL AND length(criterion) > 0))
);

CREATE TABLE document (
  id          TEXT PRIMARY KEY,
  project_id  TEXT NOT NULL REFERENCES project(id),
  paper_id    TEXT NOT NULL,
  artifact_id TEXT,
  version     TEXT NOT NULL CHECK (length(version) > 0),
  access      TEXT NOT NULL CHECK (access IN ('open','manual')),
  license     TEXT,
  extractor   TEXT NOT NULL CHECK (length(extractor) > 0),
  text_uri    TEXT,
  text_sha256 TEXT NOT NULL,
  n_chars     INTEGER NOT NULL CHECK (n_chars > 0),
  n_passages  INTEGER NOT NULL CHECK (n_passages > 0),
  actor       TEXT NOT NULL CHECK (length(actor) > 0),
  source      TEXT NOT NULL CHECK (length(source) > 0),
  run_ref     TEXT,
  created_at  TEXT NOT NULL,
  UNIQUE (project_id, paper_id, text_sha256),
  UNIQUE (project_id, id),
  FOREIGN KEY (project_id, paper_id) REFERENCES paper (project_id, id),
  FOREIGN KEY (project_id, artifact_id) REFERENCES artifact (project_id, id),
  CHECK (actor NOT LIKE 'agent:%')
);

CREATE TABLE passage (
  id          TEXT PRIMARY KEY,
  project_id  TEXT NOT NULL REFERENCES project(id),
  document_id TEXT NOT NULL,
  ordinal     INTEGER NOT NULL CHECK (ordinal >= 0),
  page        INTEGER,
  char_start  INTEGER NOT NULL CHECK (char_start >= 0),
  char_end    INTEGER NOT NULL,
  text        TEXT NOT NULL CHECK (length(text) > 0),
  text_sha256 TEXT NOT NULL,
  actor       TEXT NOT NULL CHECK (length(actor) > 0),
  source      TEXT NOT NULL CHECK (length(source) > 0),
  run_ref     TEXT,
  created_at  TEXT NOT NULL,
  UNIQUE (document_id, ordinal),
  UNIQUE (project_id, id),
  FOREIGN KEY (project_id, document_id) REFERENCES document (project_id, id),
  CHECK (char_end > char_start),
  CHECK (actor NOT LIKE 'agent:%')
);

CREATE TABLE extraction (
  id          TEXT PRIMARY KEY,
  project_id  TEXT NOT NULL REFERENCES project(id),
  protocol_id TEXT NOT NULL,
  paper_id    TEXT NOT NULL,
  field       TEXT NOT NULL CHECK (length(field) > 0),
  reported    INTEGER NOT NULL CHECK (reported IN (0,1)),
  value_json  TEXT,
  passage_id  TEXT,
  quote       TEXT,
  actor       TEXT NOT NULL CHECK (length(actor) > 0),
  source      TEXT NOT NULL CHECK (length(source) > 0),
  run_ref     TEXT,
  created_at  TEXT NOT NULL,
  FOREIGN KEY (project_id, protocol_id) REFERENCES protocol (project_id, id),
  FOREIGN KEY (project_id, paper_id) REFERENCES paper (project_id, id),
  FOREIGN KEY (project_id, passage_id) REFERENCES passage (project_id, id),
  -- A value read from a paper always carries the passage and the words it was read from.
  -- "The paper does not report this" carries neither a value nor a quote.
  CHECK ((reported = 1 AND value_json IS NOT NULL AND passage_id IS NOT NULL
          AND quote IS NOT NULL AND length(quote) > 0)
      OR (reported = 0 AND value_json IS NULL AND passage_id IS NULL AND quote IS NULL))
);

CREATE TABLE claim_passage (
  id          TEXT PRIMARY KEY,
  project_id  TEXT NOT NULL REFERENCES project(id),
  claim_id    TEXT NOT NULL,
  passage_id  TEXT NOT NULL,
  relation    TEXT NOT NULL CHECK (relation IN ('supports','contradicts')),
  quote       TEXT NOT NULL CHECK (length(quote) >= 20),
  actor       TEXT NOT NULL CHECK (length(actor) > 0),
  source      TEXT NOT NULL CHECK (length(source) > 0),
  run_ref     TEXT,
  created_at  TEXT NOT NULL,
  UNIQUE (claim_id, passage_id, quote),
  UNIQUE (project_id, id),
  FOREIGN KEY (project_id, claim_id) REFERENCES claim (project_id, id),
  FOREIGN KEY (project_id, passage_id) REFERENCES passage (project_id, id),
  CHECK (actor NOT LIKE 'agent:%')
);

CREATE TABLE citation_check (
  id               TEXT PRIMARY KEY,
  project_id       TEXT NOT NULL REFERENCES project(id),
  claim_passage_id TEXT NOT NULL,
  -- 1 the reference exists; 2 it is the right version; 3 the passage was located;
  -- 4 the passage supports the claim.
  level            INTEGER NOT NULL CHECK (level BETWEEN 1 AND 4),
  outcome          TEXT NOT NULL CHECK (outcome IN ('pass','fail')),
  method           TEXT NOT NULL CHECK (length(method) > 0),
  details_json     TEXT NOT NULL,
  actor            TEXT NOT NULL CHECK (length(actor) > 0),
  source           TEXT NOT NULL CHECK (length(source) > 0),
  run_ref          TEXT,
  created_at       TEXT NOT NULL,
  FOREIGN KEY (project_id, claim_passage_id) REFERENCES claim_passage (project_id, id),
  CHECK (actor NOT LIKE 'agent:%'),
  CHECK (method <> 'human-judgment' OR actor LIKE 'human:%')
);

-- From a claim back to the words, the document, the version and the registry record.
CREATE VIEW v_claim_sources AS
SELECT
  c.id   AS claim_id, c.project_id, c.text AS claim_text, c.assessment AS claim_assessment,
  c.stale AS claim_stale,
  cp.id  AS claim_passage_id, cp.relation, cp.quote,
  ps.id  AS passage_id, ps.ordinal AS passage_ordinal, ps.page AS passage_page,
  ps.text_sha256 AS passage_sha256,
  d.id   AS document_id, d.version AS document_version, d.access AS document_access,
  d.extractor, d.text_uri AS document_uri, d.text_sha256 AS document_sha256,
  p.id   AS paper_id, p.title AS paper_title, p.year AS paper_year, p.doi, p.arxiv_id,
  p.registry, p.record_sha256, p.license AS paper_license
FROM claim c
JOIN claim_passage cp ON cp.claim_id = c.id
JOIN passage ps       ON ps.id = cp.passage_id
JOIN document d       ON d.id = ps.document_id
JOIN paper p          ON p.id = d.paper_id;

CREATE INDEX idx_search_hit_paper ON search_hit(paper_id);
CREATE INDEX idx_screening_paper ON screening_decision(paper_id, stage);
CREATE INDEX idx_document_paper ON document(paper_id);
CREATE INDEX idx_extraction_paper ON extraction(paper_id, field);
CREATE INDEX idx_claim_passage_claim ON claim_passage(claim_id);
CREATE INDEX idx_citation_check_link ON citation_check(claim_passage_id, level);
