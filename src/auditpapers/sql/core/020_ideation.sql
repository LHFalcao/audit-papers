-- Ideation (phase 2 of a new-method article; proposal of 2026-12-21, G11 to G14): what the
-- article would contribute, written by the owner or proposed by the ideator, and what each
-- idea rests on. Additive: no existing table, view or row is changed.
--
--   idea        one idea: the contribution in one sentence, the result that would refute it,
--               who wrote it
--   idea_basis  ties an idea to a statement of the review or to a paper of the project, with
--               one line saying why
--
-- An idea is never edited: other words are another row. The owner's decision is not here: it
-- is a row of `decision` on the idea, written when he decides the request of gate 1 on it or
-- when he rejects an idea he never sent to the gate. An idea may rest on nothing.

CREATE TABLE idea (
  id           TEXT PRIMARY KEY,
  project_id   TEXT NOT NULL REFERENCES project(id),
  contribution TEXT NOT NULL CHECK (length(trim(contribution)) > 0),
  refuted_if   TEXT NOT NULL CHECK (length(trim(refuted_if)) > 0),
  -- ideas.fingerprint of the contribution: its words in the order they were written, without
  -- case, accents, punctuation and articles. Computed by code; the guards only compare it.
  fingerprint  TEXT NOT NULL CHECK (length(fingerprint) = 64),
  -- The owner and one role write ideas (G11).
  actor        TEXT NOT NULL CHECK (substr(actor, 1, 6) = 'human:' OR actor = 'agent:ideator'),
  source       TEXT NOT NULL CHECK (length(source) > 0),
  run_ref      TEXT,
  created_at   TEXT NOT NULL,
  UNIQUE (project_id, id)
);
CREATE INDEX ix_idea_project ON idea (project_id, created_at, id);
CREATE INDEX ix_idea_fingerprint ON idea (project_id, fingerprint);

CREATE TABLE idea_basis (
  id          TEXT PRIMARY KEY,
  project_id  TEXT NOT NULL REFERENCES project(id),
  idea_id     TEXT NOT NULL,
  -- 'statement' (a claim of the review) or 'paper'. Listed by the guard of each dialect.
  kind        TEXT NOT NULL CHECK (length(kind) > 0),
  record_id   TEXT NOT NULL CHECK (length(record_id) > 0),
  why         TEXT NOT NULL CHECK (length(trim(why)) > 0),
  -- Written by who wrote the idea (guard).
  actor       TEXT NOT NULL CHECK (substr(actor, 1, 6) = 'human:' OR actor = 'agent:ideator'),
  source      TEXT NOT NULL CHECK (length(source) > 0),
  run_ref     TEXT,
  created_at  TEXT NOT NULL,
  UNIQUE (project_id, id),
  UNIQUE (idea_id, kind, record_id),
  FOREIGN KEY (project_id, idea_id) REFERENCES idea (project_id, id)
);
CREATE INDEX ix_idea_basis_idea ON idea_basis (idea_id, id);
CREATE INDEX ix_idea_basis_record ON idea_basis (project_id, kind, record_id);
