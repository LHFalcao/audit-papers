-- The signed charter of an article, as a record (ADR-061).
-- A project that has one is an article; the newest row of a project is its charter in force.
-- `charter sign` writes the row in the transaction that writes the decision of the signature.
-- The guards are in sql/<dialect>/015_charter_guards.sql.

CREATE TABLE charter (
  id            TEXT PRIMARY KEY,
  project_id    TEXT NOT NULL REFERENCES project(id),
  -- The id written in the charter: the name of the article and of its project.
  name          TEXT NOT NULL CHECK (length(name) > 0),
  version       TEXT NOT NULL CHECK (length(version) > 0),
  -- The hash of the body that was signed, as the lock file and the decision hold it.
  sha256        TEXT NOT NULL CHECK (length(sha256) = 64),
  -- The track: which phases the article goes through (charter.TRACKS).
  article_type  TEXT NOT NULL CHECK (article_type IN ('reproduction', 'new_method', 'survey')),
  body_json     TEXT NOT NULL CHECK (length(body_json) > 1),
  -- The owner's decision that signed this body.
  decision_id   TEXT NOT NULL REFERENCES decision(id),
  actor         TEXT NOT NULL CHECK (substr(actor, 1, 6) = 'human:'),
  source        TEXT NOT NULL CHECK (length(source) > 0),
  run_ref       TEXT,
  created_at    TEXT NOT NULL,
  UNIQUE (project_id, sha256)
);

CREATE INDEX charter_of_project ON charter (project_id, created_at);
