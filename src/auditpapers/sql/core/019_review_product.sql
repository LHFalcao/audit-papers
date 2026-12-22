-- The product of a survey (decisions G9 and G10): the counts of a review are records.
--   review_count   one count of one report of a review: a name, a whole number, and the hash of
--                  the state it was counted from. Written by code only (tool:review-report).
--                  The rows of one report share `report`; the newest report of a review is the
--                  one of its row written last.
-- Additive: no existing table or row changes. The guards are in
-- sql/<dialect>/019_review_product_guards.sql, where the guard of migration 013 that lists what
-- a statement may be bound to is replaced, to add the kind 'count'.

CREATE TABLE review_count (
  id           TEXT PRIMARY KEY,
  project_id   TEXT NOT NULL REFERENCES project(id),
  -- The recorded version of the review protocol the papers were counted for.
  protocol_id  TEXT NOT NULL,
  -- One id for every row of one run of `literature report`.
  report       TEXT NOT NULL CHECK (length(report) > 0),
  name         TEXT NOT NULL CHECK (length(name) > 0),
  value        INTEGER NOT NULL CHECK (value >= 0),
  -- The hash of what the counts were read from (review_report.state_sha256).
  state_sha256 TEXT NOT NULL CHECK (length(state_sha256) = 64),
  actor        TEXT NOT NULL CHECK (actor = 'tool:review-report'),
  source       TEXT NOT NULL CHECK (length(source) > 0),
  run_ref      TEXT,
  created_at   TEXT NOT NULL,
  UNIQUE (project_id, id),
  UNIQUE (report, name),
  FOREIGN KEY (project_id, protocol_id) REFERENCES protocol (project_id, id)
);

CREATE INDEX ix_review_count_review ON review_count (project_id, protocol_id, id);
