-- The internal review of a manuscript (phase 9): who read which build through which lens, what
-- each reading said, and what the owner did with each comment.
-- Additive: no existing table, view or row is changed.
--
--   manuscript_review   one reading: one profile, run on one model family, read one build
--   review_comment      one comment of a reading, on one thing of that build, as a proposal
--   comment_resolution  the owner's answer to one comment: fix, a stated limitation, or rejected
--
-- A reading that found nothing is a row with no comment: "read and found nothing" is told apart
-- from "never read". A comment the code refused (it pointed at nothing of the build) is kept in
-- the reading that made it, in refused_json, and is no comment.
-- The lists (profiles, severities, what a comment points at, resolutions) are triggers in
-- sql/<dialect>/016_internal_review_guards.sql, not inline checks SQLite cannot drop.

CREATE TABLE manuscript_review (
  id            TEXT PRIMARY KEY,
  project_id    TEXT NOT NULL REFERENCES project(id),
  manuscript_id TEXT NOT NULL,
  build_id      TEXT NOT NULL,
  profile       TEXT NOT NULL CHECK (length(profile) > 0),
  -- The judge: the provider that answered, its model, and the model family it declares.
  provider      TEXT NOT NULL CHECK (length(provider) > 0),
  model         TEXT NOT NULL CHECK (length(model) > 0),
  family        TEXT NOT NULL CHECK (length(family) > 0),
  -- What the reading said of the text as a whole, in the judge's words.
  summary       TEXT NOT NULL CHECK (length(trim(summary)) > 0),
  -- The comments code refused, each with why. '[]' when none was.
  refused_json  TEXT NOT NULL CHECK (length(refused_json) > 1),
  actor         TEXT NOT NULL CHECK (substr(actor, 1, 5) = 'tool:'),
  source        TEXT NOT NULL CHECK (length(source) > 0),
  run_ref       TEXT,
  created_at    TEXT NOT NULL,
  UNIQUE (project_id, id),
  UNIQUE (project_id, manuscript_id, build_id, id),
  FOREIGN KEY (project_id, manuscript_id, build_id) REFERENCES manuscript_build (project_id, manuscript_id, id)
);

-- A judge reads a build once: a second reading of the same text is not a second opinion.
CREATE UNIQUE INDEX uq_review_judge ON manuscript_review (build_id, profile, family);
CREATE INDEX ix_review_manuscript ON manuscript_review (project_id, manuscript_id);

CREATE TABLE review_comment (
  id               TEXT PRIMARY KEY,
  project_id       TEXT NOT NULL REFERENCES project(id),
  manuscript_id    TEXT NOT NULL,
  build_id         TEXT NOT NULL,
  review_id        TEXT NOT NULL,
  severity         TEXT NOT NULL CHECK (length(severity) > 0),
  -- What it points at: a statement, a claim, a run, a section or a citation of the build.
  target_kind      TEXT NOT NULL CHECK (length(target_kind) > 0),
  target_id        TEXT NOT NULL CHECK (length(target_id) > 0),
  text             TEXT NOT NULL CHECK (length(trim(text)) > 0),
  -- What would resolve it, and the case in which the text as it stands misleads (ADR-055).
  resolve_by       TEXT NOT NULL CHECK (length(trim(resolve_by)) > 0),
  failure_scenario TEXT NOT NULL CHECK (length(trim(failure_scenario)) > 0),
  actor            TEXT NOT NULL CHECK (substr(actor, 1, 6) = 'agent:'),
  source           TEXT NOT NULL CHECK (length(source) > 0),
  run_ref          TEXT,
  created_at       TEXT NOT NULL,
  UNIQUE (project_id, id),
  -- The comment is of a reading of this build, in this project.
  FOREIGN KEY (project_id, manuscript_id, build_id, review_id)
    REFERENCES manuscript_review (project_id, manuscript_id, build_id, id)
);

CREATE INDEX ix_comment_manuscript ON review_comment (project_id, manuscript_id);
CREATE INDEX ix_comment_review ON review_comment (review_id);

CREATE TABLE comment_resolution (
  id            TEXT PRIMARY KEY,
  project_id    TEXT NOT NULL REFERENCES project(id),
  comment_id    TEXT NOT NULL,
  resolution    TEXT NOT NULL CHECK (length(resolution) > 0),
  -- For a fix: what is to change. For a limitation: the limitation. For a rejection: why.
  reason        TEXT NOT NULL CHECK (length(trim(reason)) > 0),
  -- For a limitation: the statement of the text that states it, when the owner names one.
  statement_id  TEXT,
  actor         TEXT NOT NULL CHECK (substr(actor, 1, 6) = 'human:'),
  source        TEXT NOT NULL CHECK (length(source) > 0),
  run_ref       TEXT,
  created_at    TEXT NOT NULL,
  UNIQUE (project_id, id),
  FOREIGN KEY (project_id, comment_id) REFERENCES review_comment (project_id, id),
  FOREIGN KEY (project_id, statement_id) REFERENCES statement (project_id, id)
);

-- The answer in force is the newest row of a comment: an answer is changed by giving another.
CREATE INDEX ix_resolution_comment ON comment_resolution (comment_id, id);
