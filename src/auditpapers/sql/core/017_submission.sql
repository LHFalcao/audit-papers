-- Submission of an article to a venue (phase 10).
--   keep_out_list     the terms the texts of the article must not hold, as a record: the hash of
--                     the owner's file and where its copy is under the home. Never a term. The
--                     row recorded last is the list in force (manuscript choice M-11, option c).
--   venue_submission  the owner's record that he submitted one bundle of one build to the venue,
--                     by hand. The system prepares and checks the bundle; it never submits.
-- A bundle is an artifact of kind 'package' that depends on the build it was copied from.
-- Both tables are written by a person only. The guards are in sql/<dialect>/017_submission_guards.sql.

CREATE TABLE keep_out_list (
  id          TEXT PRIMARY KEY,
  project_id  TEXT NOT NULL REFERENCES project(id),
  -- The hash of the file the owner recorded, and of its copy under the home.
  sha256      TEXT NOT NULL CHECK (length(sha256) = 64),
  -- Where the copy is, from the home.
  uri         TEXT NOT NULL CHECK (length(uri) > 0),
  terms       INTEGER NOT NULL CHECK (terms >= 0),
  actor       TEXT NOT NULL CHECK (substr(actor, 1, 6) = 'human:'),
  source      TEXT NOT NULL CHECK (length(source) > 0),
  run_ref     TEXT,
  created_at  TEXT NOT NULL
);

CREATE INDEX ix_keep_out_project ON keep_out_list (project_id, created_at);

CREATE TABLE venue_submission (
  id             TEXT PRIMARY KEY,
  project_id     TEXT NOT NULL REFERENCES project(id),
  manuscript_id  TEXT NOT NULL,
  build_id       TEXT NOT NULL,
  -- The hash of the text of the build, as the build holds it.
  tex_sha256     TEXT NOT NULL CHECK (length(tex_sha256) = 64),
  -- The bundle that was sent: an artifact of kind 'package', and its hash.
  bundle_id      TEXT NOT NULL UNIQUE REFERENCES artifact(id),
  bundle_sha256  TEXT NOT NULL CHECK (length(bundle_sha256) = 64),
  -- The venue, as the charter in force named it on that day.
  venue          TEXT NOT NULL CHECK (length(venue) > 0),
  -- The day the owner submitted, as he states it: YYYY-MM-DD.
  submitted_on   TEXT NOT NULL CHECK (length(submitted_on) = 10),
  -- What the venue calls the submission, when the owner gives it.
  reference      TEXT,
  actor          TEXT NOT NULL CHECK (substr(actor, 1, 6) = 'human:'),
  source         TEXT NOT NULL CHECK (length(source) > 0),
  run_ref        TEXT,
  created_at     TEXT NOT NULL,
  FOREIGN KEY (project_id, manuscript_id, build_id) REFERENCES manuscript_build (project_id, manuscript_id, id)
);

CREATE INDEX ix_venue_submission_manuscript ON venue_submission (project_id, manuscript_id);
