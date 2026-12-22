-- The answer to reviewers (phase 11).
--   review_received    a review of a recorded submission, as the owner registered it: the hash of
--                      the file, where its copy is under the home, how many passages of it read
--                      like an instruction to a model, and the manuscript that is the letter of
--                      the answer. Never a word of the review.
--   response_item      one point of a review and what is done about it: the point quoted word
--                      for word, the action, the records it changes or rests on, the amendment of
--                      the study protocol a new experiment needs. Written by the owner or
--                      proposed by an agent.
--   response_decision  the owner's decision on an item. The newest one counts.
--   resubmission       the owner's record that he answered the reviews of one submission with
--                      another: the revised build's submission, the build of the letter, the
--                      list of what changed between the two builds.
-- That a quoted point is in the stored review, that each review has an item and that an accepted
-- change of the text was made are checked by code (response.py). The guards are in
-- sql/<dialect>/018_response_guards.sql.

CREATE TABLE review_received (
  id                    TEXT PRIMARY KEY,
  project_id            TEXT NOT NULL REFERENCES project(id),
  -- The submission the review is of.
  submission_id         TEXT NOT NULL REFERENCES venue_submission(id),
  -- The manuscript that is the letter of the answer to the reviews of that submission.
  letter_manuscript_id  TEXT NOT NULL,
  sha256                TEXT NOT NULL CHECK (length(sha256) = 64),
  -- Where the copy is, from the home.
  uri                   TEXT NOT NULL CHECK (length(uri) > 0),
  bytes                 INTEGER NOT NULL CHECK (bytes > 0),
  instruction_like      INTEGER NOT NULL CHECK (instruction_like >= 0),
  actor                 TEXT NOT NULL CHECK (substr(actor, 1, 6) = 'human:'),
  source                TEXT NOT NULL CHECK (length(source) > 0),
  run_ref               TEXT,
  created_at            TEXT NOT NULL,
  UNIQUE (project_id, sha256),
  FOREIGN KEY (project_id, letter_manuscript_id) REFERENCES manuscript (project_id, id)
);

CREATE INDEX ix_review_received_submission ON review_received (project_id, submission_id);

CREATE TABLE response_item (
  id                 TEXT PRIMARY KEY,
  project_id         TEXT NOT NULL REFERENCES project(id),
  review_id          TEXT NOT NULL REFERENCES review_received(id),
  quoted_point       TEXT NOT NULL CHECK (length(trim(quoted_point)) > 0),
  action             TEXT NOT NULL CHECK (action IN ('text_change', 'new_analysis', 'new_experiment', 'rebuttal')),
  -- What is done, or what is answered.
  proposal           TEXT NOT NULL CHECK (length(trim(proposal)) > 0),
  -- The records of the submitted build the item changes or rests on: [{"kind", "id"}].
  targets_json       TEXT NOT NULL,
  -- The amendment of the study protocol a new experiment needs: its name and its version.
  amendment_name     TEXT,
  amendment_version  TEXT,
  actor              TEXT NOT NULL CHECK (substr(actor, 1, 6) = 'human:' OR actor = 'agent:responder'),
  source             TEXT NOT NULL CHECK (length(source) > 0),
  run_ref            TEXT,
  created_at         TEXT NOT NULL,
  CHECK ((action = 'new_experiment') = (amendment_name IS NOT NULL)),
  CHECK ((amendment_name IS NULL) = (amendment_version IS NULL))
);

CREATE INDEX ix_response_item_review ON response_item (project_id, review_id);

CREATE TABLE response_decision (
  id          TEXT PRIMARY KEY,
  project_id  TEXT NOT NULL REFERENCES project(id),
  item_id     TEXT NOT NULL REFERENCES response_item(id),
  verdict     TEXT NOT NULL CHECK (verdict IN ('accepted', 'rejected')),
  reason      TEXT NOT NULL CHECK (length(trim(reason)) > 0),
  actor       TEXT NOT NULL CHECK (substr(actor, 1, 6) = 'human:'),
  source      TEXT NOT NULL CHECK (length(source) > 0),
  run_ref     TEXT,
  created_at  TEXT NOT NULL
);

CREATE INDEX ix_response_decision_item ON response_decision (project_id, item_id);

CREATE TABLE resubmission (
  id                     TEXT PRIMARY KEY,
  project_id             TEXT NOT NULL REFERENCES project(id),
  -- The submission whose reviews are answered, and the submission that answers them.
  answers_submission_id  TEXT NOT NULL UNIQUE REFERENCES venue_submission(id),
  submission_id          TEXT NOT NULL UNIQUE REFERENCES venue_submission(id),
  -- The build of the letter that went with it, and the hash of its text.
  letter_build_id        TEXT NOT NULL,
  letter_tex_sha256      TEXT NOT NULL CHECK (length(letter_tex_sha256) = 64),
  -- The list of what changed between the two builds: an artifact, and its hash.
  diff_id                TEXT NOT NULL REFERENCES artifact(id),
  diff_sha256            TEXT NOT NULL CHECK (length(diff_sha256) = 64),
  actor                  TEXT NOT NULL CHECK (substr(actor, 1, 6) = 'human:'),
  source                 TEXT NOT NULL CHECK (length(source) > 0),
  run_ref                TEXT,
  created_at             TEXT NOT NULL,
  CHECK (answers_submission_id <> submission_id)
);

CREATE INDEX ix_resubmission_project ON resubmission (project_id, created_at);
