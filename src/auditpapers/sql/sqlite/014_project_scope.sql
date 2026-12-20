-- SQLite guards: a row of one project does not name a row of another. Same rules as
-- sql/postgres/014_project_scope.sql.
-- ARCHITECTURE.md counts "project in every reference" among the rules every table follows,
-- the threat model says records are isolated per project, and 004 and 005 keep it for claim
-- evidence and the literature tables. The tables of 001 name each other by id alone, and a
-- foreign key cannot be added to them without rebuilding them, so each trigger compares the
-- project of the new row with the project of the row it names. A reference to nothing (NULL),
-- or to a row that does not exist, is the foreign key's matter, not this file's.
-- These references cannot be updated (002, 014_state_guards), except a claim's experiment and
-- the lesson a lesson supersedes, which are checked on update too.

CREATE TRIGGER experiment_scope BEFORE INSERT ON experiment
WHEN EXISTS (SELECT 1 FROM protocol WHERE id = NEW.protocol_id AND project_id <> NEW.project_id)
BEGIN SELECT RAISE(ABORT, 'an experiment names a protocol of another project'); END;

CREATE TRIGGER run_scope BEFORE INSERT ON run
WHEN EXISTS (SELECT 1 FROM experiment WHERE id = NEW.experiment_id AND project_id <> NEW.project_id)
  OR EXISTS (SELECT 1 FROM model WHERE id = NEW.model_id AND project_id <> NEW.project_id)
  OR EXISTS (SELECT 1 FROM dataset WHERE id = NEW.dataset_id AND project_id <> NEW.project_id)
BEGIN SELECT RAISE(ABORT, 'a run names an experiment, a model or a dataset of another project'); END;

CREATE TRIGGER artifact_scope BEFORE INSERT ON artifact
WHEN EXISTS (SELECT 1 FROM run WHERE id = NEW.run_id AND project_id <> NEW.project_id)
BEGIN SELECT RAISE(ABORT, 'an artifact names a run of another project'); END;

CREATE TRIGGER metric_scope BEFORE INSERT ON metric
WHEN EXISTS (SELECT 1 FROM run WHERE id = NEW.run_id AND project_id <> NEW.project_id)
  OR EXISTS (SELECT 1 FROM artifact WHERE id = NEW.predictions_artifact_id AND project_id <> NEW.project_id)
  OR EXISTS (SELECT 1 FROM metric WHERE id = NEW.supersedes_id AND project_id <> NEW.project_id)
BEGIN SELECT RAISE(ABORT, 'a metric names a run, a prediction table or a metric of another project'); END;

CREATE TRIGGER claim_scope BEFORE INSERT ON claim
WHEN EXISTS (SELECT 1 FROM experiment WHERE id = NEW.experiment_id AND project_id <> NEW.project_id)
BEGIN SELECT RAISE(ABORT, 'a claim names an experiment of another project'); END;
CREATE TRIGGER claim_scope_update BEFORE UPDATE OF experiment_id ON claim
WHEN EXISTS (SELECT 1 FROM experiment WHERE id = NEW.experiment_id AND project_id <> NEW.project_id)
BEGIN SELECT RAISE(ABORT, 'a claim names an experiment of another project'); END;

CREATE TRIGGER analysis_scope BEFORE INSERT ON analysis
WHEN EXISTS (SELECT 1 FROM experiment WHERE id = NEW.experiment_id AND project_id <> NEW.project_id)
BEGIN SELECT RAISE(ABORT, 'an analysis names an experiment of another project'); END;

-- What answers an approval, or carries it out, stays in the approval's project.
CREATE TRIGGER decision_scope BEFORE INSERT ON decision
WHEN EXISTS (SELECT 1 FROM approval WHERE id = NEW.approval_id AND project_id <> NEW.project_id)
BEGIN SELECT RAISE(ABORT, 'a decision names an approval of another project'); END;
CREATE TRIGGER submission_scope BEFORE INSERT ON submission
WHEN EXISTS (SELECT 1 FROM approval WHERE id = NEW.approval_id AND project_id <> NEW.project_id)
BEGIN SELECT RAISE(ABORT, 'a submission names an approval of another project'); END;
CREATE TRIGGER queue_item_scope BEFORE INSERT ON queue_item
WHEN EXISTS (SELECT 1 FROM approval WHERE id = NEW.approval_id AND project_id <> NEW.project_id)
BEGIN SELECT RAISE(ABORT, 'a queue item names an approval of another project'); END;

-- A new version of a lesson stays in its scope and project (lessons.py): NULL-safe via IS NOT.
CREATE TRIGGER lesson_supersedes_scope BEFORE INSERT ON lesson
WHEN EXISTS (SELECT 1 FROM lesson WHERE id = NEW.supersedes_id
             AND (project_id IS NOT NEW.project_id OR scope <> NEW.scope))
BEGIN SELECT RAISE(ABORT, 'a lesson supersedes a lesson of another project'); END;
CREATE TRIGGER lesson_supersedes_scope_update BEFORE UPDATE OF supersedes_id ON lesson
WHEN EXISTS (SELECT 1 FROM lesson WHERE id = NEW.supersedes_id
             AND (project_id IS NOT NEW.project_id OR scope <> NEW.scope))
BEGIN SELECT RAISE(ABORT, 'a lesson supersedes a lesson of another project'); END;
