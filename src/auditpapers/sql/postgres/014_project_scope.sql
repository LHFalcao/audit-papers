-- PostgreSQL guards: a row of one project does not name a row of another. Same rules as
-- sql/sqlite/014_project_scope.sql, whose header says why. A WHEN clause cannot hold a
-- subquery here, so each rule is a function, as in 004.
-- STATUS: written, not executed in the session that created it (no PostgreSQL available
-- there). Run tests/test_postgres.py against a PostgreSQL instance before relying on this file.

CREATE FUNCTION ap_experiment_scope() RETURNS trigger AS $$
BEGIN
    IF EXISTS (SELECT 1 FROM protocol WHERE id = NEW.protocol_id AND project_id <> NEW.project_id) THEN
        RAISE EXCEPTION 'an experiment names a protocol of another project';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER experiment_scope BEFORE INSERT ON experiment
  FOR EACH ROW EXECUTE FUNCTION ap_experiment_scope();

CREATE FUNCTION ap_run_scope() RETURNS trigger AS $$
BEGIN
    IF EXISTS (SELECT 1 FROM experiment WHERE id = NEW.experiment_id AND project_id <> NEW.project_id)
    OR EXISTS (SELECT 1 FROM model WHERE id = NEW.model_id AND project_id <> NEW.project_id)
    OR EXISTS (SELECT 1 FROM dataset WHERE id = NEW.dataset_id AND project_id <> NEW.project_id) THEN
        RAISE EXCEPTION 'a run names an experiment, a model or a dataset of another project';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER run_scope BEFORE INSERT ON run
  FOR EACH ROW EXECUTE FUNCTION ap_run_scope();

CREATE FUNCTION ap_artifact_scope() RETURNS trigger AS $$
BEGIN
    IF EXISTS (SELECT 1 FROM run WHERE id = NEW.run_id AND project_id <> NEW.project_id) THEN
        RAISE EXCEPTION 'an artifact names a run of another project';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER artifact_scope BEFORE INSERT ON artifact
  FOR EACH ROW EXECUTE FUNCTION ap_artifact_scope();

CREATE FUNCTION ap_metric_scope() RETURNS trigger AS $$
BEGIN
    IF EXISTS (SELECT 1 FROM run WHERE id = NEW.run_id AND project_id <> NEW.project_id)
    OR EXISTS (SELECT 1 FROM artifact WHERE id = NEW.predictions_artifact_id AND project_id <> NEW.project_id)
    OR EXISTS (SELECT 1 FROM metric WHERE id = NEW.supersedes_id AND project_id <> NEW.project_id) THEN
        RAISE EXCEPTION 'a metric names a run, a prediction table or a metric of another project';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER metric_scope BEFORE INSERT ON metric
  FOR EACH ROW EXECUTE FUNCTION ap_metric_scope();

CREATE FUNCTION ap_claim_scope() RETURNS trigger AS $$
BEGIN
    IF EXISTS (SELECT 1 FROM experiment WHERE id = NEW.experiment_id AND project_id <> NEW.project_id) THEN
        RAISE EXCEPTION 'a claim names an experiment of another project';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER claim_scope BEFORE INSERT ON claim
  FOR EACH ROW EXECUTE FUNCTION ap_claim_scope();
CREATE TRIGGER claim_scope_update BEFORE UPDATE OF experiment_id ON claim
  FOR EACH ROW EXECUTE FUNCTION ap_claim_scope();

CREATE FUNCTION ap_analysis_scope() RETURNS trigger AS $$
BEGIN
    IF EXISTS (SELECT 1 FROM experiment WHERE id = NEW.experiment_id AND project_id <> NEW.project_id) THEN
        RAISE EXCEPTION 'an analysis names an experiment of another project';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER analysis_scope BEFORE INSERT ON analysis
  FOR EACH ROW EXECUTE FUNCTION ap_analysis_scope();

-- What answers an approval, or carries it out, stays in the approval's project.
CREATE FUNCTION ap_decision_scope() RETURNS trigger AS $$
BEGIN
    IF EXISTS (SELECT 1 FROM approval WHERE id = NEW.approval_id AND project_id <> NEW.project_id) THEN
        RAISE EXCEPTION 'a decision names an approval of another project';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER decision_scope BEFORE INSERT ON decision
  FOR EACH ROW EXECUTE FUNCTION ap_decision_scope();

CREATE FUNCTION ap_submission_scope() RETURNS trigger AS $$
BEGIN
    IF EXISTS (SELECT 1 FROM approval WHERE id = NEW.approval_id AND project_id <> NEW.project_id) THEN
        RAISE EXCEPTION 'a submission names an approval of another project';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER submission_scope BEFORE INSERT ON submission
  FOR EACH ROW EXECUTE FUNCTION ap_submission_scope();

CREATE FUNCTION ap_queue_item_scope() RETURNS trigger AS $$
BEGIN
    IF EXISTS (SELECT 1 FROM approval WHERE id = NEW.approval_id AND project_id <> NEW.project_id) THEN
        RAISE EXCEPTION 'a queue item names an approval of another project';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER queue_item_scope BEFORE INSERT ON queue_item
  FOR EACH ROW EXECUTE FUNCTION ap_queue_item_scope();

-- A new version of a lesson stays in its scope and project (lessons.py): NULL-safe via IS DISTINCT FROM.
CREATE FUNCTION ap_lesson_supersedes_scope() RETURNS trigger AS $$
BEGIN
    IF EXISTS (SELECT 1 FROM lesson WHERE id = NEW.supersedes_id
               AND (project_id IS DISTINCT FROM NEW.project_id OR scope <> NEW.scope)) THEN
        RAISE EXCEPTION 'a lesson supersedes a lesson of another project';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER lesson_supersedes_scope BEFORE INSERT ON lesson
  FOR EACH ROW EXECUTE FUNCTION ap_lesson_supersedes_scope();
CREATE TRIGGER lesson_supersedes_scope_update BEFORE UPDATE OF supersedes_id ON lesson
  FOR EACH ROW EXECUTE FUNCTION ap_lesson_supersedes_scope();
