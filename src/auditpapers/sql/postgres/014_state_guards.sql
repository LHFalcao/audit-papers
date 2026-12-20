-- PostgreSQL guards for what 001-013 left open: same rules as sql/sqlite/014_state_guards.sql,
-- plus a guard against TRUNCATE on each table whose rows this file keeps from being deleted,
-- since TRUNCATE fires no row trigger.
-- STATUS: written, not executed in the session that created it (no PostgreSQL available
-- there). Run tests/test_postgres.py against a PostgreSQL instance before relying on this file.

-- 1. Born state. Agents propose; decisions are a human's (ADR-003, provenance.py).
CREATE TRIGGER approval_born_waiting BEFORE INSERT ON approval
  FOR EACH ROW WHEN (NEW.state <> 'waiting' OR NEW.decided_by IS NOT NULL OR NEW.decided_at IS NOT NULL
                     OR NEW.review_seconds IS NOT NULL)
  EXECUTE FUNCTION ap_forbid('an approval is born waiting; only a human decision moves it');
CREATE TRIGGER lesson_born_proposed BEFORE INSERT ON lesson
  FOR EACH ROW WHEN (NEW.status <> 'proposed' OR NEW.decided_by IS NOT NULL OR NEW.decided_at IS NOT NULL)
  EXECUTE FUNCTION ap_forbid('a lesson is born proposed; only a human decides it');
CREATE TRIGGER claim_of_an_agent_born_proposed BEFORE INSERT ON claim
  FOR EACH ROW WHEN (substr(NEW.actor, 1, 6) = 'agent:' AND NEW.assessment <> 'proposed')
  EXECUTE FUNCTION ap_forbid('a claim written by an agent is born proposed; the judge assesses it');

-- 2. One way. The states of an approval are the _TRANSITIONS of approvals.py.
CREATE TRIGGER approval_state_machine BEFORE UPDATE OF state ON approval
  FOR EACH ROW WHEN (NOT (OLD.state = NEW.state
       OR (OLD.state = 'waiting'   AND NEW.state IN ('approved', 'rejected', 'cancelled'))
       OR (OLD.state = 'approved'  AND NEW.state IN ('executing', 'cancelled'))
       OR (OLD.state = 'executing' AND NEW.state IN ('completed', 'failed', 'cancelled'))))
  EXECUTE FUNCTION ap_forbid('this change of state of an approval is not allowed');

-- ADR-002: approving writes a row in decision. A WHEN clause cannot hold a subquery here.
CREATE FUNCTION ap_approval_decided_on_record() RETURNS trigger AS $$
BEGIN
    IF NEW.state IN ('approved', 'rejected') AND NEW.state <> OLD.state AND NOT EXISTS (
           SELECT 1 FROM decision WHERE approval_id = NEW.id AND project_id = NEW.project_id
                                    AND verdict = NEW.state AND actor = NEW.decided_by
                                    AND subject_sha256 = NEW.bundle_sha256)
    THEN
        RAISE EXCEPTION 'an approval is approved or rejected only by a human decision on record';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER approval_decided_on_record BEFORE UPDATE OF state ON approval
  FOR EACH ROW EXECUTE FUNCTION ap_approval_decided_on_record();

CREATE TRIGGER approval_decided_once BEFORE UPDATE OF decided_by, decided_at, review_seconds ON approval
  FOR EACH ROW WHEN (OLD.state <> 'waiting' OR NEW.state NOT IN ('approved', 'rejected'))
  EXECUTE FUNCTION ap_forbid('the decision of an approval is written once');
CREATE TRIGGER approval_request_immutable BEFORE UPDATE OF estimated_cost_usd, actor, source, run_ref ON approval
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('what was requested cannot change under an approval');

CREATE TRIGGER claim_stale_one_way BEFORE UPDATE OF stale ON claim
  FOR EACH ROW WHEN (OLD.stale = 1 AND NEW.stale = 0)
  EXECUTE FUNCTION ap_forbid('staleness is not undone; write a new claim');
CREATE TRIGGER artifact_stale_one_way BEFORE UPDATE OF stale ON artifact
  FOR EACH ROW WHEN (OLD.stale = 1 AND NEW.stale = 0)
  EXECUTE FUNCTION ap_forbid('staleness is not undone; write a new artifact');

CREATE TRIGGER metric_status_one_way BEFORE UPDATE OF status ON metric
  FOR EACH ROW WHEN (OLD.status = 'superseded' AND NEW.status <> 'superseded')
  EXECUTE FUNCTION ap_forbid('a superseded metric stays superseded');

CREATE TRIGGER lesson_status_one_way BEFORE UPDATE OF status ON lesson
  FOR EACH ROW WHEN (NOT (OLD.status = NEW.status
       OR (OLD.status = 'proposed' AND NEW.status IN ('approved', 'rejected'))
       OR (OLD.status = 'approved' AND NEW.status = 'revoked')))
  EXECUTE FUNCTION ap_forbid('this change of status of a lesson is not allowed');

CREATE FUNCTION ap_lesson_decided_on_record() RETURNS trigger AS $$
BEGIN
    IF ((OLD.status = 'proposed' AND NEW.status IN ('approved', 'rejected'))
        OR (OLD.status = 'approved' AND NEW.status = 'revoked'))
       AND NOT EXISTS (
           SELECT 1 FROM decision WHERE subject_type = 'lesson' AND subject_id = NEW.id
                                    AND verdict = CASE WHEN NEW.status = 'approved' THEN 'approved' ELSE 'rejected' END
                                    AND actor = NEW.decided_by AND subject_sha256 = NEW.fingerprint)
    THEN
        RAISE EXCEPTION 'a lesson is approved, rejected or revoked only by a human decision on record';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER lesson_decided_on_record BEFORE UPDATE OF status ON lesson
  FOR EACH ROW EXECUTE FUNCTION ap_lesson_decided_on_record();

CREATE TRIGGER lesson_decided_once BEFORE UPDATE OF decided_by, decided_at, status_reason ON lesson
  FOR EACH ROW WHEN (NEW.status = OLD.status OR NEW.status NOT IN ('approved', 'rejected', 'revoked'))
  EXECUTE FUNCTION ap_forbid('the decision of a lesson changes only with its status');
CREATE TRIGGER lesson_provenance_immutable BEFORE UPDATE OF run_ref ON lesson
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('lesson provenance is immutable');

CREATE TRIGGER run_ended_stays_ended BEFORE UPDATE OF status ON run
  FOR EACH ROW WHEN (OLD.status <> 'running' AND NEW.status <> OLD.status)
  EXECUTE FUNCTION ap_forbid('a run that ended keeps how it ended');
CREATE TRIGGER run_provenance_immutable BEFORE UPDATE OF actor, source, run_ref ON run
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('run identity is immutable');
CREATE TRIGGER run_no_delete BEFORE DELETE ON run
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('a run cannot be deleted');

-- 3. Append-only. Nothing in the code updates these rows; a change is a new row.
CREATE TRIGGER analysis_no_update BEFORE UPDATE ON analysis
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('analysis is append-only');
CREATE TRIGGER analysis_no_delete BEFORE DELETE ON analysis
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('analysis is append-only');
CREATE TRIGGER dependency_no_update BEFORE UPDATE ON dependency
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('dependency is append-only');
CREATE TRIGGER dependency_no_delete BEFORE DELETE ON dependency
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('dependency is append-only');
CREATE TRIGGER budget_no_update BEFORE UPDATE ON budget
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('budget is append-only: a new row sets a new ceiling');
CREATE TRIGGER budget_no_delete BEFORE DELETE ON budget
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('budget is append-only');
CREATE TRIGGER dataset_no_update BEFORE UPDATE ON dataset
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('dataset is append-only');
CREATE TRIGGER dataset_no_delete BEFORE DELETE ON dataset
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('dataset is append-only');
CREATE TRIGGER protocol_no_update BEFORE UPDATE ON protocol
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('protocol is append-only');
CREATE TRIGGER protocol_no_delete BEFORE DELETE ON protocol
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('protocol is append-only');
CREATE TRIGGER experiment_no_update BEFORE UPDATE ON experiment
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('experiment is append-only');
CREATE TRIGGER experiment_no_delete BEFORE DELETE ON experiment
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('experiment is append-only');
CREATE TRIGGER model_no_update BEFORE UPDATE ON model
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('model is append-only');
CREATE TRIGGER model_no_delete BEFORE DELETE ON model
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('model is append-only');

CREATE TRIGGER submission_identity_immutable BEFORE UPDATE OF
  id, project_id, approval_id, idempotency_key, executor, spec_sha256, actor, source, run_ref, created_at
  ON submission FOR EACH ROW EXECUTE FUNCTION ap_forbid('submission identity is immutable');
CREATE TRIGGER submission_no_delete BEFORE DELETE ON submission
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('a submission cannot be deleted');
CREATE TRIGGER queue_item_identity_immutable BEFORE UPDATE OF id, project_id, approval_id, actor, source, run_ref, created_at
  ON queue_item FOR EACH ROW EXECUTE FUNCTION ap_forbid('queue item identity is immutable');
CREATE TRIGGER queue_item_no_delete BEFORE DELETE ON queue_item
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('a queue item cannot be deleted; cancel it');

CREATE TRIGGER run_no_truncate BEFORE TRUNCATE ON run
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('a run cannot be deleted');
CREATE TRIGGER analysis_no_truncate BEFORE TRUNCATE ON analysis
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER dependency_no_truncate BEFORE TRUNCATE ON dependency
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER budget_no_truncate BEFORE TRUNCATE ON budget
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER dataset_no_truncate BEFORE TRUNCATE ON dataset
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER protocol_no_truncate BEFORE TRUNCATE ON protocol
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER experiment_no_truncate BEFORE TRUNCATE ON experiment
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER model_no_truncate BEFORE TRUNCATE ON model
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER submission_no_truncate BEFORE TRUNCATE ON submission
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('a submission cannot be deleted');
CREATE TRIGGER queue_item_no_truncate BEFORE TRUNCATE ON queue_item
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('a queue item cannot be deleted; cancel it');

-- TRUNCATE guards for the 25 pre-013 no-delete tables (002, 004, 005, 007, 008).
CREATE TRIGGER audit_log_no_truncate BEFORE TRUNCATE ON audit_log
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('audit log is append-only');
CREATE TRIGGER decision_no_truncate BEFORE TRUNCATE ON decision
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER approval_no_truncate BEFORE TRUNCATE ON approval
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('an approval cannot be deleted');
CREATE TRIGGER metric_no_truncate BEFORE TRUNCATE ON metric
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER artifact_no_truncate BEFORE TRUNCATE ON artifact
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER claim_no_truncate BEFORE TRUNCATE ON claim
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('a claim cannot be deleted');
CREATE TRIGGER claim_evidence_no_truncate BEFORE TRUNCATE ON claim_evidence
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER lesson_no_truncate BEFORE TRUNCATE ON lesson
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('a lesson cannot be deleted');
CREATE TRIGGER lesson_tombstone_no_truncate BEFORE TRUNCATE ON lesson_tombstone
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER observation_no_truncate BEFORE TRUNCATE ON observation
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER approval_event_no_truncate BEFORE TRUNCATE ON approval_event
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER cost_entry_no_truncate BEFORE TRUNCATE ON cost_entry
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER paper_no_truncate BEFORE TRUNCATE ON paper
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER search_run_no_truncate BEFORE TRUNCATE ON search_run
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER search_hit_no_truncate BEFORE TRUNCATE ON search_hit
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER screening_decision_no_truncate BEFORE TRUNCATE ON screening_decision
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER document_no_truncate BEFORE TRUNCATE ON document
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER passage_no_truncate BEFORE TRUNCATE ON passage
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER extraction_no_truncate BEFORE TRUNCATE ON extraction
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER claim_passage_no_truncate BEFORE TRUNCATE ON claim_passage
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER citation_check_no_truncate BEFORE TRUNCATE ON citation_check
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER task_no_truncate BEFORE TRUNCATE ON task
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER tool_call_no_truncate BEFORE TRUNCATE ON tool_call
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER lead_no_truncate BEFORE TRUNCATE ON lead
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER lead_resolution_no_truncate BEFORE TRUNCATE ON lead_resolution
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
