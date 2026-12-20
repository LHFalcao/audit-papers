-- SQLite guards for what 001-013 left open: same rules as sql/postgres/014_state_guards.sql.
--   1. A row is born in its first state; the step that decides it writes the outcome.
--   2. State columns move one way, the way the code moves them.
--   3. The tables that decide how evidence is read are append-only; a submission and a queue
--      item keep what they were made for.
-- Every rule is one the code or a decision already states; a trigger fires on new statements
-- only, so the rows written before this file are not touched.

-- 1. Born state. Agents propose; decisions are a human's (ADR-003, provenance.py).
CREATE TRIGGER approval_born_waiting BEFORE INSERT ON approval
WHEN NEW.state <> 'waiting' OR NEW.decided_by IS NOT NULL OR NEW.decided_at IS NOT NULL
  OR NEW.review_seconds IS NOT NULL
BEGIN SELECT RAISE(ABORT, 'an approval is born waiting; only a human decision moves it'); END;

CREATE TRIGGER lesson_born_proposed BEFORE INSERT ON lesson
WHEN NEW.status <> 'proposed' OR NEW.decided_by IS NOT NULL OR NEW.decided_at IS NOT NULL
BEGIN SELECT RAISE(ABORT, 'a lesson is born proposed; only a human decides it'); END;

-- The judge assesses a claim. A tool may record the judge's reading; an agent's claim waits for it.
CREATE TRIGGER claim_of_an_agent_born_proposed BEFORE INSERT ON claim
WHEN substr(NEW.actor, 1, 6) = 'agent:' AND NEW.assessment <> 'proposed'
BEGIN SELECT RAISE(ABORT, 'a claim written by an agent is born proposed; the judge assesses it'); END;

-- 2. One way. The states of an approval are the _TRANSITIONS of approvals.py.
CREATE TRIGGER approval_state_machine BEFORE UPDATE OF state ON approval
WHEN NOT (OLD.state = NEW.state
       OR (OLD.state = 'waiting'   AND NEW.state IN ('approved', 'rejected', 'cancelled'))
       OR (OLD.state = 'approved'  AND NEW.state IN ('executing', 'cancelled'))
       OR (OLD.state = 'executing' AND NEW.state IN ('completed', 'failed', 'cancelled')))
BEGIN SELECT RAISE(ABORT, 'this change of state of an approval is not allowed'); END;

-- ADR-002: approving writes a row in decision. approvals.decide writes it before it moves the
-- approval, so the row is there when the state changes.
CREATE TRIGGER approval_decided_on_record BEFORE UPDATE OF state ON approval
WHEN NEW.state IN ('approved', 'rejected') AND NEW.state <> OLD.state AND NOT EXISTS (
     SELECT 1 FROM decision WHERE approval_id = NEW.id AND project_id = NEW.project_id AND verdict = NEW.state
                              AND actor = NEW.decided_by AND subject_sha256 = NEW.bundle_sha256)
BEGIN SELECT RAISE(ABORT, 'an approval is approved or rejected only by a human decision on record'); END;

CREATE TRIGGER approval_decided_once BEFORE UPDATE OF decided_by, decided_at, review_seconds ON approval
WHEN OLD.state <> 'waiting' OR NEW.state NOT IN ('approved', 'rejected')
BEGIN SELECT RAISE(ABORT, 'the decision of an approval is written once'); END;

-- The estimate is part of the request (approvals.request keys the request on it), and who asked
-- is part of the record.
CREATE TRIGGER approval_request_immutable BEFORE UPDATE OF estimated_cost_usd, actor, source, run_ref ON approval
BEGIN SELECT RAISE(ABORT, 'what was requested cannot change under an approval'); END;

-- Staleness is set when what a row rests on changes, and is never undone (invalidation.py).
CREATE TRIGGER claim_stale_one_way BEFORE UPDATE OF stale ON claim
WHEN OLD.stale = 1 AND NEW.stale = 0
BEGIN SELECT RAISE(ABORT, 'staleness is not undone; write a new claim'); END;
CREATE TRIGGER artifact_stale_one_way BEFORE UPDATE OF stale ON artifact
WHEN OLD.stale = 1 AND NEW.stale = 0
BEGIN SELECT RAISE(ABORT, 'staleness is not undone; write a new artifact'); END;

-- A correction supersedes a metric (002), and the superseded row stays superseded.
CREATE TRIGGER metric_status_one_way BEFORE UPDATE OF status ON metric
WHEN OLD.status = 'superseded' AND NEW.status <> 'superseded'
BEGIN SELECT RAISE(ABORT, 'a superseded metric stays superseded'); END;

-- Gate 5 (lessons.py): proposed to approved or rejected; approved to revoked.
CREATE TRIGGER lesson_status_one_way BEFORE UPDATE OF status ON lesson
WHEN NOT (OLD.status = NEW.status
       OR (OLD.status = 'proposed' AND NEW.status IN ('approved', 'rejected'))
       OR (OLD.status = 'approved' AND NEW.status = 'revoked'))
BEGIN SELECT RAISE(ABORT, 'this change of status of a lesson is not allowed'); END;

-- ADR-002 / ADR-003: approving, rejecting or revoking writes a human decision row first.
CREATE TRIGGER lesson_decided_on_record BEFORE UPDATE OF status ON lesson
WHEN ((OLD.status = 'proposed' AND NEW.status IN ('approved', 'rejected'))
   OR (OLD.status = 'approved' AND NEW.status = 'revoked'))
  AND NOT EXISTS (
     SELECT 1 FROM decision WHERE subject_type = 'lesson' AND subject_id = NEW.id
                              AND verdict = CASE WHEN NEW.status = 'approved' THEN 'approved' ELSE 'rejected' END
                              AND actor = NEW.decided_by AND subject_sha256 = NEW.fingerprint)
BEGIN SELECT RAISE(ABORT, 'a lesson is approved, rejected or revoked only by a human decision on record'); END;

CREATE TRIGGER lesson_decided_once BEFORE UPDATE OF decided_by, decided_at, status_reason ON lesson
WHEN NEW.status = OLD.status OR NEW.status NOT IN ('approved', 'rejected', 'revoked')
BEGIN SELECT RAISE(ABORT, 'the decision of a lesson changes only with its status'); END;

CREATE TRIGGER lesson_provenance_immutable BEFORE UPDATE OF run_ref ON lesson
BEGIN SELECT RAISE(ABORT, 'lesson provenance is immutable'); END;

-- 002: a run's identity is fixed at creation and only status and finished_at move. A run that
-- ended keeps how it ended, and no run is deleted.
CREATE TRIGGER run_ended_stays_ended BEFORE UPDATE OF status ON run
WHEN OLD.status <> 'running' AND NEW.status <> OLD.status
BEGIN SELECT RAISE(ABORT, 'a run that ended keeps how it ended'); END;
CREATE TRIGGER run_provenance_immutable BEFORE UPDATE OF actor, source, run_ref ON run
BEGIN SELECT RAISE(ABORT, 'run identity is immutable'); END;
CREATE TRIGGER run_no_delete BEFORE DELETE ON run
BEGIN SELECT RAISE(ABORT, 'a run cannot be deleted'); END;

-- 3. Append-only. Nothing in the code updates these rows; a change is a new row.
-- Every statistical analysis attempted, confirmatory or exploratory (001; AGENTS.md rule 4, P-09, P-18).
CREATE TRIGGER analysis_no_update BEFORE UPDATE ON analysis
BEGIN SELECT RAISE(ABORT, 'analysis is append-only'); END;
CREATE TRIGGER analysis_no_delete BEFORE DELETE ON analysis
BEGIN SELECT RAISE(ABORT, 'analysis is append-only'); END;
-- What depends on what: a correction reaches every dependent through these rows (ADR-060).
CREATE TRIGGER dependency_no_update BEFORE UPDATE ON dependency
BEGIN SELECT RAISE(ABORT, 'dependency is append-only'); END;
CREATE TRIGGER dependency_no_delete BEFORE DELETE ON dependency
BEGIN SELECT RAISE(ABORT, 'dependency is append-only'); END;
-- A ceiling is set by a human (ADR-003, P-12), and a new row sets a new one (ledger.set_budget).
CREATE TRIGGER budget_no_update BEFORE UPDATE ON budget
BEGIN SELECT RAISE(ABORT, 'budget is append-only: a new row sets a new ceiling'); END;
CREATE TRIGGER budget_no_delete BEFORE DELETE ON budget
BEGIN SELECT RAISE(ABORT, 'budget is append-only'); END;
-- The hash of a dataset is pinned on first use; a new version is a recorded decision (P-08).
CREATE TRIGGER dataset_no_update BEFORE UPDATE ON dataset
BEGIN SELECT RAISE(ABORT, 'dataset is append-only'); END;
CREATE TRIGGER dataset_no_delete BEFORE DELETE ON dataset
BEGIN SELECT RAISE(ABORT, 'dataset is append-only'); END;
-- A protocol and its signature, and the experiments run under it as the runner saw them (P-09, 004).
CREATE TRIGGER protocol_no_update BEFORE UPDATE ON protocol
BEGIN SELECT RAISE(ABORT, 'protocol is append-only'); END;
CREATE TRIGGER protocol_no_delete BEFORE DELETE ON protocol
BEGIN SELECT RAISE(ABORT, 'protocol is append-only'); END;
CREATE TRIGGER experiment_no_update BEFORE UPDATE ON experiment
BEGIN SELECT RAISE(ABORT, 'experiment is append-only'); END;
CREATE TRIGGER experiment_no_delete BEFORE DELETE ON experiment
BEGIN SELECT RAISE(ABORT, 'experiment is append-only'); END;
-- A model and its role in the comparison (paper, baseline, ablation), which the judge reads.
CREATE TRIGGER model_no_update BEFORE UPDATE ON model
BEGIN SELECT RAISE(ABORT, 'model is append-only'); END;
CREATE TRIGGER model_no_delete BEFORE DELETE ON model
BEGIN SELECT RAISE(ABORT, 'model is append-only'); END;

-- P-23: a submission is bound to its approval and to the digest of its job; the executor moves
-- its state, its remote job id and its result.
CREATE TRIGGER submission_identity_immutable BEFORE UPDATE OF
  id, project_id, approval_id, idempotency_key, executor, spec_sha256, actor, source, run_ref, created_at
ON submission
BEGIN SELECT RAISE(ABORT, 'submission identity is immutable'); END;
CREATE TRIGGER submission_no_delete BEFORE DELETE ON submission
BEGIN SELECT RAISE(ABORT, 'a submission cannot be deleted'); END;

-- queue.py: only approved work is queued, and an item the queue skipped keeps its reason. State,
-- reason, priority and time move.
CREATE TRIGGER queue_item_identity_immutable BEFORE UPDATE OF id, project_id, approval_id, actor, source, run_ref, created_at
ON queue_item
BEGIN SELECT RAISE(ABORT, 'queue item identity is immutable'); END;
CREATE TRIGGER queue_item_no_delete BEFORE DELETE ON queue_item
BEGIN SELECT RAISE(ABORT, 'a queue item cannot be deleted; cancel it'); END;
