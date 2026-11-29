-- SQLite guards: append-only and immutable-column rules enforced by the database,
-- so a bug (or an agent with a raw connection) cannot rewrite history.

CREATE TRIGGER audit_log_no_update BEFORE UPDATE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END;
CREATE TRIGGER audit_log_no_delete BEFORE DELETE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END;

CREATE TRIGGER observation_no_update BEFORE UPDATE ON observation
BEGIN SELECT RAISE(ABORT, 'observation is append-only'); END;
CREATE TRIGGER observation_no_delete BEFORE DELETE ON observation
BEGIN SELECT RAISE(ABORT, 'observation is append-only'); END;

CREATE TRIGGER approval_event_no_update BEFORE UPDATE ON approval_event
BEGIN SELECT RAISE(ABORT, 'approval_event is append-only'); END;
CREATE TRIGGER approval_event_no_delete BEFORE DELETE ON approval_event
BEGIN SELECT RAISE(ABORT, 'approval_event is append-only'); END;

CREATE TRIGGER cost_entry_no_update BEFORE UPDATE ON cost_entry
BEGIN SELECT RAISE(ABORT, 'cost_entry is append-only'); END;
CREATE TRIGGER cost_entry_no_delete BEFORE DELETE ON cost_entry
BEGIN SELECT RAISE(ABORT, 'cost_entry is append-only'); END;

CREATE TRIGGER decision_no_update BEFORE UPDATE ON decision
BEGIN SELECT RAISE(ABORT, 'decision is append-only'); END;
CREATE TRIGGER decision_no_delete BEFORE DELETE ON decision
BEGIN SELECT RAISE(ABORT, 'decision is append-only'); END;

CREATE TRIGGER lesson_tombstone_no_update BEFORE UPDATE ON lesson_tombstone
BEGIN SELECT RAISE(ABORT, 'lesson_tombstone is append-only'); END;
CREATE TRIGGER lesson_tombstone_no_delete BEFORE DELETE ON lesson_tombstone
BEGIN SELECT RAISE(ABORT, 'lesson_tombstone is append-only'); END;

-- Evidence is immutable. Only the staleness flag may change.
CREATE TRIGGER artifact_immutable BEFORE UPDATE OF
  id, project_id, run_id, kind, uri, sha256, format, bytes, actor, source, run_ref, created_at
ON artifact
BEGIN SELECT RAISE(ABORT, 'artifact evidence is immutable'); END;
CREATE TRIGGER artifact_no_delete BEFORE DELETE ON artifact
BEGIN SELECT RAISE(ABORT, 'artifact evidence cannot be deleted'); END;

-- A metric value is never edited. Corrections insert a superseding row.
CREATE TRIGGER metric_immutable BEFORE UPDATE OF
  id, project_id, run_id, predictions_artifact_id, name, value, scale, n_obs,
  formula_ref, formula_sha256, supersedes_id, actor, source, run_ref, created_at
ON metric
BEGIN SELECT RAISE(ABORT, 'metric evidence is immutable; insert a superseding row'); END;
CREATE TRIGGER metric_no_delete BEFORE DELETE ON metric
BEGIN SELECT RAISE(ABORT, 'metric evidence cannot be deleted'); END;

-- The text of a claim and of a lesson is what was approved or rejected: it cannot drift.
CREATE TRIGGER claim_text_immutable BEFORE UPDATE OF id, project_id, text, actor, source, created_at
ON claim
BEGIN SELECT RAISE(ABORT, 'claim text is immutable'); END;
CREATE TRIGGER claim_no_delete BEFORE DELETE ON claim
BEGIN SELECT RAISE(ABORT, 'claim cannot be deleted'); END;

CREATE TRIGGER lesson_text_immutable BEFORE UPDATE OF
  id, scope, project_id, text, conditions, evidence_json, version, fingerprint, actor, source, created_at
ON lesson
BEGIN SELECT RAISE(ABORT, 'lesson content is immutable; propose a new version'); END;
CREATE TRIGGER lesson_no_delete BEFORE DELETE ON lesson
BEGIN SELECT RAISE(ABORT, 'lesson cannot be deleted; revoke it'); END;

-- The approved bundle cannot be swapped under an approval.
CREATE TRIGGER approval_bundle_immutable BEFORE UPDATE OF
  id, project_id, gate, action, subject_type, subject_id, bundle_json, bundle_sha256,
  max_budget_usd, protocol_sha256, requested_by, idempotency_key, created_at
ON approval
BEGIN SELECT RAISE(ABORT, 'approval is bound to its artifact bundle'); END;
CREATE TRIGGER approval_no_delete BEFORE DELETE ON approval
BEGIN SELECT RAISE(ABORT, 'approval cannot be deleted'); END;

-- A run's identity is fixed at creation. Only status and finished_at move.
CREATE TRIGGER run_identity_immutable BEFORE UPDATE OF
  id, project_id, experiment_id, model_id, dataset_id, seed, config_json, config_sha256,
  code_commit, code_tree_sha256, code_dirty, env_json, executor, started_at, created_at
ON run
BEGIN SELECT RAISE(ABORT, 'run identity is immutable'); END;
