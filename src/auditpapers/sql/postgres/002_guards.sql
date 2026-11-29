-- PostgreSQL guards: same rules as sql/sqlite/002_guards.sql.
-- STATUS: written, not executed in the session that created it (no PostgreSQL
-- available there). Run the storage tests with AUDITPAPERS_TEST_DB_URL pointing
-- at a PostgreSQL instance before relying on this file.

CREATE OR REPLACE FUNCTION ap_forbid() RETURNS trigger AS $$
BEGIN
  RAISE EXCEPTION '% on % is not allowed: %', TG_OP, TG_TABLE_NAME, TG_ARGV[0];
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER audit_log_append_only BEFORE UPDATE OR DELETE ON audit_log
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER observation_append_only BEFORE UPDATE OR DELETE ON observation
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER approval_event_append_only BEFORE UPDATE OR DELETE ON approval_event
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER cost_entry_append_only BEFORE UPDATE OR DELETE ON cost_entry
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER decision_append_only BEFORE UPDATE OR DELETE ON decision
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER lesson_tombstone_append_only BEFORE UPDATE OR DELETE ON lesson_tombstone
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only');

CREATE TRIGGER artifact_immutable BEFORE UPDATE OF
  id, project_id, run_id, kind, uri, sha256, format, bytes, actor, source, run_ref, created_at
  ON artifact FOR EACH ROW EXECUTE FUNCTION ap_forbid('artifact evidence is immutable');
CREATE TRIGGER artifact_no_delete BEFORE DELETE ON artifact
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('artifact evidence cannot be deleted');

CREATE TRIGGER metric_immutable BEFORE UPDATE OF
  id, project_id, run_id, predictions_artifact_id, name, value, scale, n_obs,
  formula_ref, formula_sha256, supersedes_id, actor, source, run_ref, created_at
  ON metric FOR EACH ROW EXECUTE FUNCTION ap_forbid('metric evidence is immutable');
CREATE TRIGGER metric_no_delete BEFORE DELETE ON metric
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('metric evidence cannot be deleted');

CREATE TRIGGER claim_text_immutable BEFORE UPDATE OF id, project_id, text, actor, source, created_at
  ON claim FOR EACH ROW EXECUTE FUNCTION ap_forbid('claim text is immutable');
CREATE TRIGGER claim_no_delete BEFORE DELETE ON claim
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('claim cannot be deleted');

CREATE TRIGGER lesson_text_immutable BEFORE UPDATE OF
  id, scope, project_id, text, conditions, evidence_json, version, fingerprint, actor, source, created_at
  ON lesson FOR EACH ROW EXECUTE FUNCTION ap_forbid('lesson content is immutable');
CREATE TRIGGER lesson_no_delete BEFORE DELETE ON lesson
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('lesson cannot be deleted');

CREATE TRIGGER approval_bundle_immutable BEFORE UPDATE OF
  id, project_id, gate, action, subject_type, subject_id, bundle_json, bundle_sha256,
  max_budget_usd, protocol_sha256, requested_by, idempotency_key, created_at
  ON approval FOR EACH ROW EXECUTE FUNCTION ap_forbid('approval is bound to its artifact bundle');
CREATE TRIGGER approval_no_delete BEFORE DELETE ON approval
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('approval cannot be deleted');

CREATE TRIGGER run_identity_immutable BEFORE UPDATE OF
  id, project_id, experiment_id, model_id, dataset_id, seed, config_json, config_sha256,
  code_commit, code_tree_sha256, code_dirty, env_json, executor, started_at, created_at
  ON run FOR EACH ROW EXECUTE FUNCTION ap_forbid('run identity is immutable');
