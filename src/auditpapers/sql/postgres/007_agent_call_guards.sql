-- PostgreSQL guards for the records of agent calls: same rules as
-- sql/sqlite/007_agent_call_guards.sql.
-- STATUS: written, not executed in the session that created it (no PostgreSQL available
-- there). Run tests/test_postgres.py against a PostgreSQL instance before relying on this file.

CREATE TRIGGER task_append_only BEFORE UPDATE OR DELETE ON task
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER tool_call_append_only BEFORE UPDATE OR DELETE ON tool_call
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only');

CREATE FUNCTION ap_task_cached_from() RETURNS trigger AS $$
BEGIN
    IF NEW.cached_from IS NOT NULL AND NOT EXISTS (
        SELECT 1 FROM task origin
        WHERE origin.id = NEW.cached_from
          AND origin.mode = 'fresh' AND origin.status = 'ok'
          AND origin.project_id = NEW.project_id AND origin.role = NEW.role
          AND origin.provider = NEW.provider AND origin.model = NEW.model
          AND origin.contract = NEW.contract
          AND origin.prompt_sha256 = NEW.prompt_sha256
          AND origin.input_sha256 = NEW.input_sha256
          AND origin.output_sha256 = NEW.output_sha256) THEN
        RAISE EXCEPTION 'a cached answer must come from a fresh ok call with the same key';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER task_cached_from_same_key BEFORE INSERT ON task
  FOR EACH ROW EXECUTE FUNCTION ap_task_cached_from();

CREATE FUNCTION ap_tool_call_result() RETURNS trigger AS $$
BEGIN
    IF NEW.phase = 'result' AND NOT EXISTS (
        SELECT 1 FROM tool_call decided
        WHERE decided.session_id = NEW.session_id AND decided.call_ref = NEW.call_ref
          AND decided.project_id = NEW.project_id
          AND decided.phase = 'decision' AND decided.decision = 'allowed') THEN
        RAISE EXCEPTION 'a result needs an allowed decision for the same call';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER tool_call_result_needs_allowed BEFORE INSERT ON tool_call
  FOR EACH ROW EXECUTE FUNCTION ap_tool_call_result();
