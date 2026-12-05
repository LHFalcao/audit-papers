-- SQLite guards for the records of agent calls: same rules as
-- sql/postgres/007_agent_call_guards.sql.

-- A call that happened cannot be edited or removed. A correction is a new row.
CREATE TRIGGER task_no_update BEFORE UPDATE ON task
BEGIN SELECT RAISE(ABORT, 'task is append-only'); END;
CREATE TRIGGER task_no_delete BEFORE DELETE ON task
BEGIN SELECT RAISE(ABORT, 'task is append-only'); END;

CREATE TRIGGER tool_call_no_update BEFORE UPDATE ON tool_call
BEGIN SELECT RAISE(ABORT, 'tool_call is append-only'); END;
CREATE TRIGGER tool_call_no_delete BEFORE DELETE ON tool_call
BEGIN SELECT RAISE(ABORT, 'tool_call is append-only'); END;

-- A cached answer comes from a fresh, successful call of the same project with the same key.
CREATE TRIGGER task_cached_from_same_key BEFORE INSERT ON task
WHEN NEW.cached_from IS NOT NULL
BEGIN
  SELECT RAISE(ABORT, 'a cached answer must come from a fresh ok call with the same key')
  WHERE NOT EXISTS (
    SELECT 1 FROM task origin
    WHERE origin.id = NEW.cached_from
      AND origin.mode = 'fresh' AND origin.status = 'ok'
      AND origin.project_id = NEW.project_id AND origin.role = NEW.role
      AND origin.provider = NEW.provider AND origin.model = NEW.model
      AND origin.contract = NEW.contract
      AND origin.prompt_sha256 = NEW.prompt_sha256
      AND origin.input_sha256 = NEW.input_sha256
      AND origin.output_sha256 = NEW.output_sha256);
END;

-- A result row follows an 'allowed' decision of the same call. A blocked call has no result.
CREATE TRIGGER tool_call_result_needs_allowed BEFORE INSERT ON tool_call
WHEN NEW.phase = 'result'
BEGIN
  SELECT RAISE(ABORT, 'a result needs an allowed decision for the same call')
  WHERE NOT EXISTS (
    SELECT 1 FROM tool_call decided
    WHERE decided.session_id = NEW.session_id AND decided.call_ref = NEW.call_ref
      AND decided.project_id = NEW.project_id
      AND decided.phase = 'decision' AND decided.decision = 'allowed');
END;
