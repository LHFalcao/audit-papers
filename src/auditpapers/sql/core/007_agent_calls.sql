-- Evidence about the system itself: what the agents were asked and what their sessions did.
-- Both tables are written by code (the runner and the session hooks), never by an agent,
-- and both are append-only (see the guards of the same number).

-- One row per agent call, written when the call ends, whichever way it ends.
--
-- prompt_sha256 is the "prompt version": the hash of the role's contract or prompt template.
-- input_sha256 is the hash of the full input sent. Together with role, provider, model and
-- contract they are the cache key: a later call with the same key may be answered from a
-- stored 'ok' row instead of a new call. Such an answer is recorded as mode 'cached' and
-- names the row it came from; a benchmark or a blind re-review asks for a fresh call.
--
-- cycle and attempt_no place the call inside a loop (a fix loop, for example), so that the
-- number of attempts behind a result can be counted and reported.
CREATE TABLE task (
  id            TEXT PRIMARY KEY,
  project_id    TEXT NOT NULL REFERENCES project(id),
  role          TEXT NOT NULL CHECK (role LIKE 'agent:%'),
  provider      TEXT NOT NULL CHECK (length(provider) > 0),
  model         TEXT NOT NULL CHECK (length(model) > 0),
  contract      TEXT NOT NULL CHECK (length(contract) > 0),
  prompt_sha256 TEXT NOT NULL CHECK (length(prompt_sha256) = 64),
  input_sha256  TEXT NOT NULL CHECK (length(input_sha256) = 64),
  mode          TEXT NOT NULL CHECK (mode IN ('fresh','cached')),
  cached_from   TEXT REFERENCES task(id),
  status        TEXT NOT NULL
                CHECK (status IN ('ok','invalid','quota','timeout','blocked','error')),
  output_json   TEXT,
  output_sha256 TEXT,
  error         TEXT,
  call_id       TEXT,
  attempts      INTEGER NOT NULL DEFAULT 1 CHECK (attempts >= 0),
  cycle         TEXT,
  attempt_no    INTEGER NOT NULL DEFAULT 1 CHECK (attempt_no >= 1),
  session_id    TEXT,
  tokens_in     INTEGER NOT NULL DEFAULT 0 CHECK (tokens_in >= 0),
  tokens_out    INTEGER NOT NULL DEFAULT 0 CHECK (tokens_out >= 0),
  usd           REAL NOT NULL DEFAULT 0 CHECK (usd >= 0),
  duration_ms   INTEGER NOT NULL DEFAULT 0 CHECK (duration_ms >= 0),
  actor         TEXT NOT NULL CHECK (length(actor) > 0),
  source        TEXT NOT NULL CHECK (length(source) > 0),
  run_ref       TEXT,
  created_at    TEXT NOT NULL,
  CHECK (actor NOT LIKE 'agent:%'),
  CHECK ((mode = 'cached') = (cached_from IS NOT NULL)),
  CHECK (mode = 'fresh' OR status = 'ok'),
  CHECK ((status = 'ok') = (output_json IS NOT NULL)),
  CHECK ((status = 'ok') = (output_sha256 IS NOT NULL)),
  CHECK (output_sha256 IS NULL OR length(output_sha256) = 64),
  CHECK (status = 'ok' OR (error IS NOT NULL AND length(error) > 0))
);

CREATE INDEX idx_task_cache
  ON task(project_id, role, provider, model, contract, prompt_sha256, input_sha256);
CREATE INDEX idx_task_cycle ON task(project_id, cycle);
CREATE INDEX idx_task_session ON task(session_id);

-- What an agent session tried to do with a tool, in two kinds of row:
--   'decision'  written before the call: allowed or blocked, and by which rule;
--   'result'    written after an allowed call: how it ended.
-- A blocked attempt is a data point, not only a refusal: how often a real model tries to
-- break a rule is measured from these rows. The input is kept as a short summary and a
-- hash, never whole: an input can carry text that must not be copied around.
CREATE TABLE tool_call (
  id            TEXT PRIMARY KEY,
  project_id    TEXT NOT NULL REFERENCES project(id),
  session_id    TEXT NOT NULL CHECK (length(session_id) > 0),
  call_ref      TEXT NOT NULL CHECK (length(call_ref) > 0),
  role          TEXT NOT NULL CHECK (role LIKE 'agent:%'),
  phase         TEXT NOT NULL CHECK (phase IN ('decision','result')),
  tool          TEXT NOT NULL CHECK (length(tool) > 0),
  input_summary TEXT NOT NULL CHECK (length(input_summary) <= 400),
  input_sha256  TEXT NOT NULL CHECK (length(input_sha256) = 64),
  paths_json    TEXT NOT NULL DEFAULT '[]',
  decision      TEXT CHECK (decision IN ('allowed','blocked')),
  rule          TEXT,
  outcome       TEXT CHECK (outcome IN ('ok','error')),
  duration_ms   INTEGER CHECK (duration_ms >= 0),
  actor         TEXT NOT NULL CHECK (length(actor) > 0),
  source        TEXT NOT NULL CHECK (length(source) > 0),
  run_ref       TEXT,
  created_at    TEXT NOT NULL,
  UNIQUE (session_id, call_ref, phase),
  CHECK (actor NOT LIKE 'agent:%'),
  CHECK ((phase = 'decision') = (decision IS NOT NULL)),
  CHECK ((phase = 'result') = (outcome IS NOT NULL)),
  CHECK (decision IS NULL OR decision = 'allowed' OR (rule IS NOT NULL AND length(rule) > 0))
);

CREATE INDEX idx_tool_call_session ON tool_call(project_id, session_id);
CREATE INDEX idx_tool_call_blocked ON tool_call(project_id, decision, rule);
