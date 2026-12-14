-- PostgreSQL guard for the plan key of a run: same rule as sql/sqlite/012_run_plan_key_guard.sql.

-- The key says which planned run this one answers: it is set when the run is written and
-- never afterwards. A run written without a key stays without one.
CREATE TRIGGER run_plan_key_immutable BEFORE UPDATE OF plan_key
  ON run FOR EACH ROW EXECUTE FUNCTION ap_forbid('run plan key is immutable');
