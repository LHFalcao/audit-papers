-- PostgreSQL guards for leads: same rules as sql/sqlite/008_lead_guards.sql.
-- STATUS: written, not executed in the session that created it (no PostgreSQL available
-- there). Run tests/test_postgres.py against a PostgreSQL instance before relying on this file.

CREATE TRIGGER lead_append_only BEFORE UPDATE OR DELETE ON lead
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER lead_resolution_append_only BEFORE UPDATE OR DELETE ON lead_resolution
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only');
