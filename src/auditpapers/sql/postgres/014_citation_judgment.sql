-- PostgreSQL guard: level 4 of a citation check is a judgment. Same rule as
-- sql/sqlite/014_citation_judgment.sql, whose header says why.
-- STATUS: written, not executed in the session that created it (no PostgreSQL available
-- there). Run tests/test_postgres.py against a PostgreSQL instance before relying on this file.
CREATE TRIGGER citation_check_level_four_is_a_judgment BEFORE INSERT ON citation_check
  FOR EACH ROW WHEN (NEW.level = 4 AND NEW.method NOT IN ('human-judgment', 'model-judgment'))
  EXECUTE FUNCTION ap_forbid('level 4 of a citation is recorded only as a human or a model judgment');
