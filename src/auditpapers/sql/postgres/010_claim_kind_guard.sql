-- PostgreSQL guard for the kind of a claim: same rule as sql/sqlite/010_claim_kind_guard.sql.

-- The kind is part of what was approved or rejected, like the text: it is set when the
-- claim is written and never afterwards. A claim written without a kind stays without one.
CREATE TRIGGER claim_kind_immutable BEFORE UPDATE OF kind
  ON claim FOR EACH ROW EXECUTE FUNCTION ap_forbid('claim kind is immutable');
