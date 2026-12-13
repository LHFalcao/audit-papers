-- SQLite guard for the kind of a claim: same rule as sql/postgres/010_claim_kind_guard.sql.

-- The kind is part of what was approved or rejected, like the text: it is set when the
-- claim is written and never afterwards. A claim written without a kind stays without one.
CREATE TRIGGER claim_kind_immutable BEFORE UPDATE OF kind ON claim
BEGIN SELECT RAISE(ABORT, 'claim kind is immutable'); END;
