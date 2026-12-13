-- PostgreSQL guard for the cell of a claim: same rule as sql/sqlite/011_claim_cell_guard.sql.

-- The cell says against which target the claim is judged: it is set when the claim is
-- written and never afterwards. A claim written without a cell stays without one.
CREATE TRIGGER claim_cell_immutable BEFORE UPDATE OF cell_id
  ON claim FOR EACH ROW EXECUTE FUNCTION ap_forbid('claim cell is immutable');
