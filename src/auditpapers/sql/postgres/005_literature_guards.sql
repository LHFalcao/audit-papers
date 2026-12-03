-- PostgreSQL guards for the literature layer: same rules as sql/sqlite/005_literature_guards.sql.
-- STATUS: written, not executed in the session that created it (no PostgreSQL available
-- there). Run tests/test_postgres.py against a PostgreSQL instance before relying on this file.

CREATE TRIGGER paper_append_only BEFORE UPDATE OR DELETE ON paper
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER search_run_append_only BEFORE UPDATE OR DELETE ON search_run
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER search_hit_append_only BEFORE UPDATE OR DELETE ON search_hit
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER screening_decision_append_only BEFORE UPDATE OR DELETE ON screening_decision
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER document_append_only BEFORE UPDATE OR DELETE ON document
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER passage_append_only BEFORE UPDATE OR DELETE ON passage
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER extraction_append_only BEFORE UPDATE OR DELETE ON extraction
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER claim_passage_append_only BEFORE UPDATE OR DELETE ON claim_passage
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER citation_check_append_only BEFORE UPDATE OR DELETE ON citation_check
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only');

CREATE FUNCTION ap_claim_passage_quote() RETURNS trigger AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM passage WHERE id = NEW.passage_id AND strpos(text, NEW.quote) > 0) THEN
        RAISE EXCEPTION 'quote is not in the cited passage';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER claim_passage_quote BEFORE INSERT ON claim_passage
    FOR EACH ROW EXECUTE FUNCTION ap_claim_passage_quote();

CREATE FUNCTION ap_extraction_quote() RETURNS trigger AS $$
BEGIN
    IF NEW.passage_id IS NOT NULL AND NOT EXISTS (
        SELECT 1 FROM passage ps JOIN document d ON d.id = ps.document_id
        WHERE ps.id = NEW.passage_id AND d.paper_id = NEW.paper_id
          AND strpos(ps.text, NEW.quote) > 0) THEN
        RAISE EXCEPTION 'quote is not in a passage of the extracted paper';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER extraction_quote BEFORE INSERT ON extraction
    FOR EACH ROW EXECUTE FUNCTION ap_extraction_quote();
