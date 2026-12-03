-- SQLite guards for the literature layer: same rules as sql/postgres/005_literature_guards.sql.

-- Sources, decisions and checks are append-only. A correction is a new row.
CREATE TRIGGER paper_no_update BEFORE UPDATE ON paper
BEGIN SELECT RAISE(ABORT, 'paper is append-only'); END;
CREATE TRIGGER paper_no_delete BEFORE DELETE ON paper
BEGIN SELECT RAISE(ABORT, 'paper is append-only'); END;

CREATE TRIGGER search_run_no_update BEFORE UPDATE ON search_run
BEGIN SELECT RAISE(ABORT, 'search_run is append-only'); END;
CREATE TRIGGER search_run_no_delete BEFORE DELETE ON search_run
BEGIN SELECT RAISE(ABORT, 'search_run is append-only'); END;

CREATE TRIGGER search_hit_no_update BEFORE UPDATE ON search_hit
BEGIN SELECT RAISE(ABORT, 'search_hit is append-only'); END;
CREATE TRIGGER search_hit_no_delete BEFORE DELETE ON search_hit
BEGIN SELECT RAISE(ABORT, 'search_hit is append-only'); END;

CREATE TRIGGER screening_decision_no_update BEFORE UPDATE ON screening_decision
BEGIN SELECT RAISE(ABORT, 'screening_decision is append-only'); END;
CREATE TRIGGER screening_decision_no_delete BEFORE DELETE ON screening_decision
BEGIN SELECT RAISE(ABORT, 'screening_decision is append-only'); END;

CREATE TRIGGER document_no_update BEFORE UPDATE ON document
BEGIN SELECT RAISE(ABORT, 'document is append-only'); END;
CREATE TRIGGER document_no_delete BEFORE DELETE ON document
BEGIN SELECT RAISE(ABORT, 'document is append-only'); END;

CREATE TRIGGER passage_no_update BEFORE UPDATE ON passage
BEGIN SELECT RAISE(ABORT, 'passage is append-only'); END;
CREATE TRIGGER passage_no_delete BEFORE DELETE ON passage
BEGIN SELECT RAISE(ABORT, 'passage is append-only'); END;

CREATE TRIGGER extraction_no_update BEFORE UPDATE ON extraction
BEGIN SELECT RAISE(ABORT, 'extraction is append-only'); END;
CREATE TRIGGER extraction_no_delete BEFORE DELETE ON extraction
BEGIN SELECT RAISE(ABORT, 'extraction is append-only'); END;

CREATE TRIGGER claim_passage_no_update BEFORE UPDATE ON claim_passage
BEGIN SELECT RAISE(ABORT, 'claim_passage is append-only'); END;
CREATE TRIGGER claim_passage_no_delete BEFORE DELETE ON claim_passage
BEGIN SELECT RAISE(ABORT, 'claim_passage is append-only'); END;

CREATE TRIGGER citation_check_no_update BEFORE UPDATE ON citation_check
BEGIN SELECT RAISE(ABORT, 'citation_check is append-only'); END;
CREATE TRIGGER citation_check_no_delete BEFORE DELETE ON citation_check
BEGIN SELECT RAISE(ABORT, 'citation_check is append-only'); END;

-- A quote is recorded only if the stored passage contains it, character for character.
CREATE TRIGGER claim_passage_quote BEFORE INSERT ON claim_passage
WHEN NOT EXISTS (SELECT 1 FROM passage WHERE id = NEW.passage_id AND instr(text, NEW.quote) > 0)
BEGIN SELECT RAISE(ABORT, 'quote is not in the cited passage'); END;

-- The same for an extracted value, and the passage must come from the paper being extracted.
CREATE TRIGGER extraction_quote BEFORE INSERT ON extraction
WHEN NEW.passage_id IS NOT NULL AND NOT EXISTS (
    SELECT 1 FROM passage ps JOIN document d ON d.id = ps.document_id
    WHERE ps.id = NEW.passage_id AND d.paper_id = NEW.paper_id AND instr(ps.text, NEW.quote) > 0)
BEGIN SELECT RAISE(ABORT, 'quote is not in a passage of the extracted paper'); END;
