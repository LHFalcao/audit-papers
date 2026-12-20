-- SQLite guard: level 4 of a citation check (the passage supports the claim) is a judgment.
-- Same rule as sql/postgres/014_citation_judgment.sql.
-- A human settles it and a model may propose it (literature.METHODS); literature.check refuses
-- any other method at level 4, and P-27 asks for such rules twice. 005 already keeps the human
-- judgment for a human; this keeps a tool's check of another level from passing level 4.
CREATE TRIGGER citation_check_level_four_is_a_judgment BEFORE INSERT ON citation_check
WHEN NEW.level = 4 AND NEW.method NOT IN ('human-judgment', 'model-judgment')
BEGIN SELECT RAISE(ABORT, 'level 4 of a citation is recorded only as a human or a model judgment'); END;
