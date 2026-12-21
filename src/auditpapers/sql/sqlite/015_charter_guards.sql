-- SQLite guards for the charter record (ADR-061). Same rules as sql/postgres/015_charter_guards.sql.
--   1. A row is the body one decision signed: the decision is an approval of a charter, of the
--      same project, under the same name and for the same hash.
--   2. The article is named by its charter: the row's name is its project's name.
--   3. Append-only: a signed charter is replaced by signing another, never edited or removed.

CREATE TRIGGER charter_signed_on_record BEFORE INSERT ON charter
WHEN NOT EXISTS (SELECT 1 FROM decision
                 WHERE id = NEW.decision_id AND project_id = NEW.project_id AND subject_type = 'charter'
                   AND subject_id = NEW.name AND subject_sha256 = NEW.sha256 AND verdict = 'approved')
BEGIN SELECT RAISE(ABORT, 'a charter is recorded with the decision that signed this body in this project'); END;

CREATE TRIGGER charter_names_its_project BEFORE INSERT ON charter
WHEN NOT EXISTS (SELECT 1 FROM project WHERE id = NEW.project_id AND name = NEW.name)
BEGIN SELECT RAISE(ABORT, 'a charter is recorded in the project it names'); END;

CREATE TRIGGER charter_no_update BEFORE UPDATE ON charter
BEGIN SELECT RAISE(ABORT, 'charter is append-only: sign a new version instead'); END;

CREATE TRIGGER charter_no_delete BEFORE DELETE ON charter
BEGIN SELECT RAISE(ABORT, 'charter is append-only: a signed charter cannot be removed'); END;
