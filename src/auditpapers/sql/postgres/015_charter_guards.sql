-- PostgreSQL guards for the charter record (ADR-061). Same rules as
-- sql/sqlite/015_charter_guards.sql, whose header states them. A WHEN clause cannot hold a
-- subquery here, so the rules of the insert are functions, as in 014_project_scope.sql.

CREATE FUNCTION ap_charter_signed_on_record() RETURNS trigger AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM decision
                   WHERE id = NEW.decision_id AND project_id = NEW.project_id AND subject_type = 'charter'
                     AND subject_id = NEW.name AND subject_sha256 = NEW.sha256 AND verdict = 'approved') THEN
        RAISE EXCEPTION 'a charter is recorded with the decision that signed this body in this project';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER charter_signed_on_record BEFORE INSERT ON charter
  FOR EACH ROW EXECUTE FUNCTION ap_charter_signed_on_record();

CREATE FUNCTION ap_charter_names_its_project() RETURNS trigger AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM project WHERE id = NEW.project_id AND name = NEW.name) THEN
        RAISE EXCEPTION 'a charter is recorded in the project it names';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER charter_names_its_project BEFORE INSERT ON charter
  FOR EACH ROW EXECUTE FUNCTION ap_charter_names_its_project();

CREATE TRIGGER charter_no_update BEFORE UPDATE ON charter
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only: sign a new version instead');
CREATE TRIGGER charter_no_delete BEFORE DELETE ON charter
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only: a signed charter cannot be removed');
CREATE TRIGGER charter_no_truncate BEFORE TRUNCATE ON charter
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
