-- PostgreSQL guards for the ideation tables. Same rules as sql/sqlite/020_ideation_guards.sql,
-- whose header states them. A WHEN clause cannot hold a subquery here, so the rules of an
-- insert that read another table are one function per table, which also fixes the order of
-- the messages.

CREATE TRIGGER idea_append_only BEFORE UPDATE OR DELETE ON idea
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only: other words are another idea');
CREATE TRIGGER idea_basis_append_only BEFORE UPDATE OR DELETE ON idea_basis
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER idea_no_truncate BEFORE TRUNCATE ON idea
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER idea_basis_no_truncate BEFORE TRUNCATE ON idea_basis
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');

CREATE FUNCTION ap_idea_insert() RETURNS trigger AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM charter WHERE project_id = NEW.project_id) THEN
        RAISE EXCEPTION 'an idea is recorded in an article: a project with a signed charter';
    END IF;
    IF NEW.actor = 'agent:ideator' AND EXISTS (
        SELECT 1 FROM decision d JOIN idea i ON i.id = d.subject_id AND i.project_id = d.project_id
        WHERE d.project_id = NEW.project_id AND d.subject_type = 'idea' AND d.verdict = 'rejected'
          AND i.fingerprint = NEW.fingerprint) THEN
        RAISE EXCEPTION 'an agent does not propose again the words of an idea the owner rejected';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER idea_insert_rules BEFORE INSERT ON idea
  FOR EACH ROW EXECUTE FUNCTION ap_idea_insert();

CREATE FUNCTION ap_idea_basis_insert() RETURNS trigger AS $$
BEGIN
    IF NEW.kind NOT IN ('statement', 'paper') THEN
        RAISE EXCEPTION 'a basis is a statement of the review or a paper';
    END IF;
    IF NOT (
           (NEW.kind = 'statement'
            AND EXISTS (SELECT 1 FROM claim WHERE id = NEW.record_id AND project_id = NEW.project_id
                                              AND experiment_id IS NULL AND stale = 0))
        OR (NEW.kind = 'paper'
            AND EXISTS (SELECT 1 FROM paper WHERE id = NEW.record_id AND project_id = NEW.project_id)))
    THEN
        RAISE EXCEPTION 'a basis names a statement of the review or a paper of the idea''s project';
    END IF;
    IF NOT EXISTS (SELECT 1 FROM idea WHERE id = NEW.idea_id AND project_id = NEW.project_id
                                        AND actor = NEW.actor) THEN
        RAISE EXCEPTION 'what an idea rests on is written by who wrote the idea';
    END IF;
    IF EXISTS (SELECT 1 FROM approval WHERE project_id = NEW.project_id AND subject_type = 'idea'
                                        AND subject_id = NEW.idea_id)
       OR EXISTS (SELECT 1 FROM decision WHERE project_id = NEW.project_id AND subject_type = 'idea'
                                           AND subject_id = NEW.idea_id) THEN
        RAISE EXCEPTION 'an idea a request or a decision names takes no new basis';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER idea_basis_insert_rules BEFORE INSERT ON idea_basis
  FOR EACH ROW EXECUTE FUNCTION ap_idea_basis_insert();
