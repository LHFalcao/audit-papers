-- SQLite guards for the ideation tables. Same rules as sql/postgres/020_ideation_guards.sql.
-- Every term of a WHEN is true or false, never NULL: a NULL would let the row through.
--
--   1. an idea and a basis are never changed or deleted
--   2. an idea is recorded in an article: a project with a charter
--   3. an idea of the ideator does not carry the fingerprint of an idea of its project the owner
--      rejected (a decision of his on the idea, with or without a request of gate 1): G13. The
--      fingerprint is the writer's; this guard catches code that forgets the check, not a
--      writer that gives another fingerprint
--   4. a basis is of a kind listed here, names a statement of the review that is not stale or a
--      paper, of the idea's project, and is written by who wrote the idea
--   5. no basis is added to an idea a request or a decision names: what he was shown stays

CREATE TRIGGER idea_no_update BEFORE UPDATE ON idea
BEGIN SELECT RAISE(ABORT, 'idea is append-only: other words are another idea'); END;
CREATE TRIGGER idea_no_delete BEFORE DELETE ON idea
BEGIN SELECT RAISE(ABORT, 'idea is append-only: other words are another idea'); END;
CREATE TRIGGER idea_basis_no_update BEFORE UPDATE ON idea_basis
BEGIN SELECT RAISE(ABORT, 'idea_basis is append-only'); END;
CREATE TRIGGER idea_basis_no_delete BEFORE DELETE ON idea_basis
BEGIN SELECT RAISE(ABORT, 'idea_basis is append-only'); END;

CREATE TRIGGER idea_in_an_article BEFORE INSERT ON idea
WHEN NOT EXISTS (SELECT 1 FROM charter WHERE project_id = NEW.project_id)
BEGIN SELECT RAISE(ABORT, 'an idea is recorded in an article: a project with a signed charter'); END;

CREATE TRIGGER idea_of_an_agent_not_rejected_words BEFORE INSERT ON idea
WHEN NEW.actor = 'agent:ideator' AND EXISTS (
     SELECT 1 FROM decision d JOIN idea i ON i.id = d.subject_id AND i.project_id = d.project_id
     WHERE d.project_id = NEW.project_id AND d.subject_type = 'idea' AND d.verdict = 'rejected'
       AND i.fingerprint = NEW.fingerprint)
BEGIN SELECT RAISE(ABORT, 'an agent does not propose again the words of an idea the owner rejected'); END;

CREATE TRIGGER idea_basis_kind BEFORE INSERT ON idea_basis
WHEN NEW.kind NOT IN ('statement', 'paper')
BEGIN SELECT RAISE(ABORT, 'a basis is a statement of the review or a paper'); END;

CREATE TRIGGER idea_basis_names_a_record BEFORE INSERT ON idea_basis
WHEN NEW.kind IN ('statement', 'paper') AND NOT (
     (NEW.kind = 'statement'
      AND EXISTS (SELECT 1 FROM claim WHERE id = NEW.record_id AND project_id = NEW.project_id
                                        AND experiment_id IS NULL AND stale = 0))
  OR (NEW.kind = 'paper'
      AND EXISTS (SELECT 1 FROM paper WHERE id = NEW.record_id AND project_id = NEW.project_id)))
BEGIN SELECT RAISE(ABORT, 'a basis names a statement of the review or a paper of the idea''s project'); END;

CREATE TRIGGER idea_basis_by_the_author BEFORE INSERT ON idea_basis
WHEN NOT EXISTS (SELECT 1 FROM idea WHERE id = NEW.idea_id AND project_id = NEW.project_id
                                      AND actor = NEW.actor)
BEGIN SELECT RAISE(ABORT, 'what an idea rests on is written by who wrote the idea'); END;

CREATE TRIGGER idea_basis_before_request BEFORE INSERT ON idea_basis
WHEN EXISTS (SELECT 1 FROM approval WHERE project_id = NEW.project_id AND subject_type = 'idea'
                                      AND subject_id = NEW.idea_id)
  OR EXISTS (SELECT 1 FROM decision WHERE project_id = NEW.project_id AND subject_type = 'idea'
                                      AND subject_id = NEW.idea_id)
BEGIN SELECT RAISE(ABORT, 'an idea a request or a decision names takes no new basis'); END;
