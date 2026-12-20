-- SQLite guards for the manuscript: same rules as sql/postgres/013_manuscript_guards.sql.

CREATE TRIGGER manuscript_no_update BEFORE UPDATE ON manuscript
BEGIN SELECT RAISE(ABORT, 'manuscript is append-only'); END;
CREATE TRIGGER manuscript_no_delete BEFORE DELETE ON manuscript
BEGIN SELECT RAISE(ABORT, 'manuscript is append-only'); END;

-- An outline is approved as it is: a change is a new version.
CREATE TRIGGER manuscript_outline_no_update BEFORE UPDATE ON manuscript_outline
BEGIN SELECT RAISE(ABORT, 'manuscript_outline is append-only; record a new version'); END;
CREATE TRIGGER manuscript_outline_no_delete BEFORE DELETE ON manuscript_outline
BEGIN SELECT RAISE(ABORT, 'manuscript_outline is append-only; record a new version'); END;

CREATE TRIGGER manuscript_section_no_update BEFORE UPDATE ON manuscript_section
BEGIN SELECT RAISE(ABORT, 'manuscript_section is append-only'); END;
CREATE TRIGGER manuscript_section_no_delete BEFORE DELETE ON manuscript_section
BEGIN SELECT RAISE(ABORT, 'manuscript_section is append-only'); END;
-- The roles a section may have. A later migration that adds one replaces this trigger.
CREATE TRIGGER manuscript_section_role BEFORE INSERT ON manuscript_section
WHEN NEW.role NOT IN ('introduction', 'methods', 'results', 'discussion', 'other')
BEGIN SELECT RAISE(ABORT, 'a section is an introduction, methods, results, discussion or other'); END;

-- The text of a statement is what was read and approved: a new wording is a new row.
-- Only `stale` and its reason may change, and only from fresh to stale.
CREATE TRIGGER statement_text_immutable
BEFORE UPDATE OF id, project_id, manuscript_id, section_id, position, text, supersedes_id, withdrawn, actor, source,
                 run_ref, created_at
ON statement
BEGIN SELECT RAISE(ABORT, 'statement text is immutable; insert a superseding row'); END;
CREATE TRIGGER statement_stale_one_way BEFORE UPDATE OF stale, stale_reason ON statement
WHEN NOT (OLD.stale = 0 AND NEW.stale = 1)
BEGIN SELECT RAISE(ABORT, 'a statement only goes from fresh to stale; insert a superseding row'); END;
CREATE TRIGGER statement_no_delete BEFORE DELETE ON statement
BEGIN SELECT RAISE(ABORT, 'statement cannot be deleted'); END;
-- ADR-060: the writer proposes statements for the methods and the results; the introduction
-- and the discussion are the owner's. An agent revises or withdraws only what an agent wrote.
CREATE TRIGGER statement_by_an_agent BEFORE INSERT ON statement
WHEN substr(NEW.actor, 1, 6) = 'agent:' AND (
     COALESCE((SELECT role FROM manuscript_section WHERE id = NEW.section_id), '') NOT IN ('methods', 'results')
  OR (NEW.supersedes_id IS NOT NULL
      AND COALESCE((SELECT substr(actor, 1, 6) FROM statement WHERE id = NEW.supersedes_id), '') <> 'agent:'))
BEGIN SELECT RAISE(ABORT, 'an agent writes only in a methods or results section, and revises only what an agent wrote'); END;

CREATE TRIGGER binding_no_update BEFORE UPDATE ON binding
BEGIN SELECT RAISE(ABORT, 'binding is append-only'); END;
CREATE TRIGGER binding_no_delete BEFORE DELETE ON binding
BEGIN SELECT RAISE(ABORT, 'binding is append-only'); END;
-- A binding names a record of its own project, of a listed kind, that may be bound when it is
-- written: a current metric, a recorded test of a hypothesis (with the number it prints), a
-- judged claim that is not stale, or a citation link to a passage. A later migration that adds
-- a kind, a test or a number replaces this trigger. Every term of the condition is true or
-- false, never NULL: a NULL would let the row through.
CREATE TRIGGER binding_names_a_record BEFORE INSERT ON binding
WHEN NOT (
     (NEW.kind = 'metric' AND NEW.field IS NULL
      AND EXISTS (SELECT 1 FROM metric WHERE id = NEW.record_id AND project_id = NEW.project_id
                                         AND status = 'current'))
  OR (NEW.kind = 'analysis'
      AND COALESCE(NEW.field, '') IN ('p_value', 'adjusted_p_value', 'statistic', 'mean_difference', 'n', 'alpha')
      AND EXISTS (SELECT 1 FROM analysis WHERE id = NEW.record_id AND project_id = NEW.project_id
                                           AND test IN ('hypothesis_test', 'diebold_mariano')))
  OR (NEW.kind = 'claim' AND NEW.field IS NULL
      AND EXISTS (SELECT 1 FROM claim WHERE id = NEW.record_id AND project_id = NEW.project_id
                                        AND stale = 0 AND assessment <> 'proposed'))
  OR (NEW.kind = 'citation' AND NEW.field IS NULL
      AND EXISTS (SELECT 1 FROM claim_passage WHERE id = NEW.record_id AND project_id = NEW.project_id)))
BEGIN SELECT RAISE(ABORT, 'a binding names a record of its project that may be bound: a current metric, a test of a hypothesis with the number it prints, a judged claim that is not stale, or a citation'); END;

-- A build is what was approved: only its staleness may change, once.
CREATE TRIGGER manuscript_build_frozen
BEFORE UPDATE OF id, project_id, manuscript_id, outline_id, tex_uri, tex_sha256, bib_uri, bib_sha256, made_from_json,
                 made_from_sha256, actor, source, run_ref, created_at
ON manuscript_build
BEGIN SELECT RAISE(ABORT, 'a build is immutable; build again'); END;
CREATE TRIGGER manuscript_build_stale_one_way BEFORE UPDATE OF stale, stale_reason ON manuscript_build
WHEN NOT (OLD.stale = 0 AND NEW.stale = 1)
BEGIN SELECT RAISE(ABORT, 'a build only goes from fresh to stale; build again'); END;
CREATE TRIGGER manuscript_build_no_delete BEFORE DELETE ON manuscript_build
BEGIN SELECT RAISE(ABORT, 'a build cannot be deleted'); END;

CREATE TRIGGER manuscript_build_binding_no_update BEFORE UPDATE ON manuscript_build_binding
BEGIN SELECT RAISE(ABORT, 'manuscript_build_binding is append-only'); END;
CREATE TRIGGER manuscript_build_binding_no_delete BEFORE DELETE ON manuscript_build_binding
BEGIN SELECT RAISE(ABORT, 'manuscript_build_binding is append-only'); END;
