-- PostgreSQL guards for the manuscript: same rules as sql/sqlite/013_manuscript_guards.sql,
-- plus a guard against TRUNCATE, which fires no row trigger.
-- STATUS: written, not executed in the session that created it (no PostgreSQL available
-- there). Run tests/test_postgres.py against a PostgreSQL instance before relying on this file.

CREATE TRIGGER manuscript_append_only BEFORE UPDATE OR DELETE ON manuscript
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER manuscript_outline_append_only BEFORE UPDATE OR DELETE ON manuscript_outline
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only; record a new version');
CREATE TRIGGER manuscript_section_append_only BEFORE UPDATE OR DELETE ON manuscript_section
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only');

CREATE FUNCTION ap_manuscript_section_role() RETURNS trigger AS $$
BEGIN
    IF NEW.role NOT IN ('introduction', 'methods', 'results', 'discussion', 'other') THEN
        RAISE EXCEPTION 'a section is an introduction, methods, results, discussion or other';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER manuscript_section_role BEFORE INSERT ON manuscript_section
  FOR EACH ROW EXECUTE FUNCTION ap_manuscript_section_role();

CREATE TRIGGER statement_text_immutable
  BEFORE UPDATE OF id, project_id, manuscript_id, section_id, position, text, supersedes_id, withdrawn, actor, source,
                   run_ref, created_at
  ON statement FOR EACH ROW EXECUTE FUNCTION ap_forbid('statement text is immutable; insert a superseding row');
CREATE TRIGGER statement_stale_one_way BEFORE UPDATE OF stale, stale_reason ON statement
  FOR EACH ROW WHEN (NOT (OLD.stale = 0 AND NEW.stale = 1))
  EXECUTE FUNCTION ap_forbid('a statement only goes from fresh to stale; insert a superseding row');
CREATE TRIGGER statement_no_delete BEFORE DELETE ON statement
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('statement cannot be deleted');

CREATE FUNCTION ap_statement_by_an_agent() RETURNS trigger AS $$
BEGIN
    IF substr(NEW.actor, 1, 6) = 'agent:' AND (
           COALESCE((SELECT role FROM manuscript_section WHERE id = NEW.section_id), '') NOT IN ('methods', 'results')
        OR (NEW.supersedes_id IS NOT NULL
            AND COALESCE((SELECT substr(actor, 1, 6) FROM statement WHERE id = NEW.supersedes_id), '') <> 'agent:'))
    THEN
        RAISE EXCEPTION 'an agent writes only in a methods or results section, and revises only what an agent wrote';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER statement_by_an_agent BEFORE INSERT ON statement
  FOR EACH ROW EXECUTE FUNCTION ap_statement_by_an_agent();

CREATE TRIGGER binding_append_only BEFORE UPDATE OR DELETE ON binding
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only');

CREATE FUNCTION ap_binding_names_a_record() RETURNS trigger AS $$
BEGIN
    IF NOT (
           (NEW.kind = 'metric' AND NEW.field IS NULL
            AND EXISTS (SELECT 1 FROM metric WHERE id = NEW.record_id AND project_id = NEW.project_id
                                               AND status = 'current'))
        OR (NEW.kind = 'analysis'
            AND COALESCE(NEW.field, '') IN ('p_value', 'adjusted_p_value', 'statistic', 'mean_difference', 'n',
                                            'alpha')
            AND EXISTS (SELECT 1 FROM analysis WHERE id = NEW.record_id AND project_id = NEW.project_id
                                                 AND test IN ('hypothesis_test', 'diebold_mariano')))
        OR (NEW.kind = 'claim' AND NEW.field IS NULL
            AND EXISTS (SELECT 1 FROM claim WHERE id = NEW.record_id AND project_id = NEW.project_id
                                              AND stale = 0 AND assessment <> 'proposed'))
        OR (NEW.kind = 'citation' AND NEW.field IS NULL
            AND EXISTS (SELECT 1 FROM claim_passage WHERE id = NEW.record_id AND project_id = NEW.project_id)))
    THEN
        RAISE EXCEPTION 'a binding names a record of its project that may be bound: a current metric, a test of a hypothesis with the number it prints, a judged claim that is not stale, or a citation';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER binding_names_a_record BEFORE INSERT ON binding
  FOR EACH ROW EXECUTE FUNCTION ap_binding_names_a_record();

CREATE TRIGGER manuscript_build_frozen
  BEFORE UPDATE OF id, project_id, manuscript_id, outline_id, tex_uri, tex_sha256, bib_uri, bib_sha256,
                   made_from_json, made_from_sha256, actor, source, run_ref, created_at
  ON manuscript_build FOR EACH ROW EXECUTE FUNCTION ap_forbid('a build is immutable; build again');
CREATE TRIGGER manuscript_build_stale_one_way BEFORE UPDATE OF stale, stale_reason ON manuscript_build
  FOR EACH ROW WHEN (NOT (OLD.stale = 0 AND NEW.stale = 1))
  EXECUTE FUNCTION ap_forbid('a build only goes from fresh to stale; build again');
CREATE TRIGGER manuscript_build_no_delete BEFORE DELETE ON manuscript_build
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('a build cannot be deleted');
CREATE TRIGGER manuscript_build_binding_append_only BEFORE UPDATE OR DELETE ON manuscript_build_binding
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only');

CREATE TRIGGER manuscript_no_truncate BEFORE TRUNCATE ON manuscript
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER manuscript_outline_no_truncate BEFORE TRUNCATE ON manuscript_outline
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER manuscript_section_no_truncate BEFORE TRUNCATE ON manuscript_section
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER statement_no_truncate BEFORE TRUNCATE ON statement
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER binding_no_truncate BEFORE TRUNCATE ON binding
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER manuscript_build_no_truncate BEFORE TRUNCATE ON manuscript_build
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER manuscript_build_binding_no_truncate BEFORE TRUNCATE ON manuscript_build_binding
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
