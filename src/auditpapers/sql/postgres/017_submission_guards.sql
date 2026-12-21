-- PostgreSQL guards for the submission (phase 10). Same rules as
-- sql/sqlite/017_submission_guards.sql, whose header states them. A WHEN clause cannot hold a
-- subquery here, so the rules of the insert are functions, as in 015_charter_guards.sql.

CREATE TRIGGER keep_out_list_append_only BEFORE UPDATE OR DELETE ON keep_out_list
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only: record the list again');
CREATE TRIGGER keep_out_list_no_truncate BEFORE TRUNCATE ON keep_out_list
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');

CREATE TRIGGER venue_submission_append_only BEFORE UPDATE OR DELETE ON venue_submission
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER venue_submission_no_truncate BEFORE TRUNCATE ON venue_submission
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');

CREATE FUNCTION ap_submission_approved_build() RETURNS trigger AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM manuscript_build
                   WHERE id = NEW.build_id AND project_id = NEW.project_id AND tex_sha256 = NEW.tex_sha256
                     AND stale = 0)
       OR NOT EXISTS (SELECT 1 FROM approval
                      WHERE project_id = NEW.project_id AND gate = 4 AND subject_type = 'manuscript_build'
                        AND subject_id = NEW.build_id AND state = 'approved') THEN
        RAISE EXCEPTION 'a submission is of a build that holds this text, is not stale and was approved at gate 4';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER venue_submission_approved_build BEFORE INSERT ON venue_submission
  FOR EACH ROW EXECUTE FUNCTION ap_submission_approved_build();

CREATE FUNCTION ap_submission_its_bundle() RETURNS trigger AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM artifact
                   WHERE id = NEW.bundle_id AND project_id = NEW.project_id AND kind = 'package'
                     AND sha256 = NEW.bundle_sha256 AND stale = 0)
       OR NOT EXISTS (SELECT 1 FROM dependency
                      WHERE project_id = NEW.project_id AND dependent_type = 'artifact'
                        AND dependent_id = NEW.bundle_id AND depends_on_type = 'manuscript_build'
                        AND depends_on_id = NEW.build_id) THEN
        RAISE EXCEPTION 'a submission is of a bundle of this build: a package of the project, with this hash, not stale';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER venue_submission_its_bundle BEFORE INSERT ON venue_submission
  FOR EACH ROW EXECUTE FUNCTION ap_submission_its_bundle();
