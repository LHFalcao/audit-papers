-- SQLite guards for the submission (phase 10). Same rules as sql/postgres/017_submission_guards.sql.
--   1. Both tables are append-only.
--   2. A submission is of a build that holds this text, is not stale and was approved at gate 4.
--   3. A submission is of a bundle of that build: an artifact of kind 'package' of the same
--      project, with this hash, not stale, that depends on the build.
-- That the internal review was closed for the build when the bundle was made, and that the
-- bundle on disk is still the one recorded, are checked by code (submission.py).

CREATE TRIGGER keep_out_list_no_update BEFORE UPDATE ON keep_out_list
BEGIN SELECT RAISE(ABORT, 'keep_out_list is append-only: record the list again'); END;
CREATE TRIGGER keep_out_list_no_delete BEFORE DELETE ON keep_out_list
BEGIN SELECT RAISE(ABORT, 'keep_out_list is append-only: record the list again'); END;

CREATE TRIGGER venue_submission_no_update BEFORE UPDATE ON venue_submission
BEGIN SELECT RAISE(ABORT, 'venue_submission is append-only'); END;
CREATE TRIGGER venue_submission_no_delete BEFORE DELETE ON venue_submission
BEGIN SELECT RAISE(ABORT, 'venue_submission is append-only'); END;

CREATE TRIGGER venue_submission_approved_build BEFORE INSERT ON venue_submission
WHEN NOT EXISTS (SELECT 1 FROM manuscript_build
                 WHERE id = NEW.build_id AND project_id = NEW.project_id AND tex_sha256 = NEW.tex_sha256
                   AND stale = 0)
  OR NOT EXISTS (SELECT 1 FROM approval
                 WHERE project_id = NEW.project_id AND gate = 4 AND subject_type = 'manuscript_build'
                   AND subject_id = NEW.build_id AND state = 'approved')
BEGIN SELECT RAISE(ABORT, 'a submission is of a build that holds this text, is not stale and was approved at gate 4'); END;

CREATE TRIGGER venue_submission_its_bundle BEFORE INSERT ON venue_submission
WHEN NOT EXISTS (SELECT 1 FROM artifact
                 WHERE id = NEW.bundle_id AND project_id = NEW.project_id AND kind = 'package'
                   AND sha256 = NEW.bundle_sha256 AND stale = 0)
  OR NOT EXISTS (SELECT 1 FROM dependency
                 WHERE project_id = NEW.project_id AND dependent_type = 'artifact' AND dependent_id = NEW.bundle_id
                   AND depends_on_type = 'manuscript_build' AND depends_on_id = NEW.build_id)
BEGIN SELECT RAISE(ABORT, 'a submission is of a bundle of this build: a package of the project, with this hash, not stale'); END;
