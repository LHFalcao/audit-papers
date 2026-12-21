-- PostgreSQL guards for the internal review (phase 9). Same rules as
-- sql/sqlite/016_internal_review_guards.sql, whose header states them.

CREATE TRIGGER manuscript_review_append_only BEFORE UPDATE OR DELETE ON manuscript_review
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER manuscript_review_no_truncate BEFORE TRUNCATE ON manuscript_review
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER manuscript_review_profile BEFORE INSERT ON manuscript_review
  FOR EACH ROW WHEN (NEW.profile NOT IN ('statistician', 'results_auditor', 'reproducibility_assessor',
                                         'devils_advocate', 'board', 'language_editor'))
  EXECUTE FUNCTION ap_forbid('a reading is of a listed profile');

CREATE FUNCTION ap_review_fresh_build() RETURNS trigger AS $$
BEGIN
    IF COALESCE((SELECT stale FROM manuscript_build WHERE id = NEW.build_id), 1) <> 0 THEN
        RAISE EXCEPTION 'a stale build is not reviewed: build again';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER manuscript_review_fresh_build BEFORE INSERT ON manuscript_review
  FOR EACH ROW EXECUTE FUNCTION ap_review_fresh_build();

CREATE TRIGGER review_comment_append_only BEFORE UPDATE OR DELETE ON review_comment
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER review_comment_no_truncate BEFORE TRUNCATE ON review_comment
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER review_comment_listed BEFORE INSERT ON review_comment
  FOR EACH ROW WHEN (NEW.severity NOT IN ('critical', 'major', 'minor')
                     OR NEW.target_kind NOT IN ('statement', 'claim', 'run', 'section', 'citation'))
  EXECUTE FUNCTION ap_forbid('a comment is critical, major or minor and points at a statement, a claim, a run, a section or a citation');

CREATE TRIGGER comment_resolution_append_only BEFORE UPDATE OR DELETE ON comment_resolution
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only: resolve the comment again');
CREATE TRIGGER comment_resolution_no_truncate BEFORE TRUNCATE ON comment_resolution
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER comment_resolution_listed BEFORE INSERT ON comment_resolution
  FOR EACH ROW WHEN (NEW.resolution NOT IN ('fix', 'limitation', 'rejected')
                     OR (NEW.statement_id IS NOT NULL AND NEW.resolution <> 'limitation'))
  EXECUTE FUNCTION ap_forbid('a comment is resolved as fix, limitation or rejected, and only a limitation names a statement');
