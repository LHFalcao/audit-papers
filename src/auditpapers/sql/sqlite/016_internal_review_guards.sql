-- SQLite guards for the internal review (phase 9). Same rules as
-- sql/postgres/016_internal_review_guards.sql.
--   1. The three tables are append-only.
--   2. A reading is of a listed profile and of a build that is not stale when it is recorded.
--   3. A comment has a listed severity and points at a listed kind of thing.
--   4. A resolution is one of the three answers; a limitation may name a statement, the others
--      name none.
-- That a comment points at something of its build, and that a judge is not of the family that
-- wrote the text, are checked by code (manuscript_review.py): the database cannot read who
-- wrote a statement from the record of the call. A later migration that adds a profile, a
-- severity, a kind or an answer replaces the trigger that lists them.

CREATE TRIGGER manuscript_review_no_update BEFORE UPDATE ON manuscript_review
BEGIN SELECT RAISE(ABORT, 'manuscript_review is append-only'); END;
CREATE TRIGGER manuscript_review_no_delete BEFORE DELETE ON manuscript_review
BEGIN SELECT RAISE(ABORT, 'manuscript_review is append-only'); END;
CREATE TRIGGER manuscript_review_profile BEFORE INSERT ON manuscript_review
WHEN NEW.profile NOT IN ('statistician', 'results_auditor', 'reproducibility_assessor', 'devils_advocate', 'board',
                         'language_editor')
BEGIN SELECT RAISE(ABORT, 'a reading is of a listed profile'); END;
CREATE TRIGGER manuscript_review_fresh_build BEFORE INSERT ON manuscript_review
WHEN COALESCE((SELECT stale FROM manuscript_build WHERE id = NEW.build_id), 1) <> 0
BEGIN SELECT RAISE(ABORT, 'a stale build is not reviewed: build again'); END;

CREATE TRIGGER review_comment_no_update BEFORE UPDATE ON review_comment
BEGIN SELECT RAISE(ABORT, 'review_comment is append-only'); END;
CREATE TRIGGER review_comment_no_delete BEFORE DELETE ON review_comment
BEGIN SELECT RAISE(ABORT, 'review_comment is append-only'); END;
CREATE TRIGGER review_comment_listed BEFORE INSERT ON review_comment
WHEN NEW.severity NOT IN ('critical', 'major', 'minor')
  OR NEW.target_kind NOT IN ('statement', 'claim', 'run', 'section', 'citation')
BEGIN SELECT RAISE(ABORT, 'a comment is critical, major or minor and points at a statement, a claim, a run, a section or a citation'); END;

CREATE TRIGGER comment_resolution_no_update BEFORE UPDATE ON comment_resolution
BEGIN SELECT RAISE(ABORT, 'comment_resolution is append-only: resolve the comment again'); END;
CREATE TRIGGER comment_resolution_no_delete BEFORE DELETE ON comment_resolution
BEGIN SELECT RAISE(ABORT, 'comment_resolution is append-only: resolve the comment again'); END;
CREATE TRIGGER comment_resolution_listed BEFORE INSERT ON comment_resolution
WHEN NEW.resolution NOT IN ('fix', 'limitation', 'rejected')
  OR (NEW.statement_id IS NOT NULL AND NEW.resolution <> 'limitation')
BEGIN SELECT RAISE(ABORT, 'a comment is resolved as fix, limitation or rejected, and only a limitation names a statement'); END;
