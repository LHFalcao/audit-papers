-- SQLite guards for the product of a survey. Same rules as
-- sql/postgres/019_review_product_guards.sql.
--   1. review_count is append-only.
--   2. A count is a whole number (SQLite keeps a text or a fraction in an INTEGER column).
--   3. A count belongs to a signed version of a review of its project.
--   4. The rows of one report belong to one review and were counted from one state.
--   5. No row is added to a report once a newer report of the review exists.
--   6. A statement may be bound to a count of the newest report of its review (the guard of
--      migration 013 is replaced; its four other terms are unchanged).
-- That the state a count was counted from is still the state of the database is checked by code
-- (review_report.current): the hash is computed in Python.

CREATE TRIGGER review_count_no_update BEFORE UPDATE ON review_count
BEGIN SELECT RAISE(ABORT, 'review_count is append-only'); END;
CREATE TRIGGER review_count_no_delete BEFORE DELETE ON review_count
BEGIN SELECT RAISE(ABORT, 'review_count is append-only'); END;

CREATE TRIGGER review_count_is_whole BEFORE INSERT ON review_count
WHEN typeof(NEW.value) <> 'integer'
BEGIN SELECT RAISE(ABORT, 'a count is a whole number'); END;

CREATE TRIGGER review_count_of_a_signed_review BEFORE INSERT ON review_count
WHEN NOT EXISTS (SELECT 1 FROM protocol
                 WHERE id = NEW.protocol_id AND project_id = NEW.project_id AND signed = 1)
BEGIN SELECT RAISE(ABORT, 'a count belongs to a signed version of a review of its project'); END;

CREATE TRIGGER review_count_one_report BEFORE INSERT ON review_count
WHEN EXISTS (SELECT 1 FROM review_count
             WHERE report = NEW.report
               AND (project_id <> NEW.project_id OR protocol_id <> NEW.protocol_id
                    OR state_sha256 <> NEW.state_sha256))
BEGIN SELECT RAISE(ABORT, 'the counts of one report belong to one review and were counted from one state'); END;

CREATE TRIGGER review_count_report_is_newest BEFORE INSERT ON review_count
WHEN EXISTS (SELECT 1 FROM review_count WHERE report = NEW.report)
 AND COALESCE((SELECT report FROM review_count
               WHERE project_id = NEW.project_id AND protocol_id = NEW.protocol_id
               ORDER BY id DESC LIMIT 1), NEW.report) <> NEW.report
BEGIN SELECT RAISE(ABORT, 'a report is written once: a newer report of this review exists'); END;

DROP TRIGGER binding_names_a_record;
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
      AND EXISTS (SELECT 1 FROM claim_passage WHERE id = NEW.record_id AND project_id = NEW.project_id))
  OR (NEW.kind = 'count' AND NEW.field IS NULL
      AND EXISTS (SELECT 1 FROM review_count c
                  WHERE c.id = NEW.record_id AND c.project_id = NEW.project_id
                    AND NOT EXISTS (SELECT 1 FROM review_count n
                                    WHERE n.project_id = c.project_id AND n.protocol_id = c.protocol_id
                                      AND n.report <> c.report AND n.id > c.id))))
BEGIN SELECT RAISE(ABORT, 'a binding names a record of its project that may be bound: a current metric, a test of a hypothesis with the number it prints, a judged claim that is not stale, a citation, or a count of the newest report of its review'); END;
