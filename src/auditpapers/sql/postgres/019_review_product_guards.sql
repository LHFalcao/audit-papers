-- PostgreSQL guards for the product of a survey. Same rules as
-- sql/sqlite/019_review_product_guards.sql, whose header states them. A WHEN clause cannot hold
-- a subquery here, so the rules of the insert are one function. An INTEGER column refuses what
-- is not a whole number by itself, so rule 2 needs no code here. Ids are compared byte by byte
-- (COLLATE "C"), as SQLite compares them: "newest" is the same row on both engines whatever the
-- collation of the database.

CREATE TRIGGER review_count_append_only BEFORE UPDATE OR DELETE ON review_count
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER review_count_no_truncate BEFORE TRUNCATE ON review_count
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');

CREATE FUNCTION ap_review_count_rules() RETURNS trigger AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM protocol
                   WHERE id = NEW.protocol_id AND project_id = NEW.project_id AND signed = 1) THEN
        RAISE EXCEPTION 'a count belongs to a signed version of a review of its project';
    END IF;
    IF EXISTS (SELECT 1 FROM review_count
               WHERE report = NEW.report
                 AND (project_id <> NEW.project_id OR protocol_id <> NEW.protocol_id
                      OR state_sha256 <> NEW.state_sha256)) THEN
        RAISE EXCEPTION 'the counts of one report belong to one review and were counted from one state';
    END IF;
    IF EXISTS (SELECT 1 FROM review_count WHERE report = NEW.report)
       AND COALESCE((SELECT report FROM review_count
                     WHERE project_id = NEW.project_id AND protocol_id = NEW.protocol_id
                     ORDER BY id COLLATE "C" DESC LIMIT 1), NEW.report) <> NEW.report THEN
        RAISE EXCEPTION 'a report is written once: a newer report of this review exists';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER review_count_rules BEFORE INSERT ON review_count
  FOR EACH ROW EXECUTE FUNCTION ap_review_count_rules();

-- The trigger binding_names_a_record of migration 013 stays; the function it calls is replaced.
CREATE OR REPLACE FUNCTION ap_binding_names_a_record() RETURNS trigger AS $$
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
            AND EXISTS (SELECT 1 FROM claim_passage WHERE id = NEW.record_id AND project_id = NEW.project_id))
        OR (NEW.kind = 'count' AND NEW.field IS NULL
            AND EXISTS (SELECT 1 FROM review_count c
                        WHERE c.id = NEW.record_id AND c.project_id = NEW.project_id
                          AND NOT EXISTS (SELECT 1 FROM review_count n
                                          WHERE n.project_id = c.project_id AND n.protocol_id = c.protocol_id
                                            AND n.report <> c.report AND n.id COLLATE "C" > c.id))))
    THEN
        RAISE EXCEPTION 'a binding names a record of its project that may be bound: a current metric, a test of a hypothesis with the number it prints, a judged claim that is not stale, a citation, or a count of the newest report of its review';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
