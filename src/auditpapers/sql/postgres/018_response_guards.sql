-- PostgreSQL guards for the answer to reviewers (phase 11). Same rules as
-- sql/sqlite/018_response_guards.sql, whose header states them. A WHEN clause cannot hold a
-- subquery here, so the rules of the insert are functions, as in 017_submission_guards.sql.

CREATE TRIGGER review_received_append_only BEFORE UPDATE OR DELETE ON review_received
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER review_received_no_truncate BEFORE TRUNCATE ON review_received
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');

CREATE TRIGGER response_item_append_only BEFORE UPDATE OR DELETE ON response_item
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only: write another item, and reject this one');
CREATE TRIGGER response_item_no_truncate BEFORE TRUNCATE ON response_item
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');

CREATE TRIGGER response_decision_append_only BEFORE UPDATE OR DELETE ON response_decision
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only: decide the item again');
CREATE TRIGGER response_decision_no_truncate BEFORE TRUNCATE ON response_decision
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');

CREATE TRIGGER resubmission_append_only BEFORE UPDATE OR DELETE ON resubmission
  FOR EACH ROW EXECUTE FUNCTION ap_forbid('append-only');
CREATE TRIGGER resubmission_no_truncate BEFORE TRUNCATE ON resubmission
  FOR EACH STATEMENT EXECUTE FUNCTION ap_forbid('append-only');

CREATE FUNCTION ap_review_received_its_submission() RETURNS trigger AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM venue_submission WHERE id = NEW.submission_id AND project_id = NEW.project_id) THEN
        RAISE EXCEPTION 'a review received answers a submission of its project';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER review_received_its_submission BEFORE INSERT ON review_received
  FOR EACH ROW EXECUTE FUNCTION ap_review_received_its_submission();

CREATE FUNCTION ap_response_item_its_review() RETURNS trigger AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM review_received WHERE id = NEW.review_id AND project_id = NEW.project_id) THEN
        RAISE EXCEPTION 'a response item is of a review of its project';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER response_item_its_review BEFORE INSERT ON response_item
  FOR EACH ROW EXECUTE FUNCTION ap_response_item_its_review();

CREATE FUNCTION ap_response_decision_its_item() RETURNS trigger AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM response_item WHERE id = NEW.item_id AND project_id = NEW.project_id) THEN
        RAISE EXCEPTION 'a decision is of an item of its project';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER response_decision_its_item BEFORE INSERT ON response_decision
  FOR EACH ROW EXECUTE FUNCTION ap_response_decision_its_item();

CREATE FUNCTION ap_resubmission_its_submissions() RETURNS trigger AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM review_received
                   WHERE submission_id = NEW.answers_submission_id AND project_id = NEW.project_id)
       OR NOT EXISTS (SELECT 1 FROM venue_submission
                      WHERE id = NEW.submission_id AND project_id = NEW.project_id) THEN
        RAISE EXCEPTION 'a resubmission answers a submission of its project that has a review received, with another submission of the project';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER resubmission_its_submissions BEFORE INSERT ON resubmission
  FOR EACH ROW EXECUTE FUNCTION ap_resubmission_its_submissions();

CREATE FUNCTION ap_resubmission_approved_letter() RETURNS trigger AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM manuscript_build
                   WHERE id = NEW.letter_build_id AND project_id = NEW.project_id
                     AND tex_sha256 = NEW.letter_tex_sha256 AND stale = 0)
       OR NOT EXISTS (SELECT 1 FROM approval
                      WHERE project_id = NEW.project_id AND gate = 4 AND subject_type = 'manuscript_build'
                        AND subject_id = NEW.letter_build_id AND state = 'approved') THEN
        RAISE EXCEPTION 'the letter of a resubmission is a build that holds this text, is not stale and was approved at gate 4';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER resubmission_approved_letter BEFORE INSERT ON resubmission
  FOR EACH ROW EXECUTE FUNCTION ap_resubmission_approved_letter();

-- The three below hold in the database what response.py checks before it writes. The first speaks
-- only when the answered submission has a review, so that one guard names each fault.
CREATE FUNCTION ap_resubmission_its_letter() RETURNS trigger AS $$
BEGIN
    IF EXISTS (SELECT 1 FROM review_received
               WHERE submission_id = NEW.answers_submission_id AND project_id = NEW.project_id)
       AND NOT EXISTS (SELECT 1 FROM manuscript_build b JOIN review_received r ON r.letter_manuscript_id = b.manuscript_id
                       WHERE b.id = NEW.letter_build_id AND r.submission_id = NEW.answers_submission_id
                         AND r.project_id = NEW.project_id) THEN
        RAISE EXCEPTION 'the letter of a resubmission is a build of the letter opened for the reviews it answers';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER resubmission_its_letter BEFORE INSERT ON resubmission
  FOR EACH ROW EXECUTE FUNCTION ap_resubmission_its_letter();

CREATE FUNCTION ap_resubmission_its_diff() RETURNS trigger AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM artifact
                   WHERE id = NEW.diff_id AND project_id = NEW.project_id AND kind = 'report' AND format = 'diff'
                     AND sha256 = NEW.diff_sha256) THEN
        RAISE EXCEPTION 'the diff of a resubmission is a stored list of this project with this hash';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER resubmission_its_diff BEFORE INSERT ON resubmission
  FOR EACH ROW EXECUTE FUNCTION ap_resubmission_its_diff();

CREATE FUNCTION ap_resubmission_every_item_decided() RETURNS trigger AS $$
BEGIN
    IF EXISTS (SELECT 1 FROM response_item i JOIN review_received r ON r.id = i.review_id
               WHERE r.submission_id = NEW.answers_submission_id AND r.project_id = NEW.project_id
                 AND substr(i.actor, 1, 6) <> 'human:'
                 AND NOT EXISTS (SELECT 1 FROM response_decision d WHERE d.item_id = i.id)) THEN
        RAISE EXCEPTION 'a resubmission waits while an item an agent proposed has no decision of the owner';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER resubmission_every_item_decided BEFORE INSERT ON resubmission
  FOR EACH ROW EXECUTE FUNCTION ap_resubmission_every_item_decided();

-- The resubmission closes its round: nothing is written to it afterwards.
CREATE FUNCTION ap_review_received_open_round() RETURNS trigger AS $$
BEGIN
    IF EXISTS (SELECT 1 FROM resubmission WHERE answers_submission_id = NEW.submission_id) THEN
        RAISE EXCEPTION 'a submission that was answered takes no new review';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER review_received_open_round BEFORE INSERT ON review_received
  FOR EACH ROW EXECUTE FUNCTION ap_review_received_open_round();

CREATE FUNCTION ap_response_item_open_round() RETURNS trigger AS $$
BEGIN
    IF EXISTS (SELECT 1 FROM review_received r JOIN resubmission s ON s.answers_submission_id = r.submission_id
               WHERE r.id = NEW.review_id) THEN
        RAISE EXCEPTION 'a review of a submission that was answered takes no new item';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER response_item_open_round BEFORE INSERT ON response_item
  FOR EACH ROW EXECUTE FUNCTION ap_response_item_open_round();

CREATE FUNCTION ap_response_decision_open_round() RETURNS trigger AS $$
BEGIN
    IF EXISTS (SELECT 1 FROM resubmission s JOIN review_received r ON r.submission_id = s.answers_submission_id
               JOIN response_item i ON i.review_id = r.id
               WHERE i.id = NEW.item_id) THEN
        RAISE EXCEPTION 'an item of a submission that was answered takes no new decision';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER response_decision_open_round BEFORE INSERT ON response_decision
  FOR EACH ROW EXECUTE FUNCTION ap_response_decision_open_round();
