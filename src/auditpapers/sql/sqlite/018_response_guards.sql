-- SQLite guards for the answer to reviewers (phase 11). Same rules as
-- sql/postgres/018_response_guards.sql.
--   1. The four tables are append-only.
--   2. A review received answers a submission of its project.
--   3. A response item is of a review of its project; a decision is of an item of its project.
--   4. A resubmission answers a submission of its project that has a review received, with
--      another submission of the project.
--   5. The letter of a resubmission is a build of the project that holds this text, is not stale
--      and was approved at gate 4.
--   6. That letter is a build of the letter opened for the reviews the resubmission answers.
--   7. The diff of a resubmission is a stored list of the project with this hash.
--   8. A resubmission waits while an item an agent proposed for those reviews has no decision.
--   9. A submission that was answered takes no new review, and its reviews no new item or
--      decision: the resubmission closes the round.
-- That the diff is of the two builds, that each review has an item and that an accepted change
-- of the text was made are checked by code (response.py).

CREATE TRIGGER review_received_no_update BEFORE UPDATE ON review_received
BEGIN SELECT RAISE(ABORT, 'review_received is append-only'); END;
CREATE TRIGGER review_received_no_delete BEFORE DELETE ON review_received
BEGIN SELECT RAISE(ABORT, 'review_received is append-only'); END;

CREATE TRIGGER response_item_no_update BEFORE UPDATE ON response_item
BEGIN SELECT RAISE(ABORT, 'response_item is append-only: write another item, and reject this one'); END;
CREATE TRIGGER response_item_no_delete BEFORE DELETE ON response_item
BEGIN SELECT RAISE(ABORT, 'response_item is append-only: write another item, and reject this one'); END;

CREATE TRIGGER response_decision_no_update BEFORE UPDATE ON response_decision
BEGIN SELECT RAISE(ABORT, 'response_decision is append-only: decide the item again'); END;
CREATE TRIGGER response_decision_no_delete BEFORE DELETE ON response_decision
BEGIN SELECT RAISE(ABORT, 'response_decision is append-only: decide the item again'); END;

CREATE TRIGGER resubmission_no_update BEFORE UPDATE ON resubmission
BEGIN SELECT RAISE(ABORT, 'resubmission is append-only'); END;
CREATE TRIGGER resubmission_no_delete BEFORE DELETE ON resubmission
BEGIN SELECT RAISE(ABORT, 'resubmission is append-only'); END;

CREATE TRIGGER review_received_its_submission BEFORE INSERT ON review_received
WHEN NOT EXISTS (SELECT 1 FROM venue_submission WHERE id = NEW.submission_id AND project_id = NEW.project_id)
BEGIN SELECT RAISE(ABORT, 'a review received answers a submission of its project'); END;

CREATE TRIGGER response_item_its_review BEFORE INSERT ON response_item
WHEN NOT EXISTS (SELECT 1 FROM review_received WHERE id = NEW.review_id AND project_id = NEW.project_id)
BEGIN SELECT RAISE(ABORT, 'a response item is of a review of its project'); END;

CREATE TRIGGER response_decision_its_item BEFORE INSERT ON response_decision
WHEN NOT EXISTS (SELECT 1 FROM response_item WHERE id = NEW.item_id AND project_id = NEW.project_id)
BEGIN SELECT RAISE(ABORT, 'a decision is of an item of its project'); END;

CREATE TRIGGER resubmission_its_submissions BEFORE INSERT ON resubmission
WHEN NOT EXISTS (SELECT 1 FROM review_received
                 WHERE submission_id = NEW.answers_submission_id AND project_id = NEW.project_id)
  OR NOT EXISTS (SELECT 1 FROM venue_submission WHERE id = NEW.submission_id AND project_id = NEW.project_id)
BEGIN SELECT RAISE(ABORT, 'a resubmission answers a submission of its project that has a review received, with another submission of the project'); END;

CREATE TRIGGER resubmission_approved_letter BEFORE INSERT ON resubmission
WHEN NOT EXISTS (SELECT 1 FROM manuscript_build
                 WHERE id = NEW.letter_build_id AND project_id = NEW.project_id
                   AND tex_sha256 = NEW.letter_tex_sha256 AND stale = 0)
  OR NOT EXISTS (SELECT 1 FROM approval
                 WHERE project_id = NEW.project_id AND gate = 4 AND subject_type = 'manuscript_build'
                   AND subject_id = NEW.letter_build_id AND state = 'approved')
BEGIN SELECT RAISE(ABORT, 'the letter of a resubmission is a build that holds this text, is not stale and was approved at gate 4'); END;

-- The three below hold in the database what response.py checks before it writes. The first speaks
-- only when the answered submission has a review, so that one guard names each fault.
CREATE TRIGGER resubmission_its_letter BEFORE INSERT ON resubmission
WHEN EXISTS (SELECT 1 FROM review_received
             WHERE submission_id = NEW.answers_submission_id AND project_id = NEW.project_id)
 AND NOT EXISTS (SELECT 1 FROM manuscript_build b JOIN review_received r ON r.letter_manuscript_id = b.manuscript_id
                 WHERE b.id = NEW.letter_build_id AND r.submission_id = NEW.answers_submission_id
                   AND r.project_id = NEW.project_id)
BEGIN SELECT RAISE(ABORT, 'the letter of a resubmission is a build of the letter opened for the reviews it answers'); END;

CREATE TRIGGER resubmission_its_diff BEFORE INSERT ON resubmission
WHEN NOT EXISTS (SELECT 1 FROM artifact
                 WHERE id = NEW.diff_id AND project_id = NEW.project_id AND kind = 'report' AND format = 'diff'
                   AND sha256 = NEW.diff_sha256)
BEGIN SELECT RAISE(ABORT, 'the diff of a resubmission is a stored list of this project with this hash'); END;

CREATE TRIGGER resubmission_every_item_decided BEFORE INSERT ON resubmission
WHEN EXISTS (SELECT 1 FROM response_item i JOIN review_received r ON r.id = i.review_id
             WHERE r.submission_id = NEW.answers_submission_id AND r.project_id = NEW.project_id
               AND substr(i.actor, 1, 6) <> 'human:'
               AND NOT EXISTS (SELECT 1 FROM response_decision d WHERE d.item_id = i.id))
BEGIN SELECT RAISE(ABORT, 'a resubmission waits while an item an agent proposed has no decision of the owner'); END;

-- The resubmission closes its round: nothing is written to it afterwards.
CREATE TRIGGER review_received_open_round BEFORE INSERT ON review_received
WHEN EXISTS (SELECT 1 FROM resubmission WHERE answers_submission_id = NEW.submission_id)
BEGIN SELECT RAISE(ABORT, 'a submission that was answered takes no new review'); END;

CREATE TRIGGER response_item_open_round BEFORE INSERT ON response_item
WHEN EXISTS (SELECT 1 FROM review_received r JOIN resubmission s ON s.answers_submission_id = r.submission_id
             WHERE r.id = NEW.review_id)
BEGIN SELECT RAISE(ABORT, 'a review of a submission that was answered takes no new item'); END;

CREATE TRIGGER response_decision_open_round BEFORE INSERT ON response_decision
WHEN EXISTS (SELECT 1 FROM resubmission s JOIN review_received r ON r.submission_id = s.answers_submission_id
             JOIN response_item i ON i.review_id = r.id
             WHERE i.id = NEW.item_id)
BEGIN SELECT RAISE(ABORT, 'an item of a submission that was answered takes no new decision'); END;
