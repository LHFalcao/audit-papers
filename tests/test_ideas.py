"""The ideas of a new-method article (phase 2; G11 to G14 of the proposal of 2026-12-21).

An idea is one sentence saying what the article would contribute and one saying the result that
would refute it. The owner writes his own; one role proposes others. Nothing judges whether an
idea is new. The owner sends an idea to gate 1 or rejects it; a rejected idea keeps his reason.
"""
import sqlite3
import unittest

import yaml
from _ideation import CONTRIBUTION, IDEATOR, NIE, OWNER, REFUTED_IF, ZENG, Ideation
from _util import agent, tool
from test_literature import REVIEW
from test_synthesis import NIE_MSE, ZENG_MSE, build, statement

from auditpapers import approvals, charter, ideas, protocol, provenance, store
from auditpapers.provenance import PermissionDenied, Provenance

OTHER = "Channel mixing gives no gain on long horizons"


def elsewhere(case):
    """Another project with a review of its own: a statement a synthesis wrote there and a paper of it."""
    project = store.ensure_project(case.db, "elsewhere", OWNER)
    folder = case.root / "review-elsewhere"
    folder.mkdir()
    (folder / "protocol.yaml").write_text(yaml.safe_dump(REVIEW), encoding="utf-8")
    _, paper, _ = build(case.db, project, protocol.sign(folder, "human:owner", "review_protocol"))
    theirs = store.insert(case.db, "claim", {"project_id": project, "text": "A statement of another project."},
                          Provenance("agent:synthesizer", "synthesis:of-elsewhere", run_ref="run_test"))
    return project, theirs, paper


class TheWords(unittest.TestCase):
    """What "the same words" means for an idea: a rule of this module, pinned pair by pair."""

    def same(self, one, other):
        return ideas.fingerprint(one) == ideas.fingerprint(other)

    def test_case_punctuation_accents_and_articles_do_not_count(self):
        self.assertTrue(self.same("A patch decomposition lowers the error.", "patch decomposition LOWERS error"))
        self.assertTrue(self.same("a naïve baseline is enough", "A naive baseline is enough!"))
        self.assertTrue(self.same("an error below 0.5 is reached", "An error below 0,5 is reached"))

    def test_the_order_of_the_words_counts(self):
        self.assertFalse(self.same("A patch decomposition lowers the error on long horizons",
                                   "On long horizons, a patch decomposition lowers the error"))
        self.assertFalse(self.same("the linear model beats the transformer", "the transformer beats the linear model"))

    def test_a_negation_a_sign_a_connective_and_a_number_count(self):
        for one, other in (("Channel mixing gives no gain on long horizons", "Channel mixing gives a gain on long horizons"),
                           ("The linear model is no worse than the transformer", "The linear model is worse than the transformer"),
                           ("The decomposition does not help", "The decomposition does help"),
                           ("It helps when the horizon > 96", "It helps when the horizon < 96"),
                           ("It gives a change of -5% in error", "It gives a change of 5% in error"),
                           ("It gives a change of \u22125% in error", "It gives a change of 5% in error"),
                           ("It helps when the error \u2264 0.5", "It helps when the error \u2265 0.5"),
                           ("It gives a change of 5% in error", "It gives a change of 5 in error"),
                           ("It improves accuracy and speed", "It improves accuracy or speed"),
                           ("It uses a look-back of 96 steps", "It uses a look-back of 720 steps"),
                           ("An error below 0.5 is reached", "An error below 0.05 is reached")):
            with self.subTest(one=one):
                self.assertFalse(self.same(one, other))

    def test_a_word_of_any_script_is_a_word(self):
        self.assertFalse(self.same("分解 降低 误差", "混合 降低 误差"))
        self.assertEqual(ideas.words("分解 降低 误差"), ["分解", "降低", "误差"])

    def test_the_words_of_a_sentence_are_listed_in_order(self):
        self.assertEqual(ideas.words("The error is <= 0.5 for a horizon of +96, and -5% elsewhere."),
                         ["error", "is", "<=", "0.5", "for", "horizon", "of", "+96", "and", "-5", "%", "elsewhere"])
        self.assertEqual(ideas.words("look-back ETTh1"), ["look", "back", "etth1"])

    def test_the_printed_minus_and_comparison_signs_are_the_signs_typed(self):
        """Final review R-0630: the Unicode minus sign and the signs \u2264 and \u2265 were dropped, so opposite ideas had the same words."""
        self.assertEqual(ideas.words("error \u2264 0.5, \u2265 0.1 and \u22125%"),
                         ["error", "<=", "0.5", ">=", "0.1", "and", "-5", "%"])
        self.assertTrue(self.same("a change of \u22125% in error", "a change of -5% in error"))


class TheOwnersIdea(Ideation):
    def setUp(self):
        super().setUp()
        self.new_method()

    def test_it_is_recorded_in_his_name_with_its_two_sentences_and_its_fingerprint(self):
        idea = self.idea()
        row = self.db.one("SELECT * FROM idea WHERE id = ?", (idea,))
        self.assertEqual((row["project_id"], row["contribution"], row["refuted_if"], row["actor"]),
                         (self.project_id, CONTRIBUTION, REFUTED_IF, "human:owner"))
        self.assertEqual(row["fingerprint"], ideas.fingerprint(CONTRIBUTION))
        self.assertTrue(idea.startswith("ide_"))

    def test_it_may_rest_on_nothing(self):
        idea = self.idea()
        self.assertEqual(self.count("idea_basis"), 0)
        (found,) = ideas.ideas(self.db, self.project_id)
        self.assertEqual((found["id"], found["bases"], found["state"]), (idea, [], "not asked"))

    def test_it_may_rest_on_a_statement_and_on_a_paper_each_with_its_reason(self):
        self.a_review()
        (claim,) = self.synthesize(statement(ZENG, ZENG_MSE))
        idea = self.idea(rests_on=[(claim, "it says where the error is reported"), (self.nie, "the closest method")])
        rows = self.db.query("SELECT kind, record_id, why, actor FROM idea_basis WHERE idea_id = ? ORDER BY id", (idea,))
        self.assertEqual([(row["kind"], row["record_id"], row["why"], row["actor"]) for row in rows],
                         [("statement", claim, "it says where the error is reported", "human:owner"),
                          ("paper", self.nie, "the closest method", "human:owner")])

    def test_a_record_of_another_project_and_an_unknown_one_are_refused_with_the_same_words(self):
        self.a_review()
        _, theirs, their_paper = elsewhere(self)
        said = []
        for record in (theirs, their_paper, "clm_unknown", "pap_unknown"):
            with self.assertRaises(ideas.IdeaError) as caught:
                self.idea(rests_on=[(self.zeng, "close"), (record, "why")])
            said.append(str(caught.exception).replace(record, "X"))
        self.assertEqual(len(set(said)), 1)
        self.assertIn("X is no statement of the review and no paper of this article", said[0])
        self.assertEqual((self.count("idea"), self.count("idea_basis")), (0, 0))

    def test_a_statement_that_went_stale_is_refused_and_the_library_says_so_before_the_database(self):
        self.a_review()
        (stale,) = self.synthesize(statement(NIE, NIE_MSE))
        self.db.execute("UPDATE claim SET stale = 1, stale_reason = 'made stale in a test' WHERE id = ?", (stale,))
        with self.assertRaisesRegex(ideas.IdeaError, "no statement of the review"):
            self.idea(rests_on=[(stale, "why")])
        self.assertEqual(self.count("idea"), 0)

    def test_a_claim_of_an_experiment_and_a_claim_no_synthesis_wrote_are_no_statement_of_the_review(self):
        pid = self.a_review()
        experiment = store.insert(self.db, "experiment", {"project_id": self.project_id, "name": "an-experiment",
                                                          "protocol_id": pid}, tool())
        of_it = store.insert(self.db, "claim", {"project_id": self.project_id, "experiment_id": experiment,
                                                "text": "The method reaches the error of the paper."}, tool())
        loose = store.insert(self.db, "claim", {"project_id": self.project_id, "text": "A claim of nobody's review."},
                             tool(name="tool:synthesis"))
        for record in (of_it, loose):
            with self.assertRaisesRegex(ideas.IdeaError, "no statement of the review"):
                self.idea(rests_on=[(record, "why")])
        self.assertEqual(self.count("idea"), 0)

    def test_a_reason_is_asked_for_each_record_and_a_record_is_named_once(self):
        self.a_review()
        with self.assertRaisesRegex(ideas.IdeaError, "say in one line why"):
            self.idea(rests_on=[(self.zeng, "  ")])
        with self.assertRaisesRegex(ideas.IdeaError, "named twice"):
            self.idea(rests_on=[(self.zeng, "close"), (self.zeng, "closer")])
        self.assertEqual(self.count("idea"), 0)

    def test_only_the_owner_records_his_idea(self):
        for prov in (IDEATOR, agent("agent:planner"), tool(name="tool:ideas")):
            with self.assertRaisesRegex(ideas.IdeaError, "the owner records his idea"):
                self.idea(prov=prov)
        self.assertEqual(self.count("idea"), 0)

    def test_too_few_words_an_empty_sentence_and_a_line_break_are_refused(self):
        for changes, why in (({"contribution": "It helps"}, "too few words"),
                             ({"contribution": "The a an the"}, "too few words"),
                             ({"refuted_if": "   "}, "the result that would refute it is empty"),
                             ({"contribution": "A patch decomposition\nlowers the error"}, "one sentence"),
                             ({"refuted_if": "The error is\nnot lower"}, "one sentence")):
            with self.subTest(changes=changes), self.assertRaisesRegex(ideas.IdeaError, why):
                self.idea(**changes)
        self.assertEqual(self.count("idea"), 0)

    def test_he_may_write_again_the_words_of_an_idea_he_rejected(self):
        first = self.idea()
        ideas.reject(self.db, first, OWNER, reason="too close to what is done")
        again = self.idea()
        self.assertNotEqual(first, again)
        self.assertEqual([found["state"] for found in ideas.ideas(self.db, self.project_id)], ["rejected", "not asked"])


class OnlyInItsTrack(Ideation):
    def test_a_project_with_no_charter_records_no_idea(self):
        self.project_id = store.ensure_project(self.db, "a-pilot", OWNER)
        with self.assertRaisesRegex(ideas.IdeaError, "'a-pilot' is not an article"):
            self.idea()
        self.assertEqual(self.count("idea"), 0)

    def test_the_proposals_of_an_agent_are_refused_there_by_the_library_before_the_database(self):
        self.project_id = store.ensure_project(self.db, "a-pilot", OWNER)
        answer = {"summary": "s", "ideas": [{"contribution": CONTRIBUTION, "refuted_if": REFUTED_IF,
                                            "rests_on": [{"ref": "S1", "why": "it reports the error the idea would lower"}]}]}
        given = {"statements": [], "refs": {}, "keys": {}}
        with self.assertRaisesRegex(ideas.IdeaError, "'a-pilot' is not an article"):
            ideas.record_proposals(self.db, self.project_id, answer, given, run_ref="ida_test")
        self.assertEqual(self.count("idea"), 0)

    def test_a_reproduction_and_a_survey_record_none_and_the_refusal_names_the_track(self):
        for number, kind in enumerate(("reproduction", "survey")):
            self.charter(article_type=kind, version=f"0.{number + 1}.0")
            with self.subTest(kind=kind), self.assertRaises(ideas.IdeaError) as caught:
                self.idea()
            self.assertIn(f"is a {kind} article", str(caught.exception))
            self.assertIn("phase 2 ideation is not in its track", str(caught.exception))
        self.assertEqual(self.count("idea"), 0)

    def test_the_charter_in_force_is_the_one_that_counts(self):
        self.charter()
        self.charter(article_type="new_method", version="0.2.0")
        idea = self.idea()
        self.charter(article_type="reproduction", version="0.3.0")
        with self.assertRaisesRegex(ideas.IdeaError, "not in its track"):
            self.idea(contribution=OTHER)
        with self.assertRaisesRegex(ideas.IdeaError, "not in its track"):
            ideas.select(self.db, idea, OWNER)
        self.assertEqual((self.count("idea"), self.count("approval")), (1, 0))


class TheRequest(Ideation):
    def setUp(self):
        super().setUp()
        self.signed = self.new_method()
        self.a_review()
        (self.claim,) = self.synthesize(statement(ZENG, ZENG_MSE))

    def test_the_owner_sends_an_idea_to_gate_1_in_the_name_of_a_tool_under_the_charter(self):
        idea = self.idea()
        asked = ideas.select(self.db, idea, OWNER)
        row = approvals.get(self.db, asked)
        self.assertEqual((row["gate"], row["action"], row["subject_type"], row["subject_id"], row["state"]),
                         (1, "approve_idea", "idea", idea, "waiting"))
        self.assertEqual((row["requested_by"], row["max_budget_usd"]), ("tool:ideas", 0.0))
        self.assertEqual(row["protocol_sha256"], charter.in_force(self.db, self.project_id)["sha256"])
        self.assertIn("asked by human:owner", row["source"])

    def test_the_request_hashes_the_words_what_they_rest_on_and_the_records_named(self):
        def hashes(**changes):
            given = {"contribution": CONTRIBUTION, "refuted_if": REFUTED_IF,
                     "rests_on": [(self.claim, "the error it reports")]} | changes
            return ideas.bundle(self.db, self.project_id, self.idea(**given))

        base = hashes()
        self.assertEqual(sorted(base), ["code", "config", "data"])
        self.assertEqual(base, hashes())                                  # the same idea written twice
        other_words = hashes(refuted_if="The error on every horizon is not lower than the baseline")
        self.assertNotEqual(other_words["code"], base["code"])
        self.assertEqual((other_words["data"], other_words["config"]), (base["data"], base["config"]))
        other_reason = hashes(rests_on=[(self.claim, "another reason")])
        self.assertNotEqual(other_reason["data"], base["data"])
        self.assertEqual((other_reason["code"], other_reason["config"]), (base["code"], base["config"]))
        (second,) = self.synthesize(statement(NIE, NIE_MSE))
        other_statement = hashes(rests_on=[(second, "the error it reports")])
        self.assertNotEqual(other_statement["config"], base["config"])
        with_paper, with_other = hashes(rests_on=[(self.zeng, "close")]), hashes(rests_on=[(self.nie, "close")])
        self.assertNotEqual(with_paper["config"], with_other["config"])
        self.assertNotEqual(hashes(rests_on=[])["data"], base["data"])

    def test_only_the_owner_sends_an_idea(self):
        idea = self.idea()
        for prov in (IDEATOR, tool(name="tool:ideas")):
            with self.assertRaisesRegex(ideas.IdeaError, "the owner sends an idea to gate 1"):
                ideas.select(self.db, idea, prov)
        self.assertEqual(self.count("approval"), 0)

    def test_an_unknown_idea_is_refused(self):
        with self.assertRaisesRegex(ideas.IdeaError, "no idea ide_unknown is recorded"):
            ideas.select(self.db, "ide_unknown", OWNER)

    def test_the_owner_approves_it_and_the_decision_names_the_idea_and_what_was_hashed(self):
        idea = self.idea(rests_on=[(self.claim, "the error it reports")])
        asked = ideas.select(self.db, idea, OWNER)
        decision = self.decide(asked)
        row = self.db.one("SELECT * FROM decision WHERE id = ?", (decision,))
        self.assertEqual((row["subject_type"], row["subject_id"], row["verdict"], row["approval_id"]),
                         ("idea", idea, "approved", asked))
        self.assertEqual(row["subject_sha256"], approvals.bundle_sha256(ideas.bundle(self.db, self.project_id, idea)))
        self.assertEqual(ideas.approved(self.db, self.project_id)["id"], idea)

    def test_an_idea_is_asked_once_whatever_became_of_the_request(self):
        waiting, approved, rejected = (self.idea(contribution=f"{CONTRIBUTION} of kind {n}") for n in "abc")
        first = ideas.select(self.db, waiting, OWNER)
        second = ideas.select(self.db, approved, OWNER)
        third = ideas.select(self.db, rejected, OWNER)
        self.decide(second)
        self.decide(third, "rejected", "the baseline already does this")
        for idea, why in ((waiting, f"waits at gate 1: {first}"), (approved, f"was approved: {second}"),
                          (rejected, f"was rejected: {third} \\(the baseline already does this\\)")):
            with self.subTest(why=why), self.assertRaisesRegex(ideas.IdeaError, why):
                ideas.select(self.db, idea, OWNER)
        self.assertEqual(self.count("approval"), 3)
        with self.assertRaisesRegex(ideas.IdeaError, "Other words are another idea"):
            ideas.select(self.db, rejected, OWNER)

    def test_a_new_version_of_the_charter_does_not_let_an_idea_be_asked_again(self):
        idea = self.idea()
        self.decide(ideas.select(self.db, idea, OWNER), "rejected", "not now")
        self.charter(article_type="new_method", version="0.2.0")
        with self.assertRaisesRegex(ideas.IdeaError, "was rejected"):
            ideas.select(self.db, idea, OWNER)
        self.assertEqual(self.count("approval"), 1)

    def test_with_two_approved_the_idea_of_the_article_is_the_one_decided_last(self):
        first, second = self.idea(), self.idea(contribution=OTHER)
        asked_second, asked_first = ideas.select(self.db, second, OWNER), ideas.select(self.db, first, OWNER)
        self.decide(asked_second)
        self.assertEqual((ideas.approved(self.db, self.project_id)["id"],
                          ideas.approved(self.db, self.project_id)["others"]), (second, []))
        self.decide(asked_first)
        found = ideas.approved(self.db, self.project_id)
        self.assertEqual((found["id"], found["approval_id"], found["others"]), (first, asked_first, [second]))

    def test_decided_last_is_read_from_the_order_of_the_decisions_also_within_one_instant(self):
        """The time of a decision has milliseconds: two decisions of one instant are told apart by the
        order their rows were written, never by which request was asked first."""
        from unittest import mock
        first, second = (self.idea(contribution=f"{CONTRIBUTION} of kind {n}") for n in "ab")
        asked_first = ideas.select(self.db, first, OWNER)
        asked_second = ideas.select(self.db, second, OWNER)
        with mock.patch("auditpapers.approvals.utcnow", return_value="2026-12-22T00:00:00.000Z"):
            self.decide(asked_second)
            self.decide(asked_first)
        found = ideas.approved(self.db, self.project_id)
        self.assertEqual((found["id"], found["approval_id"], found["others"]), (first, asked_first, [second]))

    def test_a_request_that_waits_or_was_cancelled_is_no_approval(self):
        asked = ideas.select(self.db, self.idea(), OWNER)
        self.assertIsNone(ideas.approved(self.db, self.project_id))
        self.decide(asked)
        approvals.invalidate(self.db, asked, "cancelled in a test", tool(name="tool:gates"))
        self.assertIsNone(ideas.approved(self.db, self.project_id))
        (found,) = ideas.ideas(self.db, self.project_id)
        self.assertEqual(found["state"], "cancelled")


class ARejectionWithNoRequest(Ideation):
    """He rejects an idea he never sent to gate 1 by a decision of his own on it: no request is written."""

    def setUp(self):
        super().setUp()
        self.new_method()

    def test_it_is_a_decision_of_his_on_the_idea_with_his_reason_and_no_request(self):
        idea = self.idea()
        decision = ideas.reject(self.db, idea, OWNER, reason="the baseline already does this")
        row = self.db.one("SELECT * FROM decision WHERE id = ?", (decision,))
        self.assertEqual((row["subject_type"], row["subject_id"], row["verdict"], row["rationale"], row["approval_id"],
                          row["actor"]), ("idea", idea, "rejected", "the baseline already does this", None, "human:owner"))
        self.assertEqual(row["subject_sha256"], approvals.bundle_sha256(ideas.bundle(self.db, self.project_id, idea)))
        self.assertEqual(self.count("approval"), 0)
        (found,) = ideas.ideas(self.db, self.project_id)
        self.assertEqual((found["state"], found["reason"], found["approval_id"]),
                         ("rejected", "the baseline already does this", None))

    def test_only_the_owner_rejects_and_he_says_why(self):
        idea = self.idea()
        for prov in (IDEATOR, tool(name="tool:ideas")):
            with self.assertRaisesRegex(ideas.IdeaError, "the owner rejects an idea"):
                ideas.reject(self.db, idea, prov, reason="no")
        with self.assertRaisesRegex(ideas.IdeaError, "say why"):
            ideas.reject(self.db, idea, OWNER, reason="  ")
        with self.assertRaisesRegex(ideas.IdeaError, "no idea ide_unknown is recorded"):
            ideas.reject(self.db, "ide_unknown", OWNER, reason="no")
        self.assertEqual(self.count("decision", "subject_type = 'idea'"), 0)

    def test_an_idea_at_the_gate_is_decided_in_the_inbox_and_a_rejected_one_is_not_rejected_twice(self):
        waiting, approved, rejected, plain = (self.idea(contribution=f"{CONTRIBUTION} of kind {n}") for n in "abcd")
        first = ideas.select(self.db, waiting, OWNER)
        second = ideas.select(self.db, approved, OWNER)
        third = ideas.select(self.db, rejected, OWNER)
        self.decide(second)
        self.decide(third, "rejected", "not now")
        ideas.reject(self.db, plain, OWNER, reason="not this one")
        before = self.count("decision")
        for idea, why in ((waiting, f"waits at gate 1: {first}.*inbox reject"), (approved, f"was approved: {second}"),
                          (rejected, "was rejected"), (plain, "was rejected")):
            with self.subTest(why=why), self.assertRaisesRegex(ideas.IdeaError, why):
                ideas.reject(self.db, idea, OWNER, reason="again")
        self.assertEqual(self.count("decision"), before)

    def test_an_idea_he_rejected_is_not_sent_to_the_gate(self):
        idea = self.idea()
        ideas.reject(self.db, idea, OWNER, reason="not this one")
        with self.assertRaisesRegex(ideas.IdeaError, "was rejected \\(not this one\\). Other words are another idea"):
            ideas.select(self.db, idea, OWNER)
        self.assertEqual(self.count("approval"), 0)

    def test_an_idea_whose_request_was_cancelled_can_still_be_rejected(self):
        idea = self.idea()
        asked = ideas.select(self.db, idea, OWNER)
        self.decide(asked)
        approvals.invalidate(self.db, asked, "cancelled in a test", tool(name="tool:gates"))
        ideas.reject(self.db, idea, OWNER, reason="after all, no")
        (found,) = ideas.ideas(self.db, self.project_id)
        self.assertEqual((found["state"], found["reason"]), ("rejected", "after all, no"))


class TheListing(Ideation):
    def test_each_idea_comes_with_who_wrote_it_what_it_rests_on_and_its_state(self):
        self.new_method()
        self.a_review()
        (claim,) = self.synthesize(statement(ZENG, ZENG_MSE))
        not_asked = self.idea(rests_on=[(claim, "the error it reports"), (self.nie, "the closest method")])
        waiting, approved, rejected = (self.idea(contribution=f"{CONTRIBUTION} of kind {n}") for n in "abc")
        asked = [ideas.select(self.db, idea, OWNER) for idea in (waiting, approved, rejected)]
        self.decide(asked[1])
        self.decide(asked[2], "rejected", "the baseline already does this")
        found = ideas.ideas(self.db, self.project_id)
        self.assertEqual([(item["id"], item["state"], item["approval_id"], item["reason"]) for item in found],
                         [(not_asked, "not asked", None, None), (waiting, "waiting", asked[0], None),
                          (approved, "approved", asked[1], None),
                          (rejected, "rejected", asked[2], "the baseline already does this")])
        first = found[0]
        self.assertEqual((first["by"], first["contribution"], first["refuted_if"]), ("human:owner", CONTRIBUTION, REFUTED_IF))
        self.assertEqual([(basis["kind"], basis["record_id"], basis["why"]) for basis in first["bases"]],
                         [("statement", claim, "the error it reports"), ("paper", self.nie, "the closest method")])
        self.assertEqual(first["bases"][0]["text"], ZENG)
        self.assertEqual((first["bases"][1]["title"], first["bases"][1]["year"]), ("A Time Series is Worth 64 Words", 2022))
        self.assertEqual(ideas.state(self.db, self.project_id),
                         {"approved": ideas.approved(self.db, self.project_id), "count": 4, "waiting": [asked[0]],
                          "rejected": 1, "not_asked": 1})

    def test_the_ideas_of_another_article_are_not_listed(self):
        self.new_method()
        self.idea()
        elsewhere = store.ensure_project(self.db, "elsewhere", OWNER)
        self.assertEqual(ideas.ideas(self.db, elsewhere), [])
        self.assertEqual(ideas.state(self.db, elsewhere)["count"], 0)


class Guards(Ideation):
    """The database itself, with rows written through `store.insert` around the library."""

    def setUp(self):
        super().setUp()
        self.new_method()
        self.a_review()
        (self.claim,) = self.synthesize(statement(ZENG, ZENG_MSE))

    def row(self, prov=OWNER, contribution=CONTRIBUTION, project=None):
        return store.insert(self.db, "idea", {
            "project_id": project or self.project_id, "contribution": contribution, "refuted_if": REFUTED_IF,
            "fingerprint": ideas.fingerprint(contribution)}, prov)

    def basis(self, idea, record, kind="statement", prov=OWNER, project=None):
        return store.insert(self.db, "idea_basis", {"project_id": project or self.project_id, "idea_id": idea,
                                                    "kind": kind, "record_id": record, "why": "a reason"}, prov)

    def test_an_idea_and_a_basis_are_never_changed_or_deleted(self):
        idea = self.row()
        basis = self.basis(idea, self.claim)
        for sql, why in (("UPDATE idea SET contribution = 'other words' WHERE id = ?", "other words are another idea"),
                         ("DELETE FROM idea WHERE id = ?", "other words are another idea")):
            with self.assertRaisesRegex(sqlite3.IntegrityError, why):
                self.db.execute(sql, (idea,))
        for sql in ("UPDATE idea_basis SET why = 'another' WHERE id = ?", "DELETE FROM idea_basis WHERE id = ?"):
            with self.assertRaisesRegex(sqlite3.IntegrityError, "idea_basis is append-only"):
                self.db.execute(sql, (basis,))

    def test_an_idea_is_recorded_in_a_project_with_a_charter(self):
        elsewhere = store.ensure_project(self.db, "elsewhere", OWNER)
        with self.assertRaisesRegex(sqlite3.IntegrityError, "an idea is recorded in an article"):
            self.row(project=elsewhere)

    def test_a_basis_is_of_a_listed_kind(self):
        idea = self.row()
        with self.assertRaisesRegex(sqlite3.IntegrityError, "a basis is a statement of the review or a paper"):
            self.basis(idea, self.claim, kind="lesson")

    def test_a_basis_names_a_statement_or_a_paper_of_the_idea_s_project(self):
        idea = self.row()
        _, theirs, their_paper = elsewhere(self)
        experiment = store.insert(self.db, "experiment", {"project_id": self.project_id, "name": "an-experiment",
                                                          "protocol_id": self.pid}, tool())
        of_it = store.insert(self.db, "claim", {"project_id": self.project_id, "experiment_id": experiment,
                                                "text": "The method reaches the error of the paper."}, tool())
        (stale,) = self.synthesize(statement(NIE, NIE_MSE))
        self.db.execute("UPDATE claim SET stale = 1, stale_reason = 'made stale in a test' WHERE id = ?", (stale,))
        for kind, record in (("statement", theirs), ("statement", "clm_unknown"), ("statement", of_it),
                             ("statement", stale), ("statement", self.zeng), ("paper", "pap_unknown"),
                             ("paper", their_paper), ("paper", self.claim)):
            with self.subTest(kind=kind, record=record), self.assertRaisesRegex(
                    sqlite3.IntegrityError, "a basis names a statement of the review or a paper of the idea's project"):
                self.basis(idea, record, kind=kind)
        self.basis(idea, self.claim)
        self.basis(idea, self.zeng, kind="paper")
        self.assertEqual(self.count("idea_basis"), 2)

    def test_a_basis_is_written_by_who_wrote_the_idea(self):
        mine, its = self.row(), self.row(prov=IDEATOR, contribution=OTHER)
        with self.assertRaisesRegex(sqlite3.IntegrityError, "what an idea rests on is written by who wrote the idea"):
            self.basis(mine, self.claim, prov=IDEATOR)
        with self.assertRaisesRegex(sqlite3.IntegrityError, "what an idea rests on is written by who wrote the idea"):
            self.basis(its, self.claim, prov=OWNER)
        self.basis(its, self.claim, prov=IDEATOR)

    def test_no_basis_is_added_to_an_idea_a_request_or_a_decision_names(self):
        asked, rejected = self.row(), self.row(contribution=OTHER)
        ideas.select(self.db, asked, OWNER)
        ideas.reject(self.db, rejected, OWNER, reason="not this one")
        for idea in (asked, rejected):
            with self.assertRaisesRegex(sqlite3.IntegrityError, "takes no new basis"):
                self.basis(idea, self.claim)

    def test_the_database_refuses_an_agent_the_fingerprint_of_a_rejected_idea_and_not_a_person(self):
        at_the_gate, plain = self.row(), self.row(contribution=OTHER)
        self.decide(ideas.select(self.db, at_the_gate, OWNER), "rejected", "not now")
        ideas.reject(self.db, plain, OWNER, reason="not this one")
        for words in (CONTRIBUTION, OTHER):
            with self.assertRaisesRegex(sqlite3.IntegrityError, "an agent does not propose again the words of an idea"):
                self.row(prov=IDEATOR, contribution=words)
            self.row(contribution=words)                       # the owner may
        self.row(prov=IDEATOR, contribution="A third idea nobody rejected yet")

    def test_an_approved_idea_or_a_waiting_one_does_not_stop_the_agent_at_the_database(self):
        approved, waiting = self.row(), self.row(contribution=OTHER)
        self.decide(ideas.select(self.db, approved, OWNER))
        ideas.select(self.db, waiting, OWNER)
        self.row(prov=IDEATOR)
        self.row(prov=IDEATOR, contribution=OTHER)

    def test_a_tool_writes_no_idea_and_no_agent_but_the_ideator_does(self):
        for prov in (tool(name="tool:ideas"), agent("agent:planner"), agent("agent:synthesizer")):
            with self.subTest(actor=prov.actor), self.assertRaises(PermissionDenied):
                self.row(prov=prov)
        idea = self.row(prov=IDEATOR)
        with self.assertRaises(PermissionDenied):
            self.basis(idea, self.claim, prov=agent("agent:writer"))

    def test_no_role_reads_the_ideas(self):
        for role, tables in provenance._AGENT_READS.items():
            with self.subTest(role=role):
                self.assertFalse({"idea", "idea_basis"} & set(tables))
        self.assertNotIn("agent:ideator", provenance._AGENT_READS)
        with self.assertRaises(PermissionDenied):
            provenance.check_read("agent:planner", "idea")
