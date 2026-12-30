"""Where an article stands, read from the database (ADR-061).

An article is a project with a charter in force. Its position is the phases of its track, each
with what the records say of it, and where the next move is. It never shows a phase as closed
because a later one started, and it says so when no record can close a phase or no code runs it.
"""
import datetime
import json
import os
from pathlib import Path
from unittest import mock

import _study
import yaml
from click.testing import CliRunner
from test_charter import complete
from test_gridrun import Runner
from test_literature import REVIEW
from test_synthesis import ZENG_MSE, build, provider, statement

from auditpapers import (
    approvals,
    article,
    charter,
    flow,
    keepout,
    ledger,
    lessons,
    literature_gate,
    literature_report,
    manuscript,
    manuscript_build,
    protocol,
    release,
    response,
    review_conclusions,
    signing,
    store,
    submission,
    synthesis,
)
from auditpapers import literature as lit
from auditpapers import manuscript_review as review
from auditpapers.cli import main
from auditpapers.db import connect
from auditpapers.provenance import Provenance

OWNER = Provenance("human:owner", "tests")
NAME = complete()["id"]


class Article(Runner):
    """A scratch database with a signed charter; a study of the article can be signed and run in it."""

    def charter(self, **changes):
        folder = self.root / "charter"
        folder.mkdir(exist_ok=True)
        (folder / charter.FILE_NAME).write_text(yaml.safe_dump(complete(**changes)), encoding="utf-8")
        out = signing.sign(self.db, folder, OWNER, shown_sha256=charter.load(folder).sha256, contract="charter")
        self.project_id = out["project_id"]
        return out

    def a_study(self, name="the-study", *, sign=True):
        body = _study.body()
        body |= {"id": name, "article": NAME}
        folder = _study.write(self.root / name, body)
        if sign:
            shown = protocol.load(folder, "study_protocol")
            signing.sign(self.db, folder, OWNER, shown_sha256=shown.sha256, contract="study_protocol")
        return folder

    def position(self):
        return article.position(self.db, self.project_id, self.home)

    def phase(self, number):
        (found,) = [phase for phase in self.position().phases if phase.number == number]
        return found


class NotAnArticle(Article):
    def test_a_project_with_no_charter_in_force_has_no_position(self):
        project_id = store.ensure_project(self.db, "a-pilot", OWNER)
        self.assertIsNone(article.position(self.db, project_id, self.home))


class AFreshArticle(Article):
    def test_its_phases_are_those_of_its_track_and_only_the_charter_is_closed(self):
        signed = self.charter()
        found = self.position()
        self.assertEqual((found.project, found.article_type, found.charter["version"]),
                         (NAME, "reproduction", complete()["version"]))
        self.assertEqual(tuple(phase.number for phase in found.phases), charter.TRACKS["reproduction"])
        self.assertEqual([phase.name for phase in found.phases][:2], ["charter", "literature"])
        states = {phase.number: phase.state for phase in found.phases}
        self.assertEqual(states, {0: "closed", 1: "not started", 3: "not started", 4: "not started",
                                  5: "not started", 6: "not started", 7: "not started", 8: "not started",
                                  9: "not started", 10: "not started", 11: "not started", 12: "not started"})
        self.assertIn(signed["decision_id"], self.phase(0).ids)
        self.assertEqual((found.first_open, found.at, found.next), (1, 1, "human:owner"))
        self.assertIn("phase 1 literature", found.what)
        self.assertEqual(found.outside, ())

    def test_a_new_method_has_the_ideation_phase_and_it_is_the_owner_s_to_start(self):
        self.charter(article_type="new_method")
        self.assertEqual((self.phase(2).state, self.phase(2).next), ("not started", "human:owner"))

    def test_a_survey_has_no_phase_of_experiments(self):
        self.charter(article_type="survey")
        self.assertEqual(tuple(phase.number for phase in self.position().phases), charter.TRACKS["survey"])

    def test_the_conclusions_of_a_survey_with_no_review_are_not_started_and_a_gate_can_close_them(self):
        self.charter(article_type="survey")
        found = self.phase(7)
        self.assertEqual((found.state, found.closes, found.next), ("not started", True, None))
        self.assertIn("no signed version of a review of this article is recorded with its papers", found.what)
        store.insert(self.db, "claim", {"project_id": self.project_id, "text": "A placeholder claim of a review."},
                     Provenance("tool:synthesis", "tests", run_ref="r"))
        self.assertEqual(self.phase(7).state, "not started")     # a claim nobody tied to a review opens nothing

    def test_it_is_said_as_a_dict_that_json_can_carry(self):
        import json
        self.charter()
        said = json.loads(json.dumps(self.position().to_dict()))
        self.assertEqual((said["project"], said["at"], said["phases"][0]["state"]), (NAME, 1, "closed"))


class TheSentenceOfThePosition(Article):
    """The sentence lists the phases not closed: those before the move, or every one when no move is named."""

    def survey_with(self, **phases):
        """A survey whose phases 1 and 8 to 12 are stand-ins: phase 1 open with no mover, the rest closed
        unless given; phase 7 is the real one, not started and naming nobody."""
        self.charter(article_type="survey")
        stand_ins = {"_literature": lambda *_: article._phase(1, article.OPEN, "a stand-in open phase")}
        for name, number in (("_manuscript", 8), ("_internal_review", 9), ("_submission", 10),
                             ("_response", 11), ("_archive", 12)):
            stand_ins[name] = phases.get(name, lambda *_, number=number: article._phase(
                number, article.CLOSED, "closed by a stand-in record"))
        with mock.patch.multiple(article, **stand_ins):
            return self.position()

    def test_with_no_move_named_the_phases_not_closed_are_listed_without_a_before(self):
        """Final review R-0340: with no phase naming a mover, every phase not closed was listed as
        'Not closed before it', before nothing."""
        found = self.survey_with()
        self.assertIsNone(found.at)
        self.assertIn("no phase waits for a move the records can name. Not closed: phase 1 literature (open), "
                      "phase 7 conclusions (not started).", found.what)
        self.assertNotIn("before it", found.what)

    def test_with_a_move_named_the_phases_not_closed_before_it_are_listed(self):
        """Final review R-0340: the phases not closed before the move are said to be before it."""
        found = self.survey_with(_manuscript=lambda *_: article._phase(
            8, article.NOT_STARTED, "a stand-in manuscript", mover=article.OWNER))
        self.assertEqual(found.at, 8)
        self.assertIn(" Not closed before it: phase 1 literature (open), phase 7 conclusions (not started).",
                      found.what)


class Literature(Article):
    """Phase 1 is closed by the two requests of gate 6 on each review (`literature_gate.state`)."""

    def a_review(self):
        """A signed review of the article with two included papers, their texts and extractions."""
        return self.review_of(REVIEW, "review")

    def review_of(self, body, name):
        folder = self.root / name
        folder.mkdir()
        (folder / "protocol.yaml").write_text(yaml.safe_dump(body), encoding="utf-8")
        self.pid, self.zeng, self.nie = build(self.db, self.project_id,
                                              protocol.sign(folder, "human:owner", "review_protocol"))
        return self.pid

    def ask(self, part):
        return literature_gate.submit(self.db, self.project_id, self.pid, part, OWNER)

    def approve(self, approval_id):
        approvals.decide(self.db, approval_id, verdict="approved", prov=OWNER, review_seconds=None)

    def judged(self):
        out = synthesis.synthesize(self.db, self.project_id, self.pid, run_ref="run_test", home=self.home, providers=[
            provider({"statements": [statement("Zeng2023 reports an MSE of 0.375 on ETTh1.", ZENG_MSE)]})])
        (link,) = lit.citation_status(self.db, project_id=self.project_id, claim_id=out["recorded"][0]["claim_id"])
        synthesis.judge(self.db, self.project_id, link["claim_passage_id"], supports=True, prov=OWNER)
        return link["claim_passage_id"]

    def test_a_signed_review_with_no_recorded_version_opens_the_phase_and_names_nobody(self):
        self.charter()
        decision = store.insert(self.db, "decision", {
            "project_id": self.project_id, "subject_type": "protocol", "subject_id": "the-review",
            "subject_sha256": "c" * 64, "verdict": "approved",
            "rationale": signing.RATIONALE["review_protocol"]}, OWNER)
        found = self.phase(1)
        self.assertEqual((found.state, found.closes, found.next), ("open", True, None))
        self.assertIn(decision, found.ids)
        self.assertIn("no signed version of a review is recorded with its papers yet", found.what)
        # It stays the first phase that is not closed; the next move is looked for after it.
        position = self.position()
        self.assertEqual((position.first_open, position.at), (1, 3))
        self.assertIn("phase 1 literature", position.what)

    def test_a_list_that_can_be_asked_for_is_the_owner_s_move_and_the_citations_are_not_ready(self):
        self.charter()
        self.a_review()
        found = self.phase(1)
        self.assertEqual((found.state, found.closes, found.next), ("open", True, "human:owner"))
        self.assertIn(f"the inclusion list of {REVIEW['id']}: can be asked for (`literature submit --part inclusion`)",
                      found.what)
        self.assertIn(f"the citations of {REVIEW['id']}: not ready to be asked for (1 thing(s) missing: "
                      "`literature submit --part citations` lists them)", found.what)
        self.assertEqual(self.position().at, 1)

    def test_while_neither_request_can_be_asked_for_the_records_name_nobody(self):
        self.charter()
        self.a_review()
        lit.screen(self.db, project_id=self.project_id, protocol_id=self.pid, paper_id=self.nie,
                   stage="full_text", verdict="unsure", prov=OWNER)
        found = self.phase(1)
        self.assertEqual((found.state, found.next), ("open", None))
        self.assertIn(f"the inclusion list of {REVIEW['id']}: not ready to be asked for (1 thing(s) missing", found.what)

    def test_a_request_that_waits_is_named_and_one_he_rejected_is_said(self):
        self.charter()
        self.a_review()
        asked = self.ask("inclusion")
        found = self.phase(1)
        self.assertEqual((found.state, found.next), ("open", "human:owner"))
        self.assertIn(f"the inclusion list of {REVIEW['id']}: waits for the owner at gate 6 ({asked})", found.what)
        self.assertIn(asked, found.ids)
        approvals.decide(self.db, asked, verdict="rejected", prov=OWNER, review_seconds=None, rationale="not yet")
        self.assertIn(f"the owner rejected the request ({asked}); can be asked for", self.phase(1).what)
        again = self.ask("inclusion")                         # and asking does make a request he can decide
        self.assertNotEqual(again, asked)
        self.assertIn(f"the inclusion list of {REVIEW['id']}: waits for the owner at gate 6 ({again})", self.phase(1).what)

    def closed(self):
        self.charter()
        self.a_review()
        self.approve(self.ask("inclusion"))
        self.judged()
        self.approve(self.ask("citations"))
        self.signing_decision(REVIEW["id"], self.db.one("SELECT sha256 FROM protocol WHERE id = ?", (self.pid,))["sha256"])
        self.assertEqual(self.phase(1).state, "closed")           # signed as `literature sign` records it

    def signing_decision(self, name, sha256):
        return store.insert(self.db, "decision", {
            "project_id": self.project_id, "subject_type": "protocol", "subject_id": name, "subject_sha256": sha256,
            "verdict": "approved", "rationale": signing.RATIONALE["review_protocol"]}, OWNER)

    def test_a_newer_signature_on_a_version_that_is_not_recorded_keeps_the_phase_open(self):
        self.closed()
        self.signing_decision(REVIEW["id"], "d" * 64)
        found = self.phase(1)
        self.assertEqual(found.state, "open")
        self.assertIn(f"{REVIEW['id']}: the version signed last is not recorded yet", found.what)

    def test_a_second_review_that_is_not_approved_keeps_the_phase_open(self):
        self.closed()
        folder = self.root / "another"
        folder.mkdir()
        (folder / "protocol.yaml").write_text(yaml.safe_dump(dict(REVIEW, id="another-review")), encoding="utf-8")
        lit.register_protocol(self.db, self.project_id, protocol.sign(folder, "human:owner", "review_protocol"), OWNER)
        found = self.phase(1)
        self.assertEqual(found.state, "open")
        self.assertIn(f"the inclusion list of {REVIEW['id']}: approved", found.what)
        self.assertIn("the inclusion list of another-review: not ready to be asked for", found.what)

    def test_a_signed_review_with_no_recorded_version_keeps_the_phase_open_beside_a_closed_one(self):
        self.closed()
        store.insert(self.db, "decision", {
            "project_id": self.project_id, "subject_type": "protocol", "subject_id": "a-review-never-recorded",
            "subject_sha256": "c" * 64, "verdict": "approved",
            "rationale": signing.RATIONALE["review_protocol"]}, OWNER)
        found = self.phase(1)
        self.assertEqual((found.state, found.next), ("open", None))
        self.assertIn("a-review-never-recorded: signed, and no version of it is recorded with its papers yet", found.what)

    def test_both_requests_approved_close_it_and_a_change_since_reopens_it(self):
        self.charter()
        self.a_review()
        first = self.ask("inclusion")
        self.approve(first)
        found = self.phase(1)
        self.assertEqual(found.state, "open")
        self.assertIn(f"the inclusion list of {REVIEW['id']}: approved ({first})", found.what)
        link = self.judged()
        second = self.ask("citations")
        self.approve(second)
        found = self.phase(1)
        self.assertEqual((found.state, found.closes, found.next), ("closed", True, None))
        self.assertIn("approved at gate 6 and the records are what was approved", found.what)
        self.assertTrue({first, second} <= set(found.ids))
        self.assertNotEqual(self.position().first_open, 1)
        synthesis.judge(self.db, self.project_id, link, supports=False, prov=OWNER)
        found = self.phase(1)
        self.assertEqual((found.state, found.next), ("open", "human:owner"))
        self.assertIn(f"the citations of {REVIEW['id']}: approved at gate 6, and the records changed since: ask again",
                      found.what)
        self.assertIn(f"the inclusion list of {REVIEW['id']}: approved ({first})", found.what)

    def test_a_waiting_request_that_no_longer_matches_the_records_says_to_ask_again(self):
        self.charter()
        self.a_review()
        asked = self.ask("inclusion")
        lit.screen(self.db, project_id=self.project_id, protocol_id=self.pid, paper_id=self.nie,
                   stage="full_text", verdict="exclude", criterion="E1", prov=OWNER)
        found = self.phase(1)
        self.assertIn(f"the request ({asked}) is no longer for what the records hold: ask again", found.what)
        self.assertEqual((found.state, found.next), ("open", "human:owner"))


class SurveyConclusions(Literature):
    """Phase 7 of a survey is closed by the request of gate 4 on each review (`review_conclusions.state`)."""

    NOUN = f"the conclusions of {REVIEW['id']}"

    def survey(self):
        self.charter(article_type="survey")
        return self.a_review()

    def graded(self):
        """One statement of the review, judged by the owner, graded, with a report that is current."""
        link = self.judged()
        review_conclusions.conclude(self.db, self.project_id, self.pid, OWNER)
        literature_report.report(self.db, self.project_id, self.pid, OWNER)
        return link

    def ask_four(self):
        return review_conclusions.submit(self.db, self.project_id, self.pid, OWNER)

    def test_a_review_with_no_statement_and_nothing_asked_is_not_started(self):
        self.survey()
        found = self.phase(7)
        self.assertEqual((found.state, found.closes, found.next, found.ids), ("not started", True, None, ()))
        self.assertIn(f"no statement of a synthesis is recorded for {REVIEW['id']}", found.what)

    def test_what_is_missing_is_his_to_run_when_it_is_only_the_grading_and_the_report(self):
        self.survey()
        self.judged()
        found = self.phase(7)
        self.assertEqual((found.state, found.next), ("open", "human:owner"))
        self.assertIn(f"{self.NOUN}: not ready to be asked for (2 thing(s) missing: `literature submit --part "
                      "conclusions` lists them)", found.what)

    def test_a_statement_that_cannot_be_graded_names_nobody_here(self):
        self.survey()
        synthesis.synthesize(self.db, self.project_id, self.pid, run_ref="run_test", home=self.home, providers=[
            provider({"statements": [statement("Zeng2023 reports an MSE of 0.375 on ETTh1.", ZENG_MSE)]})])
        found = self.phase(7)                                 # its citation waits for him: phase 1 says so
        self.assertEqual((found.state, found.next), ("open", None))
        self.assertIn("not ready to be asked for (2 thing(s) missing", found.what)

    def test_it_can_be_asked_for_waits_and_is_closed_by_his_approval(self):
        self.survey()
        self.graded()
        found = self.phase(7)
        self.assertEqual((found.state, found.next), ("open", "human:owner"))
        self.assertIn(f"{self.NOUN}: can be asked for (`literature submit --part conclusions`)", found.what)
        asked = self.ask_four()
        found = self.phase(7)
        self.assertEqual((found.state, found.next, found.ids), ("open", "human:owner", (asked,)))
        self.assertIn(f"{self.NOUN}: waits for the owner at gate 4 ({asked})", found.what)
        self.approve(asked)
        found = self.phase(7)
        self.assertEqual((found.state, found.closes, found.next, found.ids), ("closed", True, None, (asked,)))
        self.assertIn("the conclusions of each review are approved at gate 4 and the records are what was approved",
                      found.what)

    def test_a_change_after_the_approval_reopens_it_and_a_change_under_a_waiting_request_is_said(self):
        self.survey()
        link = self.graded()
        asked = self.ask_four()
        lit.check(self.db, project_id=self.project_id, claim_passage_id=link, level=2, outcome="fail",
                  method="version-match", prov=Provenance("tool:literature", "tests", run_ref="r"))
        found = self.phase(7)
        self.assertEqual((found.state, found.next), ("open", "human:owner"))
        self.assertIn(f"{self.NOUN}: the request ({asked}) is no longer for what the records hold: ask again",
                      found.what)
        lit.check(self.db, project_id=self.project_id, claim_passage_id=link, level=2, outcome="pass",
                  method="version-match", prov=Provenance("tool:literature", "tests", run_ref="r"))
        self.approve(asked)
        self.assertEqual(self.phase(7).state, "closed")
        synthesis.judge(self.db, self.project_id, link, supports=False, prov=OWNER)
        found = self.phase(7)
        self.assertEqual((found.state, found.next), ("open", "human:owner"))
        self.assertIn(f"{self.NOUN}: approved at gate 4, and the records changed since: ask again", found.what)

    def test_a_request_he_rejected_is_said_and_can_be_asked_again(self):
        self.survey()
        self.graded()
        asked = self.ask_four()
        approvals.decide(self.db, asked, verdict="rejected", prov=OWNER, review_seconds=None, rationale="not yet")
        found = self.phase(7)
        self.assertEqual((found.state, found.next), ("open", "human:owner"))
        self.assertIn(f"{self.NOUN}: the owner rejected the request ({asked}); can be asked for", found.what)

    def test_two_reviews_close_it_only_together(self):
        self.survey()
        self.graded()
        self.approve(self.ask_four())
        self.assertEqual(self.phase(7).state, "closed")
        first = self.pid
        folder = self.root / "another-review"
        folder.mkdir()
        (folder / "protocol.yaml").write_text(yaml.safe_dump(dict(REVIEW, id="another-review")), encoding="utf-8")
        other = lit.record_search(
            self.db, project_id=self.project_id, protocol=protocol.sign(folder, "human:owner", "review_protocol"),
            registry="openalex", query=REVIEW["searches"][0]["query"], records=[],
            prov=Provenance("tool:openalex", "tests", run_ref="r"))["protocol_id"]
        found = self.phase(7)
        self.assertEqual((found.state, found.next), ("open", None))
        self.assertIn(f"{self.NOUN}: approved", found.what)
        self.assertIn("the conclusions of another-review: not ready to be asked for", found.what)
        self.assertEqual([review["closed"] for review in review_conclusions.state(self.db, self.project_id)],
                         [False, True])                       # sorted by name: another-review comes first
        self.assertNotEqual(first, other)

    def test_a_survey_that_holds_experiment_records_reads_phase_seven_from_them(self):
        self.charter()                                        # a study is signed while the article has that phase,
        self.a_study()
        self.charter(article_type="survey", version="0.2.0")  # and its owner signs it again as a survey
        self.a_review()
        self.graded()
        self.approve(self.ask_four())
        found = self.phase(7)
        self.assertNotEqual(found.state, "closed")
        self.assertNotIn("the conclusions of each review", found.what)
        self.assertIn("study the-study", found.what)

    def test_an_article_of_another_type_does_not_read_phase_seven_from_its_review(self):
        self.charter()
        self.a_review()
        self.graded()
        asked = self.ask_four()
        found = self.phase(7)
        self.assertNotIn("conclusions of", found.what)
        self.assertIn(asked, [row["id"] for row in self.position().waiting])   # it is still listed as waiting


class AStudy(Article):
    def test_a_signed_study_closes_the_design_and_its_runs_close_the_execution(self):
        self.charter()
        folder = self.a_study()
        self.assertEqual((self.phase(3).state, self.phase(5).state), ("closed", "not started"))
        self.assertEqual((self.position().at, self.position().next), (1, "human:owner"))
        self.run_grid(folder, limit=3)
        self.assertEqual(self.phase(5).state, "open")
        self.assertIn("3 of 10", self.phase(5).what)
        self.run_grid(folder)
        found = {phase.number: phase for phase in self.position().phases}
        self.assertEqual([found[n].state for n in (3, 5, 7)], ["closed", "closed", "not started"])
        # No gate looks at a study's code and none closes the analysis: said, never shown as closed.
        self.assertEqual([(found[n].state, found[n].closes, found[n].next) for n in (4, 6)],
                         [("open", False, None), ("not started", False, None)])
        self.assertEqual(found[7].next, "human:owner")

    def test_a_study_run_unsigned_leaves_the_design_open(self):
        self.charter()
        self.run_grid(self.a_study(sign=False))
        self.assertEqual((self.phase(3).state, self.phase(5).state), ("open", "closed"))
        self.assertIn("not signed", self.phase(3).what)

    def test_a_study_signed_then_changed_and_run_leaves_the_design_open(self):
        """Sweep S-055: phase 3 read 'its protocol is signed' for a version that was never signed."""
        self.charter()
        folder = self.a_study()
        self.run_grid(folder, limit=1)
        self.assertEqual(self.phase(3).state, "closed")              # the version that ran is the one signed
        changed = yaml.safe_load((folder / "protocol.yaml").read_text(encoding="utf-8"))
        changed["seeds"] = [1, 2, 3]
        (folder / "protocol.yaml").write_text(yaml.safe_dump(changed, sort_keys=False), encoding="utf-8")
        self.run_grid(folder, limit=1)                               # synthetic data: it runs unsigned
        found = self.phase(3)
        self.assertEqual((found.state, found.next), ("open", "human:owner"))
        self.assertIn("the version of its protocol that ran is not the one signed", found.what)

    def test_two_studies_close_a_phase_only_when_both_did(self):
        self.charter()
        one, _ = self.a_study("first-study"), self.a_study("second-study")
        self.run_grid(one)
        found = self.phase(5)
        self.assertEqual(found.state, "open")
        self.assertIn("first-study", found.what)
        self.assertIn("second-study", found.what)

    def test_the_decision_at_gate_4_closes_the_conclusions(self):
        self.charter()
        self.run_grid(self.a_study())
        experiment = self.db.one("SELECT id FROM experiment WHERE project_id = ?", (self.project_id,))["id"]
        self.assertEqual(self.phase(7).state, "not started")
        store.insert(self.db, "claim", {"project_id": self.project_id, "experiment_id": experiment,
                                        "text": "A placeholder claim."}, Provenance("tool:conclude", "tests", run_ref="r"))
        self.assertEqual((self.phase(7).state, self.phase(7).next), ("open", "human:owner"))
        self.assertIn("1 claim(s) written and not sent to gate 4", self.phase(7).what)
        asked = approvals.request(
            self.db, project_id=self.project_id, gate=4, action="approve_conclusions", subject_type="experiment",
            subject_id=experiment, bundle={"code": "d" * 64, "data": "d" * 64, "config": "d" * 64}, estimated_cost_usd=0.0, max_budget_usd=0.0,
            protocol_sha256="e" * 64, prov=Provenance("tool:conclude", "tests", run_ref="r"))
        waiting = self.position()
        self.assertEqual((self.phase(7).state, self.phase(7).next), ("open", "human:owner"))
        self.assertEqual([row["id"] for row in waiting.waiting], [asked])
        # A decision either way closes the phase, as it ends the agents' flow. (An approval is checked against
        # what the request showed: tests/test_conclude.py does that with real conclusions.)
        approvals.decide(self.db, asked, verdict="rejected", prov=OWNER, review_seconds=None,
                         rationale="a stand-in owner decides in a test")
        self.assertEqual(self.phase(7).state, "closed")
        self.assertEqual(self.position().waiting, ())

    def test_records_of_a_phase_outside_the_track_are_listed(self):
        # The owner may sign a charter of another type (ADR-061): what was recorded before stays and is said.
        self.charter()
        self.run_grid(self.a_study())
        self.charter(article_type="survey", version="0.2.0")
        found = self.position()
        self.assertEqual(found.article_type, "survey")
        self.assertEqual([(phase.number, phase.state) for phase in found.outside], [(3, "closed"), (4, "open"), (5, "closed")])
        self.assertIn("outside the track", found.what)


class TheAgentsFlow(Article):
    def at(self, phase, mover, ids, what="said by the flow", blocked=None):
        if not hasattr(self, "project_id"):
            self.charter()
        there = flow.Position(phase, mover, what, ids, blocked)
        with mock.patch.object(flow, "position", return_value=there):
            return {phase.number: phase for phase in self.position().phases}, self.position()

    def test_no_plan_is_no_experiment(self):
        found, _ = self.at("plan", flow.PLANNER, {}, "No plan has been proposed yet.")
        self.assertEqual([found[n].state for n in (3, 4, 5, 7)], ["not started"] * 4)

    def test_a_plan_that_waits_is_the_design_open_and_the_owner_s_move(self):
        found, _ = self.at("plan", flow.OWNER, {"plan": "apr_plan"}, "A plan waits for the owner at gate 1.")
        self.assertEqual((found[3].state, found[3].ids, found[3].next), ("open", ("apr_plan",), "human:owner"))
        self.assertIn("A plan waits", found[3].what)
        self.assertEqual(found[4].state, "not started")

    def test_each_stage_closes_the_phases_before_it_with_their_requests(self):
        ids = {"plan": "apr_plan", "code": "apr_code", "review": "art_review", "execution": "apr_run"}
        found, _ = self.at("execution", flow.RUN, ids, "The execution is running.")
        self.assertEqual([(found[n].state, found[n].ids) for n in (3, 4, 5)],
                         [("closed", ("apr_plan",)), ("closed", ("apr_code", "art_review")), ("open", ("apr_run",))])
        self.assertEqual((found[7].state, found[5].next), ("not started", "run"))
        for stage, phase in (("code", 4), ("review", 4), ("conclusions", 7)):
            found, _ = self.at(stage, flow.OWNER, {**ids, "conclusions": "apr_end"})
            self.assertEqual(found[phase].state, "open", stage)

    def test_a_flow_that_is_done_closed_its_conclusions(self):
        ids = {"plan": "apr_plan", "code": "apr_code", "execution": "apr_run", "conclusions": "apr_end"}
        found, _ = self.at("done", flow.OWNER, ids, "The conclusions were approved.")
        self.assertEqual([found[n].state for n in (3, 4, 5, 7)], ["closed"] * 4)
        self.assertEqual(found[7].ids, ("apr_end",))

    def test_what_blocks_the_flow_is_said(self):
        found, _ = self.at("code", flow.OWNER, {"plan": "apr_plan", "code": "apr_code"}, blocked="the cap was reached")
        self.assertIn("the cap was reached", found[4].what)


class ManuscriptAndArchive(Article):
    def test_a_manuscript_opens_its_phase(self):
        self.charter()
        manuscript.create(self.db, self.project_id, "main", OWNER)
        found = self.phase(8)
        self.assertEqual((found.state, found.next), ("open", "human:owner"))
        self.assertIn("main", found.what)

    def test_an_approved_build_that_is_not_stale_closes_it(self):
        self.charter()
        man = manuscript.create(self.db, self.project_id, "main", OWNER)
        with mock.patch.object(article, "newest_builds", return_value=[
                {"manuscript_id": man, "id": "bld_1", "stale": 0, "approval_id": "apr_b", "state": "approved"}]):
            self.assertEqual((self.phase(8).state, self.phase(8).ids), ("closed", ("bld_1", "apr_b")))
        with mock.patch.object(article, "newest_builds", return_value=[
                {"manuscript_id": man, "id": "bld_1", "stale": 1, "approval_id": "apr_b", "state": "approved"}]):
            self.assertEqual(self.phase(8).state, "open")
            self.assertIn("stale", self.phase(8).what)
        with mock.patch.object(article, "newest_builds", return_value=[
                {"manuscript_id": man, "id": "bld_1", "stale": 0, "approval_id": "apr_b", "state": "waiting"}]):
            self.assertEqual(self.phase(8).state, "open")

    def test_lessons_open_the_archive_and_an_archived_project_closes_it(self):
        self.charter()
        self.assertEqual(self.phase(12).state, "not started")
        self.run_grid(self.a_study(), limit=1)
        metric = self.db.one("SELECT id FROM metric WHERE project_id = ? LIMIT 1", (self.project_id,))["id"]
        lessons.propose(self.db, project_id=self.project_id, scope="project", text="Check the split before a run.",
                        conditions="any study", evidence=[{"type": "metric", "id": metric}],
                        prov=Provenance("tool:lessons", "tests", run_ref="r"))
        self.assertEqual(self.phase(12).state, "open")
        self.assertIn("1 proposed", self.phase(12).what)
        with mock.patch.object(article, "_project", return_value={"name": NAME, "status": "archived"}):
            self.assertEqual(self.phase(12).state, "closed")


class Built(Article):
    """An article with one manuscript, built and approved; a reading is recorded as a stand-in judge would."""

    def a_build(self):
        self.charter()
        man = self.manuscript_id = manuscript.create(self.db, self.project_id, "main", OWNER)
        outline = {"sections": [{"key": "results", "title": "Results", "role": "results", "says": "What came out."}],
                   "open": []}
        asked = manuscript.record_outline(self.db, self.project_id, man, outline, OWNER)
        approvals.decide(self.db, asked["approval"], verdict="approved", prov=OWNER, review_seconds=1.0)
        self.statement = manuscript.add_statement(self.db, self.project_id, man, "results", "A sentence of the owner.",
                                                  [], OWNER)["statement"]
        listed = self.root / "keep-out.txt"
        listed.write_text("# nothing is to be kept out of this rehearsal\n", encoding="utf-8")
        keepout.record(self.db, self.project_id, listed, self.home, OWNER)
        built = manuscript_build.build(self.db, self.project_id, man, self.home, OWNER)
        approvals.decide(self.db, built["approval"], verdict="approved", prov=OWNER, review_seconds=1.0)
        return built["build"]

    def read(self, build, profile, family="openai", comments=()):
        return review.record_round(self.db, self.project_id, build, profile, provider=f"judge-{family}",
                                   model="default", family=family, run_ref="run_review",
                                   answer={"summary": "Read.", "comments": list(comments)})

    def read_by_all(self, build):
        for profile in review.REQUIRED:
            self.read(build, profile)
        self.read(build, "board", "google")


class TheInternalReview(Built):
    """Phase 9 is read from the readings of the builds, the comments and the owner's answers."""

    def test_with_no_build_it_is_not_started_and_the_move_is_not_here(self):
        self.charter()
        self.assertEqual((self.phase(9).state, self.phase(9).next, self.phase(9).closes), ("not started", None, True))
        manuscript.create(self.db, self.project_id, "main", OWNER)
        self.assertEqual((self.phase(9).state, self.phase(9).next), ("not started", None))

    def test_a_build_no_one_read_waits_for_the_owner_to_ask_for_the_readings(self):
        build = self.a_build()
        found = self.phase(9)
        self.assertEqual((found.state, found.next, found.ids), ("not started", "human:owner", (build,)))
        self.assertIn("manuscript 'main'", found.what)
        self.assertIn("the statistician is to read", found.what)

    def test_readings_open_it_and_every_required_one_closes_it(self):
        build = self.a_build()
        self.read(build, "statistician")
        self.assertEqual(self.phase(9).state, "open")
        for profile in review.REQUIRED:
            if profile != "statistician":
                self.read(build, profile)
        self.assertEqual(self.phase(9).state, "open")                  # the board has one family
        self.read(build, "board", "google")
        found = self.phase(9)
        self.assertEqual((found.state, found.next), ("closed", None))
        self.assertIn("google, openai", found.what)
        self.assertEqual(self.phase(8).state, "closed")

    def test_a_comment_without_an_answer_keeps_it_open_and_is_the_owner_s_move(self):
        build = self.a_build()
        self.read(build, "language_editor", comments=[{
            "severity": "minor", "target_kind": "statement", "target": self.statement, "comment": "Unclear.",
            "resolve_by": "Say it plainly.", "failure_scenario": "A reader takes it two ways."}])
        for profile in review.REQUIRED:
            self.read(build, profile)
        self.read(build, "board", "google")
        found = self.phase(9)
        self.assertEqual((found.state, found.next), ("open", "human:owner"))
        self.assertIn("1 comment(s) wait for the owner's answer", found.what)


class TheSubmission(Built):
    """Phase 10 is read from the bundles exported and the submissions the owner recorded."""

    def test_nothing_exported_is_not_started_and_the_move_comes_with_a_closed_review(self):
        build = self.a_build()
        self.assertEqual((self.phase(10).state, self.phase(10).next, self.phase(10).closes), ("not started", None, True))
        self.read_by_all(build)
        found = self.phase(10)
        self.assertEqual((found.state, found.next), ("not started", "human:owner"))
        self.assertIn("no bundle was exported", found.what)

    def test_a_bundle_opens_it_and_the_owner_s_record_closes_it(self):
        build = self.a_build()
        self.read_by_all(build)
        bundle = submission.bundle(self.db, self.project_id, self.manuscript_id, self.home, OWNER)["bundle"]
        found = self.phase(10)
        self.assertEqual((found.state, found.next, found.ids), ("open", "human:owner", (bundle,)))
        self.assertIn("no submission is recorded", found.what)
        recorded = submission.record(self.db, self.project_id, bundle, datetime.date.today().isoformat(), self.home,
                                     OWNER)["submission"]
        found = self.phase(10)
        self.assertEqual((found.state, found.next, found.ids), ("closed", None, (recorded, bundle)))
        self.assertIn(f"the build {build} was submitted to", found.what)


class TheAnswerToReviewers(Built):
    """Phase 11 reads the reviews received, the items, the letter and the resubmission."""

    REVIEW = "Report (placeholder).\n\nThe sentence of the owner says nothing a reader can check.\n"

    def submitted(self):
        build = self.a_build()
        self.read_by_all(build)
        bundle = submission.bundle(self.db, self.project_id, self.manuscript_id, self.home, OWNER)["bundle"]
        today = datetime.date.today().isoformat()
        return build, submission.record(self.db, self.project_id, bundle, today, self.home, OWNER)["submission"]

    def received(self):
        path = self.root / "review.txt"
        path.write_text(self.REVIEW, encoding="utf-8")
        return response.receive(self.db, self.project_id, path, self.home, OWNER)

    def test_no_review_is_not_started_and_names_no_one_to_move(self):
        self.submitted()
        found = self.phase(11)
        self.assertEqual((found.state, found.next, found.ids), ("not started", None, ()))
        self.assertIn("no review of a submission of this article was registered", found.what)

    def test_a_review_opens_it_and_the_letter_is_not_a_text_of_the_article(self):
        _, sent = self.submitted()
        got = self.received()
        found = self.phase(11)
        self.assertEqual((found.state, found.next, found.ids), ("open", "human:owner", (got["review"],)))
        self.assertIn(f"the submission {sent}: 1 review(s) received", found.what)
        self.assertIn("the letter 'response-1' has no build", found.what)
        for number in (8, 9, 10):                                   # the letter leaves the article's phases as they were
            self.assertEqual(self.phase(number).state, "closed", number)
            self.assertNotIn("response-1", self.phase(number).what)

    def test_a_resubmission_closes_it(self):
        self.submitted()
        got = self.received()
        response.add_item(self.db, self.project_id, got["review"], self.home, OWNER,
                          quote="The sentence of the owner says nothing a reader can check.", action="text_change",
                          proposal="Say what was measured.", targets=[("statement", self.statement)])
        manuscript.add_statement(self.db, self.project_id, self.manuscript_id, "results",
                                 "A sentence of the owner, said again.", [], OWNER, supersedes=self.statement)
        revised = manuscript_build.build(self.db, self.project_id, self.manuscript_id, self.home, OWNER)
        approvals.decide(self.db, revised["approval"], verdict="approved", prov=OWNER, review_seconds=1.0)
        outline = {"sections": [{"key": "answers", "title": "Answers", "role": "other", "says": "Each point."}],
                   "open": []}
        asked = manuscript.record_outline(self.db, self.project_id, got["letter"], outline, OWNER)
        approvals.decide(self.db, asked["approval"], verdict="approved", prov=OWNER, review_seconds=1.0)
        manuscript.add_statement(self.db, self.project_id, got["letter"], "answers", "We answer each point.", [], OWNER)
        letter = manuscript_build.build(self.db, self.project_id, got["letter"], self.home, OWNER)
        approvals.decide(self.db, letter["approval"], verdict="approved", prov=OWNER, review_seconds=1.0)
        self.assertIn("no resubmission is recorded", self.phase(11).what)
        bundle = submission.bundle(self.db, self.project_id, self.manuscript_id, self.home, OWNER)["bundle"]
        again = response.resubmit(self.db, self.project_id, bundle, datetime.date.today().isoformat(), self.home, OWNER)
        found = self.phase(11)
        self.assertEqual((found.state, found.ids), ("closed", (got["review"], again["resubmission"])))
        self.assertIn(f"was resubmitted on {datetime.date.today().isoformat()} as {again['submission']}", found.what)
        self.assertEqual((self.phase(8).state, self.phase(9).state, self.phase(10).state), ("closed",) * 3)
        self.assertIn(revised["build"], self.phase(10).what)


class TheArchive(Built):
    """Phase 12 says whether a release bundle exists; only the owner's archiving closes it."""

    def test_a_release_opens_it_and_is_named(self):
        self.a_build()
        found = self.phase(12)
        self.assertEqual((found.state, found.next), ("not started", "human:owner"))
        self.assertIn("no release bundle was made (`auditpapers article release`)", found.what)
        made = release.make(self.db, self.project_id, self.home, OWNER)["release"]
        found = self.phase(12)
        self.assertEqual((found.state, found.ids, found.next), ("open", (made,), "human:owner"))
        self.assertIn(f"release bundle {made}", found.what)
        self.assertIn("the project is not archived", found.what)

    def test_archiving_closes_it_with_or_without_a_release_and_says_which(self):
        self.a_build()
        ledger.set_project_status(self.db, self.project_id, "archived", OWNER, reason="the article is done")
        found = self.phase(12)
        self.assertEqual((found.state, found.ids), ("closed", ()))
        self.assertIn("the project is archived with no release bundle", found.what)
        made = release.make(self.db, self.project_id, self.home, OWNER)["release"]
        found = self.phase(12)
        self.assertEqual((found.state, found.ids), ("closed", (made,)))
        self.assertIn(f"the project is archived; release bundle {made}", found.what)

    def test_an_approved_build_that_is_not_in_the_release_is_said(self):
        self.a_build()
        made = release.make(self.db, self.project_id, self.home, OWNER)["release"]
        self.assertNotIn("is not in it", self.phase(12).what)
        manuscript.add_statement(self.db, self.project_id, self.manuscript_id, "results",
                                 "One more sentence of the owner.", [], OWNER)
        built = manuscript_build.build(self.db, self.project_id, self.manuscript_id, self.home, OWNER)
        self.assertNotIn("is not in it", self.phase(12).what)             # not approved: not to be released
        approvals.decide(self.db, built["approval"], verdict="approved", prov=OWNER, review_seconds=1.0)
        found = self.phase(12)
        self.assertIn(f"release bundle {made}", found.what)
        self.assertIn("an approved build is not in it: make a new one", found.what)
        newer = release.make(self.db, self.project_id, self.home, OWNER)["release"]
        self.assertEqual((self.phase(12).ids, "is not in it" in self.phase(12).what), ((newer,), False))


class TheCommand(Article):
    def cli(self, *words):
        with mock.patch.dict(os.environ, {"AUDITPAPERS_HOME": str(self.home)}):
            os.environ.pop("AUDITPAPERS_DB_URL", None)
            return CliRunner().invoke(main, list(words))

    def sign_on_disk(self):
        folder = self.root / "charter"
        folder.mkdir()
        (folder / charter.FILE_NAME).write_text(yaml.safe_dump(complete()), encoding="utf-8")
        done = self.cli("charter", "sign", "--dir", str(folder), "--yes")
        self.assertEqual(done.exit_code, 0, done.output)

    def test_article_status_prints_the_charter_each_phase_and_the_next_move(self):
        self.sign_on_disk()
        done = self.cli("article", "status", "--project", NAME)
        self.assertEqual(done.exit_code, 0, done.output)
        lines = done.output.splitlines()
        self.assertIn(f"article   {NAME}", lines[0])
        self.assertIn("reproduction", done.output)
        self.assertEqual(sum(1 for line in lines if line.startswith("phase ")), len(charter.TRACKS["reproduction"]))
        self.assertRegex(done.output, r"phase  0 charter +closed")
        self.assertRegex(done.output, r"phase  9 internal review +not started")
        self.assertRegex(done.output, r"phase 10 submission +not started")
        self.assertRegex(done.output, r"phase 11 peer-review response +not started")
        self.assertIn("next      human:owner", done.output)
        as_json = self.cli("article", "status", "--project", NAME, "--json")
        self.assertEqual(json.loads(as_json.output)["at"], 1)

    def test_a_project_that_is_not_an_article_is_said_so(self):
        self.sign_on_disk()
        db = connect(f"sqlite:///{(Path(self.home) / 'auditpapers.sqlite').as_posix()}")
        try:
            store.ensure_project(db, "a-pilot", OWNER)
        finally:
            db.close()
        done = self.cli("article", "status", "--project", "a-pilot")
        self.assertEqual(done.exit_code, 0, done.output)
        self.assertIn("not an article", done.output)
        self.assertNotEqual(self.cli("article", "status", "--project", "nobody").exit_code, 0)

    def test_as_json_a_project_that_is_not_an_article_is_null(self):
        """Final review R-0056: `article status --json` printed a sentence, which no reader of JSON can
        parse, for a project with no signed charter."""
        self.sign_on_disk()
        db = connect(f"sqlite:///{(Path(self.home) / 'auditpapers.sqlite').as_posix()}")
        try:
            store.ensure_project(db, "a-pilot", OWNER)
        finally:
            db.close()
        done = self.cli("article", "status", "--project", "a-pilot", "--json")
        self.assertEqual(done.exit_code, 0, done.output)
        self.assertIsNone(json.loads(done.output))

    def test_status_has_a_line_for_each_article(self):
        self.sign_on_disk()
        done = self.cli("status")
        self.assertEqual(done.exit_code, 0, done.output)
        (line,) = [line for line in done.output.splitlines() if line.startswith("article ")]
        self.assertIn(NAME, line)
        self.assertIn("phase 1 literature", line)
