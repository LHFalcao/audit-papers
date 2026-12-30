"""The one next act of an article, read from the records (`article_acts.next_act`, `article next`).

Advice only: nothing is run and nothing is written. Each test puts an article in one state, on a
scratch database, and reads the act: its phase, its kind and the command a person would type.
Every command an act prints is checked against the command line's own commands and options.
"""
import datetime
import json
import os
import re
import shlex
import time
import types
from unittest import mock

import click
import test_article_position as base
import yaml
from _ideation import CONTRIBUTION, REFUTED_IF
from click.testing import CliRunner
from test_literature import QUERY, REVIEW, record
from test_synthesis import ZENG_MSE, agent, build, provider, statement, tool

from auditpapers import (
    approvals,
    article_acts,
    flow,
    ideas,
    invalidation,
    keepout,
    ledger,
    lessons,
    literature_report,
    manuscript,
    manuscript_build,
    protocol,
    release,
    response,
    review_conclusions,
    store,
    submission,
    synthesis,
)
from auditpapers import literature as lit
from auditpapers import manuscript_review as review
from auditpapers.cli import main
from auditpapers.provenance import Provenance

OWNER = base.OWNER
NAME = base.NAME
TOOL = Provenance("tool:conclude", "tests", run_ref="r")


def accepted(command: str) -> str | None:
    """Why the command line would not take this command, read from its own commands; None when it would."""
    words = shlex.split(re.sub(r"<[^>]*>", "X", command))
    if words[0] != "auditpapers":
        return "it does not start with auditpapers"
    at, words = main, words[1:]
    while isinstance(at, click.Group):
        if not words or words[0] not in at.commands:
            return f"no command {words[:1]} under {at.name}"
        at, words = at.commands[words[0]], words[1:]
    options = {name: param for param in at.params if isinstance(param, click.Option) for name in param.opts}
    places = [param for param in at.params if isinstance(param, click.Argument)]
    given, plain = set(), 0
    while words:
        word = words.pop(0)
        if not word.startswith("--"):
            plain += 1
            continue
        if word not in options:
            return f"{at.name} has no option {word}"
        given.add(options[word].name)
        if not options[word].is_flag:
            if not words:
                return f"{word} has no value"
            words.pop(0)
    lacking = [param.opts[0] for param in set(options.values()) if param.required and param.name not in given]
    if lacking:
        return f"{at.name} requires {sorted(lacking)}"
    if not sum(param.required for param in places) <= plain <= len(places):
        return f"{at.name} takes {len(places)} argument(s), {plain} given"
    return None


class Next(base.Article):
    """An article of one type; `act` reads its next act and checks every command it prints."""

    TYPE = "reproduction"
    a_review = base.Literature.a_review
    ask = base.Literature.ask
    approve = base.Literature.approve
    signing_decision = base.Literature.signing_decision
    read = base.Built.read

    def charter(self, **changes):
        return super().charter(**({"article_type": self.TYPE} | changes))

    def review_of(self, body, name):
        folder = self.root / name
        folder.mkdir()
        (folder / "protocol.yaml").write_text(yaml.safe_dump(body), encoding="utf-8")
        self.proto = protocol.sign(folder, "human:owner", "review_protocol")
        self.pid, self.zeng, self.nie = build(self.db, self.project_id, self.proto)
        return self.pid

    def found(self, **given):
        out = article_acts.next_act(self.db, self.project_id, self.home, article_acts.Given(**given))
        if out.act is not None:
            self.assertIn(out.act.kind, article_acts.KINDS)
            for command in (out.act.command, *out.act.look):
                self.assertIsNone(accepted(command), command)
        return out

    def act(self, **given):
        return self.found(**given).act

    def key(self, **given):
        act = self.act(**given)
        return act and (act.phase, act.name, act.kind)

    # -- states the tests start from -------------------------------------------------------
    def synthesized(self):
        out = synthesis.synthesize(self.db, self.project_id, self.pid, run_ref="run_test", home=self.home, providers=[
            provider({"statements": [statement("Zeng2023 reports an MSE of 0.375 on ETTh1.", ZENG_MSE)]})])
        (link,) = lit.citation_status(self.db, project_id=self.project_id, claim_id=out["recorded"][0]["claim_id"])
        return link["claim_passage_id"]

    def judged(self):
        link = self.synthesized()
        synthesis.judge(self.db, self.project_id, link, supports=True, prov=OWNER)
        return link

    def literature_closed(self):
        self.charter()
        self.a_review()
        self.approve(self.ask("inclusion"))
        self.judged()
        self.approve(self.ask("citations"))
        self.signing_decision(REVIEW["id"], self.db.one("SELECT sha256 FROM protocol WHERE id = ?", (self.pid,))["sha256"])
        self.assertEqual(self.phase(1).state, "closed")

    def survey_closed(self):
        """A survey whose phases 1 and 7 are closed: the next act is in the manuscript."""
        self.literature_closed()
        review_conclusions.conclude(self.db, self.project_id, self.pid, OWNER)
        literature_report.report(self.db, self.project_id, self.pid, OWNER)
        self.approve(review_conclusions.submit(self.db, self.project_id, self.pid, OWNER))
        self.assertEqual(self.phase(7).state, "closed")

    def outlined(self):
        man = self.manuscript_id = manuscript.create(self.db, self.project_id, "main", OWNER)
        outline = {"sections": [{"key": "results", "title": "Results", "role": "results", "says": "What came out."}],
                   "open": []}
        return man, manuscript.record_outline(self.db, self.project_id, man, outline, OWNER)["approval"]

    def built(self, approve=True):
        man, asked = self.outlined()
        approvals.decide(self.db, asked, verdict="approved", prov=OWNER, review_seconds=1.0)
        self.statement = manuscript.add_statement(self.db, self.project_id, man, "results", "A sentence of the owner.",
                                                  [], OWNER)["statement"]
        listed = self.root / "keep-out.txt"
        listed.write_text("# nothing is to be kept out of this rehearsal\n", encoding="utf-8")
        keepout.record(self.db, self.project_id, listed, self.home, OWNER)
        made = manuscript_build.build(self.db, self.project_id, man, self.home, OWNER)
        if approve:
            approvals.decide(self.db, made["approval"], verdict="approved", prov=OWNER, review_seconds=1.0)
        return made

    def read_by_all(self, build):
        for profile in review.REQUIRED:
            self.read(build, profile)
        self.read(build, "board", "google")

    def submitted(self):
        build = self.built()["build"]
        self.read_by_all(build)
        bundle = submission.bundle(self.db, self.project_id, self.manuscript_id, self.home, OWNER)["bundle"]
        today = datetime.date.today().isoformat()
        return build, submission.record(self.db, self.project_id, bundle, today, self.home, OWNER)["submission"]


class NotAnArticle(Next):
    def test_a_project_with_no_charter_in_force_has_no_next_act(self):
        project = store.ensure_project(self.db, "plain", OWNER)
        self.assertIsNone(article_acts.next_act(self.db, project, self.home))


class Literature(Next):
    def test_a_fresh_article_is_to_sign_its_review_and_the_folder_given_is_printed(self):
        self.charter()
        found = self.found()
        self.assertEqual((found.act.phase, found.act.name, found.act.kind), (1, "literature.sign", "owner"))
        self.assertEqual(found.act.command, "auditpapers literature sign --dir <review folder>")
        self.assertEqual(found.passed, ())
        self.assertEqual(self.act(review="reviews/one").command, "auditpapers literature sign --dir reviews/one")
        self.assertIn("the next act is in phase 1 (owner)", found.what)

    def test_a_signed_review_with_no_recorded_version_is_to_be_searched(self):
        self.charter()
        self.signing_decision("the-review", "c" * 64)
        self.assertEqual(self.key(), (1, "literature.search", "owner"))

    def test_a_list_he_decided_is_his_to_send_then_a_gate_then_the_citations(self):
        self.charter()
        self.a_review()
        self.assertEqual(self.key(), (1, "literature.submit-inclusion", "owner"))
        self.assertTrue(self.act().command.endswith("literature submit --part inclusion --dir <review folder>"))
        asked = self.ask("inclusion")
        act = self.act()
        self.assertEqual((act.name, act.kind, act.ids, act.command),
                         ("literature.gate-inclusion", "gate", (asked,), f"auditpapers inbox show {asked}"))
        self.approve(asked)
        self.assertEqual(self.key(), (1, "literature.synthesize", "model"))

    def test_a_request_he_rejected_is_his_to_send_again(self):
        self.charter()
        self.a_review()
        approvals.decide(self.db, self.ask("inclusion"), verdict="rejected", prov=OWNER, review_seconds=None,
                         rationale="not yet")
        self.assertEqual(self.key(), (1, "literature.submit-inclusion", "owner"))

    def test_a_paper_nobody_read_goes_to_a_screener_first_and_then_to_him_blind(self):
        self.charter()
        self.a_review()
        out = lit.record_search(self.db, project_id=self.project_id, protocol=self.proto, registry="openalex",
                                query=QUERY, prov=tool(name="tool:openalex"), records=[
                                    record(doi="10.5555/third", openalex_id="W3", title="A third paper", year=2024)])
        third = next(paper for paper in out["paper_ids"] if paper not in (self.zeng, self.nie))
        act = self.act()
        self.assertEqual((act.name, act.kind), ("literature.screen", "model"))
        self.assertIn("literature screen", act.command)
        lit.screen(self.db, project_id=self.project_id, protocol_id=self.pid, paper_id=third, stage="title_abstract",
                   verdict="include", prov=agent("agent:screener"))
        act = self.act()
        self.assertEqual((act.name, act.kind), ("literature.triage", "owner"))
        # P-58: his decision is blind, so no command that prints a proposal is advised.
        for command in (act.command, *act.look):
            self.assertNotRegex(command, r"literature (papers|claims|status)")

    def test_a_paper_that_waits_at_a_later_stage_is_his_and_no_screener_is_advised(self):
        self.charter()
        self.a_review()
        lit.screen(self.db, project_id=self.project_id, protocol_id=self.pid, paper_id=self.nie,
                   stage="full_text", verdict="unsure", prov=OWNER)
        found = self.found()
        act = found.act
        self.assertEqual((act.name, act.kind), ("literature.triage", "owner"))
        self.assertIn("is 'unsure' at full_text", act.what)
        # The position names nobody in phase 1 here and looks further; both are carried.
        self.assertEqual((act.phase, found.position_at, found.position_next), (1, 3, "human:owner"))

    def test_a_request_that_no_longer_matches_the_records_is_his_to_send_again_waiting_or_approved(self):
        self.charter()
        self.a_review()
        asked = self.ask("inclusion")
        lit.screen(self.db, project_id=self.project_id, protocol_id=self.pid, paper_id=self.nie,
                   stage="full_text", verdict="exclude", criterion="E1", prov=OWNER)
        self.assertEqual(self.key(), (1, "literature.submit-inclusion", "owner"))
        self.approve(self.ask("inclusion"))
        self.assertNotEqual(self.act().name, "literature.submit-inclusion")
        lit.screen(self.db, project_id=self.project_id, protocol_id=self.pid, paper_id=self.nie,
                   stage="full_text", verdict="include", prov=OWNER)
        self.assertEqual(self.key(), (1, "literature.submit-inclusion", "owner"))
        self.assertNotEqual(asked, self.ask("inclusion"))

    def test_citations_go_to_a_second_reader_first_and_then_to_him_blind(self):
        self.charter()
        self.a_review()
        self.approve(self.ask("inclusion"))
        self.synthesized()
        act = self.act()
        self.assertEqual((act.name, act.kind), ("literature.challenge", "model"))
        with mock.patch.object(synthesis, "reader_agreement", return_value={"reader": {"read": 1}}):
            act = self.act(review="r")
        self.assertEqual((act.name, act.kind, act.command),
                         ("literature.judge", "owner", "auditpapers literature next --citations --dir r"))
        self.assertEqual(act.look, ())                               # `literature claims` shows the reader's verdict

    def test_judged_citations_are_his_to_send_and_both_approvals_leave_the_phase(self):
        self.charter()
        self.a_review()
        self.approve(self.ask("inclusion"))
        self.judged()
        self.assertEqual(self.key(), (1, "literature.submit-citations", "owner"))
        asked = self.ask("citations")
        self.assertEqual((self.act().name, self.act().ids), ("literature.gate-citations", (asked,)))
        self.approve(asked)
        self.assertEqual(self.act().phase, 3)

    def test_the_folder_given_is_printed_only_for_the_review_its_protocol_names(self):
        """Final review R-0342: with two reviews, the folder given for one was printed in the command of the other."""
        self.literature_closed()
        other = self.root / "another"
        other.mkdir()
        (other / "protocol.yaml").write_text(yaml.safe_dump(dict(REVIEW, id="another-review")), encoding="utf-8")
        lit.register_protocol(self.db, self.project_id, protocol.sign(other, "human:owner", "review_protocol"), OWNER)
        act = self.act(review=str(self.root / "review"))              # the folder of the review that is closed
        self.assertEqual(act.phase, 1)
        self.assertIn("another-review", act.what)
        self.assertTrue(act.command.endswith("--dir <folder of the review another-review>"), act.command)
        self.assertIn(f"--dir {other}", self.act(review=str(other)).command)

    def test_included_papers_with_no_extraction_go_to_the_extractor(self):
        self.charter()
        self.a_review()
        self.approve(self.ask("inclusion"))
        with mock.patch.object(article_acts.extractor, "ROLE", "agent:nobody"):
            self.assertEqual(self.key(), (1, "literature.extract", "model"))
        with mock.patch.object(article_acts, "_with_text", return_value=[]):
            self.assertEqual(self.key(), (1, "literature.texts", "owner"))


class Ideation(Next):
    TYPE = "new_method"

    def test_no_idea_is_his_to_write_one_not_asked_is_his_to_choose_and_a_request_is_a_gate(self):
        self.literature_closed()
        act = self.act()
        self.assertEqual((act.phase, act.name, act.kind), (2, "ideation.idea", "owner"))
        self.assertIn("no idea of the article is recorded", act.what)
        idea = ideas.record(self.db, self.project_id, OWNER, contribution=CONTRIBUTION, refuted_if=REFUTED_IF)
        act = self.act()
        self.assertEqual((act.name, act.kind, act.ids), ("ideation.select", "owner", (idea,)))
        self.assertEqual(act.command, f"auditpapers article select-idea {idea}")
        asked = ideas.select(self.db, idea, OWNER)
        act = self.act()
        self.assertEqual((act.name, act.kind, act.ids), ("ideation.gate", "gate", (asked,)))
        approvals.decide(self.db, asked, verdict="rejected", prov=OWNER, review_seconds=None, rationale="not this one")
        act = self.act()
        self.assertEqual(act.name, "ideation.idea")
        self.assertIn("every idea recorded was rejected", act.what)

    def test_an_approved_idea_leaves_the_phase(self):
        self.literature_closed()
        with mock.patch.object(ideas, "state", return_value={"approved": {"id": "idea_1"}, "count": 1, "waiting": [],
                                                             "rejected": 0, "not_asked": 0}), \
                mock.patch.object(base.article, "_ideation", return_value=base.article._phase(2, "closed", "an idea")):
            self.assertEqual(self.act().phase, 3)


class AStudy(Next):
    def test_no_study_is_his_to_sign_one_and_the_folder_given_is_printed(self):
        self.literature_closed()
        act = self.act()
        self.assertEqual((act.phase, act.name, act.kind, act.command),
                         (3, "study.sign", "owner", "auditpapers study sign <study folder>"))
        self.assertEqual(self.act(studies=("studies/a",)).command, "auditpapers study sign studies/a")

    def test_an_unsigned_study_that_ran_is_his_to_sign_by_its_own_folder(self):
        self.literature_closed()
        folder = self.a_study(sign=False)
        self.run_grid(folder, limit=1)
        act = self.act(studies=(str(self.root / "elsewhere"), str(folder)))
        self.assertEqual((act.phase, act.name, act.command), (3, "study.sign", f"auditpapers study sign {folder}"))
        self.assertEqual(self.act().command, "auditpapers study sign <folder of the study the-study>")

    def test_a_signed_study_is_his_to_run_and_its_code_and_analysis_are_passed_over(self):
        self.literature_closed()
        folder = self.a_study()
        found = self.found(studies=(str(folder),))
        self.assertEqual((found.act.phase, found.act.name, found.act.kind, found.act.command),
                         (5, "study.run", "owner", f"auditpapers study run {folder}"))
        self.assertEqual([phase["number"] for phase in found.passed], [4])
        self.assertIn("no gate looks at the code of a study", found.passed[0]["what"])
        self.run_grid(folder, limit=3)
        self.assertEqual(self.key(), (5, "study.run", "owner"))
        self.run_grid(folder)
        found = self.found(studies=(str(folder),))
        self.assertEqual((found.act.phase, found.act.name, found.act.kind, found.act.command),
                         (7, "study.conclude", "code", f"auditpapers study conclude {folder}"))
        self.assertEqual([phase["number"] for phase in found.passed], [4, 6])
        # The position calls it the owner's move, because he types it: both are carried.
        self.assertEqual((found.position_at, found.position_next), (7, "human:owner"))

    def test_claims_written_are_to_be_sent_and_a_request_on_them_is_a_gate(self):
        self.literature_closed()
        self.run_grid(self.a_study())
        experiment = self.db.one("SELECT id FROM experiment WHERE project_id = ?", (self.project_id,))["id"]
        store.insert(self.db, "claim", {"project_id": self.project_id, "experiment_id": experiment,
                                        "text": "A placeholder claim."}, TOOL)
        self.assertEqual(self.key(), (7, "study.submit", "code"))
        asked = approvals.request(
            self.db, project_id=self.project_id, gate=4, action="approve_conclusions", subject_type="experiment",
            subject_id=experiment, bundle={"code": "d" * 64, "data": "d" * 64, "config": "d" * 64},
            estimated_cost_usd=0.0, max_budget_usd=0.0, protocol_sha256="e" * 64, prov=TOOL)
        act = self.act()
        self.assertEqual((act.name, act.kind, act.ids), ("study.gate", "gate", (asked,)))
        approvals.decide(self.db, asked, verdict="rejected", prov=OWNER, review_seconds=None,
                         rationale="a stand-in owner decides in a test")
        self.assertEqual(self.act().phase, 8)

    def test_a_request_cancelled_with_no_claim_standing_is_to_be_concluded_again(self):
        """Final review R-0150: after a stale claim cancelled the request on the conclusions, the act
        was `study submit`, which refuses when no claim stands."""
        self.literature_closed()
        folder = self.a_study()
        self.run_grid(folder)
        experiment = self.db.one("SELECT id FROM experiment WHERE project_id = ?", (self.project_id,))["id"]
        claim = store.insert(self.db, "claim", {"project_id": self.project_id, "experiment_id": experiment,
                                                "text": "A placeholder claim."}, TOOL)
        asked = approvals.request(
            self.db, project_id=self.project_id, gate=4, action="approve_conclusions", subject_type="experiment",
            subject_id=experiment, bundle={"code": "d" * 64, "data": "d" * 64, "config": "d" * 64},
            estimated_cost_usd=0.0, max_budget_usd=0.0, protocol_sha256="e" * 64, prov=TOOL)
        metric = self.db.one("SELECT id, value FROM metric WHERE project_id = ? LIMIT 1", (self.project_id,))
        store.insert(self.db, "claim_evidence", {"project_id": self.project_id, "claim_id": claim,
                                                 "metric_id": metric["id"], "relation": "supports"}, TOOL)
        invalidation.correct_metric(self.db, self.project_id, metric["id"], metric["value"] + 1.0,
                                    "a stand-in correction", OWNER)
        self.assertEqual(self.db.one("SELECT state FROM approval WHERE id = ?", (asked,))["state"], "cancelled")
        act = self.act(studies=(str(folder),))
        self.assertEqual((act.phase, act.name, act.command),
                         (7, "study.conclude", f"auditpapers study conclude {folder}"))
        self.assertIn("was cancelled and no claim stands", act.what)
        # A claim that stands beside the cancelled request is sent again.
        store.insert(self.db, "claim", {"project_id": self.project_id, "experiment_id": experiment,
                                        "text": "Another placeholder claim."}, TOOL)
        self.assertEqual(self.key(), (7, "study.submit", "code"))

    def test_a_signed_study_is_not_to_be_signed_again_beside_one_that_is_not(self):
        self.literature_closed()
        self.a_study("a-first-study")
        other = self.a_study("b-second-study", sign=False)
        self.run_grid(other, limit=1)
        act = self.act(studies=(str(other),))
        self.assertEqual((act.phase, act.name, act.command), (3, "study.sign", f"auditpapers study sign {other}"))

    def test_the_second_study_is_reached_when_the_first_has_no_act(self):
        self.literature_closed()
        one, two = self.a_study("first-study"), self.a_study("second-study")
        self.run_grid(one)
        act = self.act(studies=(str(one), str(two)))
        self.assertEqual((act.phase, act.command), (5, f"auditpapers study run {two}"))


class TheAgentsFlow(Next):
    def at(self, phase, mover, ids, what="said by the flow", blocked=None):
        if not hasattr(self, "project_id"):
            self.literature_closed()
        with mock.patch.object(flow, "position", return_value=flow.Position(phase, mover, what, ids, blocked)):
            return self.act()

    def code_request(self):
        """A request at gate 2 on code of the experiment, waiting."""
        return approvals.request(
            self.db, project_id=self.project_id, gate=2, action="approve_code", subject_type="artifact",
            subject_id="art_code", bundle={"code": "d" * 64, "data": "d" * 64, "config": "d" * 64},
            estimated_cost_usd=0.0, max_budget_usd=0.0, protocol_sha256="e" * 64, prov=TOOL)

    def test_a_running_execution_is_passed_over_with_the_flow_s_sentence(self):
        """Final review R-0346: a running execution was a `flow run` act, which calls no worker while it runs."""
        self.literature_closed()
        ids = {"plan": "apr_plan", "code": "apr_code", "execution": "apr_run"}
        with mock.patch.object(flow, "position", return_value=flow.Position(
                "execution", flow.RUN, "The execution is running.", ids, None)):
            found = self.found()
        self.assertNotEqual(found.act.name, "flow.step")
        (running,) = [phase for phase in found.passed if phase["number"] == 5]
        self.assertIn("The execution is running.", running["what"])
        self.assertEqual((found.act.phase, found.act.name), (8, "manuscript.create"))

    def test_a_request_of_the_flow_that_waits_keeps_what_blocks_the_flow(self):
        """Final review R-0345: the gate act of an agents' experiment dropped the flow's sentence, and
        with it that the cap was reached."""
        self.literature_closed()
        asked = self.code_request()
        act = self.at("review", flow.OWNER, {"plan": "apr_plan", "code": asked}, "The review of the code failed.",
                      blocked="the cap of 3 code proposals was reached")
        self.assertEqual((act.name, act.kind, act.ids), ("flow.gate", "gate", (asked,)))
        self.assertIn("The review of the code failed. Blocked: the cap of 3 code proposals was reached.", act.what)
        self.assertIn(f"The request at gate 2 waits for you ({asked})", act.what)

    def test_a_step_of_an_agent_is_a_cell_and_names_flow_run(self):
        act = self.at("code", flow.PROGRAMMER, {"plan": "apr_plan"}, "The plan is approved; no code yet.")
        self.assertEqual((act.phase, act.name, act.kind), (4, "flow.step", "cell"))
        self.assertTrue(act.command.startswith(f"auditpapers flow run --project {NAME} "))
        self.assertIn("may ask a model", act.what)

    def test_a_request_of_the_flow_that_waits_is_a_gate_by_its_own_gate_number(self):
        self.literature_closed()
        # Sweep S-056: an OLDER request of the same gate that is not the flow's (an outline, say) was
        # named as the experiment's. It is made first here, so that the oldest waiting request of the
        # gate is not the flow's; the flow's own request is the one named, whatever else waits.
        other = approvals.request(
            self.db, project_id=self.project_id, gate=2, action="approve_code", subject_type="artifact",
            subject_id="art_other", bundle={"code": "a" * 64, "data": "d" * 64, "config": "d" * 64},
            estimated_cost_usd=0.0, max_budget_usd=0.0, protocol_sha256="e" * 64, prov=TOOL)
        time.sleep(0.002)                      # the two requests are told apart by their time
        asked = approvals.request(
            self.db, project_id=self.project_id, gate=2, action="approve_code", subject_type="artifact",
            subject_id="art_code", bundle={"code": "d" * 64, "data": "d" * 64, "config": "d" * 64},
            estimated_cost_usd=0.0, max_budget_usd=0.0, protocol_sha256="e" * 64, prov=TOOL)
        act = self.at("code", flow.OWNER, {"plan": "apr_plan", "code": asked}, "Code waits for the owner at gate 2.")
        self.assertEqual((act.phase, act.name, act.kind, act.ids), (4, "flow.gate", "gate", (asked,)))
        act = self.at("code", flow.OWNER, {"plan": "apr_plan", "code": "apr_gone"}, "Code waits for the owner.")
        self.assertEqual((act.name, other in act.ids), ("flow.owner", False))
        # A request of another gate is not this stage's: the flow's own sentence is given instead.
        act = self.at("plan", flow.OWNER, {"plan": "apr_plan"}, "A plan waits for the owner at gate 1.")
        self.assertEqual((act.phase, act.name, act.kind), (3, "flow.owner", "owner"))
        self.assertEqual(act.command, f"auditpapers flow status --project {NAME}")


class ASurvey(Next):
    TYPE = "survey"

    def test_grades_then_the_report_are_code_then_he_sends_then_a_gate(self):
        self.literature_closed()
        act = self.act(review="r")
        self.assertEqual((act.phase, act.name, act.kind, act.command),
                         (7, "survey.conclude", "code", "auditpapers literature conclude --dir r"))
        review_conclusions.conclude(self.db, self.project_id, self.pid, OWNER)
        act = self.act(review="r")
        self.assertEqual((act.name, act.kind, act.command),
                         ("survey.report", "code", "auditpapers literature report --dir r"))
        literature_report.report(self.db, self.project_id, self.pid, OWNER)
        act = self.act(review="r")
        self.assertEqual((act.name, act.kind, act.command),
                         ("survey.submit", "owner", "auditpapers literature submit --part conclusions --dir r"))
        asked = review_conclusions.submit(self.db, self.project_id, self.pid, OWNER)
        act = self.act()
        self.assertEqual((act.name, act.kind, act.ids), ("survey.gate", "gate", (asked,)))
        self.approve(asked)
        self.assertEqual(self.key(), (8, "manuscript.create", "owner"))

    def test_a_review_whose_conclusions_are_closed_is_passed_beside_one_that_is_not(self):
        self.literature_closed()
        closed = {"review": "a-closed-review", "protocol_id": "pro_none", "closed": True, "state": "approved",
                  "current": True, "approval": "apr_none"}
        (mine,) = review_conclusions.state(self.db, self.project_id)
        with mock.patch.object(review_conclusions, "state", return_value=[closed, mine]):
            act = self.act()
        self.assertEqual(act.name, "survey.conclude")
        self.assertIn(f"{REVIEW['id']}: ", act.what)

    def test_a_survey_has_no_act_of_an_experiment(self):
        self.literature_closed()
        self.assertNotIn(self.act().phase, (3, 4, 5, 6))


class TheManuscript(Next):
    TYPE = "survey"

    def test_from_no_manuscript_to_a_build_that_waits(self):
        self.survey_closed()
        self.assertEqual(self.act().command, f"auditpapers manuscript create --project {NAME} <name>")
        _, asked = self.outlined()
        act = self.act()
        self.assertEqual((act.name, act.kind, act.ids), ("manuscript.gate-outline", "gate", (asked,)))
        approvals.decide(self.db, asked, verdict="rejected", prov=OWNER, review_seconds=1.0, rationale="again")
        self.assertEqual(self.key(), (8, "manuscript.outline", "owner"))

    def test_an_approved_outline_is_to_be_written_then_built_then_decided(self):
        self.survey_closed()
        man, asked = self.outlined()
        approvals.decide(self.db, asked, verdict="approved", prov=OWNER, review_seconds=1.0)
        act = self.act()
        self.assertEqual((act.name, act.kind), ("manuscript.state", "owner"))
        self.assertIn("--section results", act.command)
        manuscript.add_statement(self.db, self.project_id, man, "results", "A sentence of the owner.", [], OWNER)
        act = self.act()
        self.assertEqual((act.name, act.kind, act.command),
                         ("manuscript.build", "owner", f"auditpapers manuscript build --project {NAME} --manuscript main"))
        self.assertIn("has no build", act.what)

    def test_a_build_that_waits_is_a_gate_and_an_approved_one_leaves_the_phase(self):
        self.survey_closed()
        made = self.built(approve=False)
        act = self.act()
        self.assertEqual((act.name, act.kind, act.ids), ("manuscript.gate-build", "gate", (made["approval"],)))
        approvals.decide(self.db, made["approval"], verdict="rejected", prov=OWNER, review_seconds=1.0, rationale="no")
        act = self.act()
        self.assertEqual(act.name, "manuscript.build")
        self.assertIn("rejected", act.what)


    def test_an_approved_build_that_went_stale_is_to_be_built_again(self):
        self.survey_closed()
        made = self.built()
        stale = [{"manuscript_id": self.manuscript_id, "id": made["build"], "stale": 1, "approval_id": made["approval"],
                  "state": "approved"}]
        with mock.patch.object(base.article, "newest_builds", return_value=stale):
            act = self.act()
        self.assertEqual((act.phase, act.name), (8, "manuscript.build"))
        self.assertIn("a newest build that is stale", act.what)


class TheInternalReview(Next):
    TYPE = "survey"

    def test_each_reading_that_lacks_is_a_model_s_then_the_second_family_of_the_board(self):
        self.survey_closed()
        build = self.built()["build"]
        act = self.act()
        self.assertEqual((act.phase, act.name, act.kind, act.ids), (9, "review.read", "model", (build,)))
        self.assertIn(f"--profile {review.REQUIRED[0]} ", act.command)
        for profile in review.REQUIRED:
            self.read(build, profile)
        act = self.act()
        self.assertEqual((act.name, act.kind), ("review.read", "model"))
        self.assertIn("--profile board ", act.command)
        self.assertIn("a second family for the board", act.what)
        self.read(build, "board", "google")
        self.assertEqual(self.act().phase, 10)

    def test_a_comment_without_an_answer_is_his_once_the_readings_are_there(self):
        self.survey_closed()
        build = self.built()["build"]
        said = {"severity": "minor", "target_kind": "statement", "target": self.statement, "comment": "Unclear.",
                "resolve_by": "Say it plainly.", "failure_scenario": "A reader takes it two ways."}
        self.read(build, review.REQUIRED[0], comments=[said])
        self.assertEqual(self.act().name, "review.read")           # the readings are asked for first
        for profile in review.REQUIRED[1:]:
            self.read(build, profile)
        self.read(build, "board", "google")
        act = self.act()
        (comment,) = act.ids
        self.assertEqual((act.name, act.kind), ("review.resolve", "owner"))
        self.assertIn(f"manuscript resolve --project {NAME} {comment} --as", act.command)
        review.resolve(self.db, self.project_id, comment, "fix", "Said plainly in the next build.", OWNER)
        act = self.act()
        self.assertEqual((act.phase, act.name, act.kind, act.ids), (9, "review.revise", "owner", (comment,)))
        self.assertIn("manuscript build --project", act.command)   # a judge reads a build once: a new one first
        manuscript.add_statement(self.db, self.project_id, self.manuscript_id, "results", "Said plainly.", [], OWNER,
                                 supersedes=self.statement)
        again = manuscript_build.build(self.db, self.project_id, self.manuscript_id, self.home, OWNER)
        approvals.decide(self.db, again["approval"], verdict="approved", prov=OWNER, review_seconds=1.0)
        act = self.act()
        self.assertEqual((act.name, act.kind, act.ids), ("review.reread", "model", (comment,)))

    def test_a_reading_names_a_provider_of_a_family_that_neither_wrote_nor_read(self):
        """Final review R-0008: the command of a reading named codex also when codex's family had read or written."""
        self.survey_closed()
        build = self.built()["build"]
        self.assertIn("--provider claude", self.act().command)
        with mock.patch.object(review, "writers", return_value={"providers": ["claude-code"],
                                                                 "families": ["anthropic"], "unknown": []}):
            self.assertIn("--provider codex", self.act().command)
        for profile in review.REQUIRED:
            self.read(build, profile)                               # the board's first family is openai
        self.assertIn("--provider claude", self.act().command)
        with mock.patch.object(review, "writers", return_value={"providers": ["claude-code"],
                                                                 "families": ["anthropic"], "unknown": []}):
            act = self.act()
        self.assertIn("--profile board --provider <a judge of another family>", act.command)
        self.assertIn("neither Claude Code nor Codex can read this build", act.what)

    def test_a_reread_names_the_provider_of_the_family_that_is_to_read_again(self):
        """Final review R-0008: the command of a re-read named codex whatever the family that was to read again."""
        self.survey_closed()
        build = self.built()["build"]
        said = {"severity": "minor", "target_kind": "statement", "target": self.statement, "comment": "Unclear.",
                "resolve_by": "Say it plainly.", "failure_scenario": "A reader takes it two ways."}
        for profile in review.REQUIRED[:-1]:
            self.read(build, profile)
        self.read(build, "board", "anthropic", comments=[said])
        self.read(build, "board", "google", comments=[said])
        first, second = self.act().ids
        review.resolve(self.db, self.project_id, first, "fix", "Said plainly in the next build.", OWNER)
        review.resolve(self.db, self.project_id, second, "fix", "Said plainly in the next build.", OWNER)
        manuscript.add_statement(self.db, self.project_id, self.manuscript_id, "results", "Said plainly.", [], OWNER,
                                 supersedes=self.statement)
        again = manuscript_build.build(self.db, self.project_id, self.manuscript_id, self.home, OWNER)
        approvals.decide(self.db, again["approval"], verdict="approved", prov=OWNER, review_seconds=1.0)
        act = self.act()
        self.assertEqual((act.name, act.ids), ("review.reread", (first,)))
        self.assertIn("--profile board --provider claude", act.command)
        self.read(again["build"], "board", "anthropic")
        act = self.act()
        self.assertEqual((act.name, act.ids), ("review.reread", (second,)))
        self.assertIn("--profile board --provider <the judge of the family google>", act.command)
        self.assertNotIn("antigravity", act.command)

    def test_a_build_that_is_not_approved_is_not_read(self):
        self.survey_closed()
        self.built(approve=False)
        self.assertEqual(self.act().phase, 8)
        self.assertIsNone(article_acts._internal_review(self.db, self.project_id, NAME))
        self.assertIsNone(article_acts._submission(self.db, self.project_id, NAME, self.home))

    def test_a_build_nobody_read_is_not_bundled(self):
        self.survey_closed()
        self.built()
        self.assertIsNone(article_acts._submission(self.db, self.project_id, NAME, self.home))


class TheSubmission(Next):
    TYPE = "survey"

    def test_a_bundle_is_code_and_the_record_of_the_submission_is_his(self):
        self.survey_closed()
        build = self.built()["build"]
        self.read_by_all(build)
        found = self.found()
        self.assertEqual((found.act.phase, found.act.name, found.act.kind, found.act.ids),
                         (10, "submission.bundle", "code", (build,)))
        self.assertEqual(found.position_next, "human:owner")
        bundle = submission.bundle(self.db, self.project_id, self.manuscript_id, self.home, OWNER)["bundle"]
        act = self.act()
        self.assertEqual((act.name, act.kind, act.ids), ("submission.record", "owner", (bundle,)))
        self.assertIn(f"article submitted --project {NAME} --bundle {bundle} --on", act.command)

    def test_an_item_of_the_checklist_that_fails_is_his_to_read(self):
        self.survey_closed()
        self.read_by_all(self.built()["build"])
        failing = {"build": "bld", "failed": ["venue"], "items": [{"key": "venue", "state": "failed", "what": "no page limit"}]}
        with mock.patch.object(submission, "checklist", return_value=failing):
            act = self.act()
        self.assertEqual((act.name, act.kind), ("submission.checklist", "owner"))
        self.assertIn("fails on venue: no page limit", act.what)

    def test_with_no_review_received_the_answer_is_passed_over_and_the_archive_is_next(self):
        self.survey_closed()
        self.submitted()
        found = self.found()
        self.assertEqual([phase["number"] for phase in found.passed], [11])
        self.assertEqual((found.act.phase, found.act.name, found.act.kind), (12, "archive.release", "owner"))


class TheAnswerToReviewers(Next):
    TYPE = "survey"
    REVIEW = base.TheAnswerToReviewers.REVIEW
    received = base.TheAnswerToReviewers.received

    def test_the_answer_is_walked_from_the_items_to_the_resubmission(self):
        self.survey_closed()
        self.submitted()
        got = self.received()
        act = self.act()
        self.assertEqual((act.phase, act.name, act.kind), (11, "response.items", "owner"))
        self.assertIn(f"--review {got['review']} ", act.command)
        response.add_item(self.db, self.project_id, got["review"], self.home, OWNER,
                          quote="The sentence of the owner says nothing a reader can check.", action="text_change",
                          proposal="Say what was measured.", targets=[("statement", self.statement)])
        act = self.act()
        self.assertEqual((act.name, act.kind), ("response.revise", "owner"))
        self.assertIn("manuscript build --project", act.command)
        manuscript.add_statement(self.db, self.project_id, self.manuscript_id, "results",
                                 "A sentence of the owner, said again.", [], OWNER, supersedes=self.statement)
        revised = manuscript_build.build(self.db, self.project_id, self.manuscript_id, self.home, OWNER)
        approvals.decide(self.db, revised["approval"], verdict="approved", prov=OWNER, review_seconds=1.0)
        act = self.act()
        self.assertEqual((act.phase, act.name), (11, "response.letter"))
        outline = {"sections": [{"key": "answers", "title": "Answers", "role": "other", "says": "Each point."}],
                   "open": []}
        asked = manuscript.record_outline(self.db, self.project_id, got["letter"], outline, OWNER)
        approvals.decide(self.db, asked["approval"], verdict="approved", prov=OWNER, review_seconds=1.0)
        manuscript.add_statement(self.db, self.project_id, got["letter"], "answers", "We answer each point.", [], OWNER)
        letter = manuscript_build.build(self.db, self.project_id, got["letter"], self.home, OWNER)
        approvals.decide(self.db, letter["approval"], verdict="approved", prov=OWNER, review_seconds=1.0)
        act = self.act()
        self.assertEqual((act.name, act.kind), ("response.bundle", "code"))
        bundle = submission.bundle(self.db, self.project_id, self.manuscript_id, self.home, OWNER)["bundle"]
        act = self.act()
        self.assertEqual((act.name, act.kind, act.ids), ("response.resubmit", "owner", (bundle,)))
        self.assertIn(f"article resubmitted --project {NAME} --bundle {bundle} --on", act.command)
        response.resubmit(self.db, self.project_id, bundle, datetime.date.today().isoformat(), self.home, OWNER)
        self.assertEqual(self.act().phase, 12)
        self.assertIsNone(article_acts._response(self.db, self.project_id, NAME))      # a round with nothing missing

    def test_an_item_an_agent_proposed_is_his_to_decide(self):
        self.survey_closed()
        self.submitted()
        got = self.received()
        waiting = {"rounds": [{"missing": ["1 item(s) wait for your decision: rsp_1"], "waiting": ["rsp_1"],
                               "reviews": [got["review"]], "manuscript": self.manuscript_id, "build": "bld"}]}
        # The module as it is, its names of the sentences included, with another `state`.
        standin = types.SimpleNamespace(**{**vars(response), "state": lambda db, project_id: waiting})
        with mock.patch.object(article_acts, "response", standin):    # the position reads the records as they are
            act = self.act()
        self.assertEqual((act.name, act.kind, act.ids), ("response.decide", "owner", ("rsp_1",)))
        self.assertIn("article response-decide --project", act.command)


class TheArchive(Next):
    TYPE = "survey"

    def test_lessons_first_then_a_release_then_archiving_and_then_nothing(self):
        self.survey_closed()
        self.submitted()
        self.assertEqual(self.key(), (12, "archive.release", "owner"))
        made = release.make(self.db, self.project_id, self.home, OWNER)["release"]
        act = self.act()
        self.assertEqual((act.name, act.kind, act.ids, act.command),
                         ("archive.archive", "owner", (made,), f"auditpapers project status {NAME} archived"))
        claim = self.db.one("SELECT id FROM claim WHERE project_id = ? LIMIT 1", (self.project_id,))["id"]
        lesson = lessons.propose(self.db, project_id=self.project_id, scope="project", text="Check the split first.",
                                 conditions="any study", evidence=[{"type": "claim", "id": claim}],
                                 prov=Provenance("tool:lessons", "tests", run_ref="r"))
        act = self.act()
        self.assertEqual((act.name, act.kind, act.ids), ("archive.lessons", "owner", (lesson,)))
        self.assertIn(f"lessons decide {lesson} ", act.command)
        lessons.decide(self.db, lesson, "rejected", OWNER, "a stand-in owner decides in a test")
        self.assertEqual(self.act().name, "archive.archive")
        ledger.set_project_status(self.db, self.project_id, "archived", OWNER, reason="the article is done")
        found = self.found()
        self.assertIsNone(found.act)
        self.assertIn("no phase of its track has an act the records can name", found.what)

    def test_an_approved_build_that_is_not_in_the_release_asks_for_a_new_one(self):
        self.survey_closed()
        self.submitted()
        release.make(self.db, self.project_id, self.home, OWNER)
        with mock.patch.object(release, "not_in", return_value=["bld_9"]):
            act = self.act()
        self.assertEqual(act.name, "archive.release")
        self.assertIn("is not in the release bundle", act.what)
        # Sweep S-057: a manifest that cannot be read was taken for a bundle that holds everything.
        with mock.patch.object(release, "not_in", return_value=None):
            act = self.act()
        self.assertEqual(act.name, "archive.unread")
        self.assertIn("verify-release", act.command)
        self.assertNotIn("archived", act.command)


class NothingIsWritten(Next):
    TYPE = "survey"

    def test_reading_the_next_act_writes_no_row(self):
        self.survey_closed()
        self.built()
        tables = [row["name"] for row in self.db.query(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'")]
        before = {table: self.count(table) for table in tables}
        self.found()
        self.assertEqual({table: self.count(table) for table in tables}, before)


class TheCommand(Next):
    """`auditpapers article next`, on a database of its own."""

    def run_cli(self, *words):
        home = self.root / "cli-home"
        with mock.patch.dict("os.environ", {"AUDITPAPERS_HOME": str(home)}):
            os.environ.pop("AUDITPAPERS_DB_URL", None)
            return CliRunner().invoke(main, list(words), catch_exceptions=False)

    def a_charter(self):
        folder = self.root / "charter"
        folder.mkdir(exist_ok=True)
        (folder / base.charter.FILE_NAME).write_text(yaml.safe_dump(base.complete()), encoding="utf-8")
        out = self.run_cli("charter", "sign", "--dir", str(folder), "--yes")
        self.assertEqual(out.exit_code, 0, out.output)

    def test_it_prints_the_act_the_command_and_that_nothing_was_run(self):
        self.a_charter()
        out = self.run_cli("article", "next", "--project", NAME, "--review", "reviews/one")
        self.assertEqual(out.exit_code, 0, out.output)
        self.assertIn("next act  phase 1 literature  owner  literature.sign", out.output)
        self.assertIn("type      auditpapers literature sign --dir reviews/one", out.output)
        self.assertIn("look      auditpapers literature show --dir reviews/one", out.output)
        self.assertIn("nothing was run", out.output)
        self.assertNotIn("status    ", out.output)                     # it agrees with `article status` here

    def test_as_json_it_carries_the_act_and_the_position(self):
        self.a_charter()
        out = self.run_cli("article", "next", "--project", NAME, "--json")
        found = json.loads(out.output)
        self.assertEqual((found["act"]["phase"], found["act"]["kind"], found["position"]["next"]),
                         (1, "owner", "human:owner"))
        self.assertEqual(found["passed"], [])

    def test_a_project_that_is_not_an_article_is_said(self):
        self.a_charter()
        with mock.patch.object(article_acts, "next_act", return_value=None):
            out = self.run_cli("article", "next", "--project", NAME)
        self.assertIn(f"'{NAME}' is not an article", out.output)

    def test_as_json_a_project_that_is_not_an_article_is_null(self):
        """Final review R-0056: `article next --json` printed a sentence, which no reader of JSON can
        parse, for a project with no signed charter."""
        self.a_charter()
        with mock.patch.object(article_acts, "next_act", return_value=None):
            out = self.run_cli("article", "next", "--project", NAME, "--json")
        self.assertEqual(out.exit_code, 0, out.output)
        self.assertIsNone(json.loads(out.output))


class WhereItDiffersFromThePosition(Next):
    def test_the_command_says_both_when_the_position_names_another_mover(self):
        self.literature_closed()
        self.run_grid(self.a_study())
        found = self.found()
        self.assertEqual((found.act.kind, found.position_next), ("code", "human:owner"))
        with mock.patch.object(article_acts, "next_act", return_value=found), \
                mock.patch("auditpapers.cli._db"), mock.patch("auditpapers.cli._project", return_value="p"), \
                mock.patch("auditpapers.cli._home", return_value=self.home):
            out = CliRunner().invoke(main, ["article", "next", "--project", NAME], catch_exceptions=False)
        self.assertIn("status    `article status` names phase 7 conclusions, by human:owner", out.output)
        self.assertIn("passed    phase 4 implementation (open), no act here", out.output)


class EveryCommandIsOneTheCommandLineTakes(Next):
    def test_the_check_itself_refuses_what_the_command_line_would(self):
        self.assertIsNone(accepted("auditpapers literature sign --dir <review folder>"))
        self.assertIn("no command", accepted("auditpapers literature signs --dir x"))
        self.assertIn("no option", accepted("auditpapers literature sign --folder x"))
        self.assertIn("requires", accepted("auditpapers literature sign"))
        self.assertIn("argument(s)", accepted("auditpapers study sign"))
        self.assertIn("argument(s)", accepted("auditpapers literature sign extra --dir x"))
        self.assertIsNone(accepted("auditpapers article verify-release --project p"))       # its argument is optional
