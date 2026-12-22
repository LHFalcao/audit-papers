"""Gate 6: the inclusion list and the citations of a review are approved by the owner.

The list is his decisions and nothing else, read at the last screening stage the protocol names.
A request is made by a tool on his order, never by an agent; it is approved only while what it
hashed is what the database holds, and a newer request replaces the one still waiting. The papers,
texts and statements are made up.
"""

import unittest
from unittest import mock

import yaml
from _util import HUMAN, agent, tool
from test_literature import QUERY, REVIEW, TEXT, World, record
from test_synthesis import NIE_MSE, OTHER_TEXT, ZENG_MSE, build, provider, statement

from auditpapers import approvals, extractor, protocol, synthesis
from auditpapers import literature as lit
from auditpapers import literature_gate as gate

STATEMENT = "Zeng2023 reports an MSE of 0.375 on ETTh1, and Nie2022 reports 0.370."
ONE = "Zeng2023 reports an MSE of 0.375 on ETTh1."


def approve(db, approval_id):
    return approvals.decide(db, approval_id, verdict="approved", prov=HUMAN, review_seconds=1.0)


class Review(World):
    """Three papers found by one search of a signed review; nothing decided."""

    STAGES = ("title_abstract", "full_text")

    def setUp(self):
        super().setUp()
        body = dict(REVIEW, screening=dict(REVIEW["screening"], stages=list(self.STAGES)))
        (self.dir / "protocol.yaml").write_text(yaml.safe_dump(body), encoding="utf-8")
        out = self.search([
            record(),
            record(doi="10.5555/patch", arxiv_id="2211.14730v2", openalex_id="W2",
                   title="A Time Series is Worth 64 Words", authors=["Yuqi Nie"], year=2022),
            record(doi="10.5555/third", arxiv_id="2401.00001v1", openalex_id="W3", title="A Third Paper",
                   authors=["Ana Lima"], year=2024)])
        self.pid = out["protocol_id"]
        self.zeng, self.nie, self.lima = out["paper_ids"]
        self.versions = {self.zeng: "arxiv:2205.13504v3", self.nie: "arxiv:2211.14730v2",
                         self.lima: "arxiv:2401.00001v1"}

    def decide(self, paper, verdict, stage="title_abstract", prov=HUMAN, **extra):
        if verdict == "exclude":
            extra.setdefault("criterion", "E1")
        return lit.screen(self.db, project_id=self.a, protocol_id=self.pid, paper_id=paper, stage=stage,
                          verdict=verdict, prov=prov, **extra)

    def text(self, paper, text=TEXT):
        return lit.add_document(self.db, project_id=self.a, paper_id=paper, text=text, version=self.versions[paper],
                                extractor="pdftotext", access="open", prov=tool(name="tool:reader"))

    def found(self, **more):
        return lit.inclusion(self.db, project_id=self.a, protocol_id=self.pid, **more)

    def states(self, **more):
        return {row["paper_id"]: row["state"] for row in self.found(**more)["papers"]}

    def everything_decided(self):
        """Zeng included on its full text, Nie excluded by its abstract, Lima included and never retrieved."""
        self.decide(self.zeng, "include")
        self.text(self.zeng)
        self.decide(self.zeng, "include", stage="full_text")
        self.decide(self.nie, "exclude")
        self.decide(self.lima, "include")

    def ask(self, part="inclusion", prov=HUMAN):
        return gate.submit(self.db, self.a, self.pid, part, prov)


class TheList(Review):
    def test_it_names_the_stages_of_the_protocol_and_every_paper_found(self):
        found = self.found()
        self.assertEqual(found["stages"], ["title_abstract", "full_text"])
        self.assertEqual(self.states(), dict.fromkeys((self.zeng, self.nie, self.lima), "undecided"))
        self.assertEqual((found["included"], found["not_retrieved"]), ([], []))
        self.assertEqual(sorted(row["paper_id"] for row in found["waiting"]), sorted((self.zeng, self.nie, self.lima)))

    def test_with_two_stages_a_paper_is_included_at_the_full_text(self):
        self.decide(self.zeng, "include")
        self.text(self.zeng)
        self.assertEqual(self.states()[self.zeng], "undecided")
        self.assertEqual([(row["paper_id"], row["stage"]) for row in self.found()["waiting"]
                          if row["paper_id"] == self.zeng], [(self.zeng, "full_text")])
        self.decide(self.zeng, "include", stage="full_text")
        self.assertEqual((self.states()[self.zeng], self.found()["included"]), ("included", [self.zeng]))

    def test_a_paper_he_excluded_on_its_full_text_is_not_on_the_list(self):
        self.decide(self.zeng, "include")
        self.text(self.zeng)
        self.decide(self.zeng, "exclude", stage="full_text", criterion="E2")
        found = self.found()
        self.assertEqual((self.states()[self.zeng], found["included"]), ("excluded", []))
        (row,) = [row for row in found["papers"] if row["paper_id"] == self.zeng]
        self.assertEqual(row["decisions"], {"title_abstract": {"verdict": "include", "criterion": None},
                                            "full_text": {"verdict": "exclude", "criterion": "E2"}})

    def test_a_paper_excluded_by_its_abstract_needs_no_second_decision(self):
        self.decide(self.nie, "exclude")
        self.assertEqual(self.states()[self.nie], "excluded")
        self.assertNotIn(self.nie, [row["paper_id"] for row in self.found()["waiting"]])

    def test_included_by_abstract_with_no_text_stored_is_not_retrieved(self):
        self.decide(self.lima, "include")
        found = self.found()
        self.assertEqual((self.states()[self.lima], found["not_retrieved"], found["included"]),
                         ("not retrieved", [self.lima], []))
        self.assertNotIn(self.lima, [row["paper_id"] for row in found["waiting"]])

    def test_a_proposal_on_a_paper_no_search_of_this_review_found_adds_no_paper(self):
        other = lit.register_paper(self.db, self.a, record(doi="10.5555/elsewhere", arxiv_id="2402.00001v1",
                                                           openalex_id="W9", title="Found Elsewhere"),
                                   tool(name="tool:openalex"))
        before, kept = self.found(), gate.bundle(self.db, self.a, self.pid, "inclusion")
        self.decide(other, "include", prov=agent("agent:screener"))
        after = self.found()
        self.assertEqual((after["sha256"], [row["paper_id"] for row in after["papers"]]),
                         (before["sha256"], [row["paper_id"] for row in before["papers"]]))
        self.assertEqual(gate.bundle(self.db, self.a, self.pid, "inclusion"), kept)
        self.decide(other, "include")                         # his own decision on it is another matter
        self.assertEqual(self.states()[other], "not retrieved")

    def test_the_first_stage_he_did_not_include_at_decides(self):
        self.decide(self.zeng, "unsure")
        self.text(self.zeng)
        self.decide(self.zeng, "exclude", stage="full_text")
        self.assertEqual(self.states()[self.zeng], "unsure")
        self.decide(self.zeng, "include")
        self.assertEqual(self.states()[self.zeng], "excluded")

    def test_unsure_at_either_stage_waits_for_him(self):
        self.decide(self.zeng, "unsure")
        self.decide(self.nie, "include")
        self.text(self.nie, OTHER_TEXT)
        self.decide(self.nie, "unsure", stage="full_text")
        self.assertEqual((self.states()[self.zeng], self.states()[self.nie]), ("unsure", "unsure"))
        waiting = {row["paper_id"]: row["stage"] for row in self.found()["waiting"]}
        self.assertEqual((waiting[self.zeng], waiting[self.nie]), ("title_abstract", "full_text"))

    def test_a_proposal_of_an_agent_is_not_on_the_list_and_not_in_its_hash(self):
        self.everything_decided()
        before = self.found()
        self.decide(self.nie, "include", prov=agent("agent:screener"))
        self.decide(self.lima, "exclude", prov=agent("agent:screener"))
        after = self.found()
        self.assertEqual((after["sha256"], after["papers"]), (before["sha256"], before["papers"]))

    def test_its_hash_follows_his_decisions_and_the_texts_stored(self):
        self.everything_decided()
        seen = {self.found()["sha256"]}
        self.text(self.lima)                                  # not retrieved becomes waiting for him
        seen.add(self.found()["sha256"])
        self.decide(self.lima, "include", stage="full_text")
        seen.add(self.found()["sha256"])
        self.decide(self.nie, "include")                      # he changed his mind
        seen.add(self.found()["sha256"])
        self.assertEqual(len(seen), 4)

    def test_the_list_as_it_was_when_a_row_was_written(self):
        self.everything_decided()
        mark = self.decide(self.nie, "unsure", prov=agent("agent:screener"))
        self.decide(self.zeng, "exclude", stage="full_text")
        self.text(self.lima)
        self.assertEqual(self.states(before=mark), {self.zeng: "included", self.nie: "excluded",
                                                    self.lima: "not retrieved"})
        self.assertEqual(self.states(), {self.zeng: "excluded", self.nie: "excluded", self.lima: "undecided"})

    def test_the_extractor_and_the_synthesizer_read_this_list(self):
        self.decide(self.zeng, "include")
        self.text(self.zeng)
        self.assertEqual(extractor.waiting(self.db, self.a, self.pid, "extractor:test"), [])
        self.assertEqual(synthesis._included(self.db, self.a, self.pid), [])
        self.decide(self.zeng, "include", stage="full_text")
        self.assertEqual(extractor.waiting(self.db, self.a, self.pid, "extractor:test"), [self.zeng])
        self.assertEqual([row["id"] for row in synthesis._included(self.db, self.a, self.pid)], [self.zeng])


class OneStage(Review):
    STAGES = ("title_abstract",)

    def test_with_one_stage_the_abstract_decides_and_no_text_is_needed(self):
        self.decide(self.zeng, "include")
        self.decide(self.nie, "exclude")
        found = self.found()
        self.assertEqual(found["stages"], ["title_abstract"])
        self.assertEqual(self.states(), {self.zeng: "included", self.nie: "excluded", self.lima: "undecided"})
        self.assertEqual((found["included"], found["not_retrieved"]), ([self.zeng], []))
        self.assertEqual(extractor.waiting(self.db, self.a, self.pid, "extractor:test"), [])   # no text stored
        self.text(self.zeng)
        self.assertEqual(extractor.waiting(self.db, self.a, self.pid, "extractor:test"), [self.zeng])

    def test_a_text_stored_after_the_approval_leaves_the_list_approved(self):
        self.decide(self.zeng, "include")
        self.decide(self.nie, "exclude")
        self.decide(self.lima, "exclude")
        asked = self.ask()
        approve(self.db, asked)
        self.text(self.zeng)                                  # the reading that extraction needs
        (review,) = gate.state(self.db, self.a)
        self.assertEqual(review["inclusion"], {"approval": asked, "state": "approved", "current": True})


class FullTextOnly(Review):
    STAGES = ("full_text",)

    def test_a_paper_with_no_text_is_not_retrieved_and_one_with_a_text_waits_for_him(self):
        self.text(self.zeng)
        self.assertEqual(self.states(), {self.zeng: "undecided", self.nie: "not retrieved", self.lima: "not retrieved"})
        self.assertEqual(gate.problems(self.db, self.a, self.pid, "inclusion"),
                         [f"{self.zeng} has a stored text and no decision of the owner at full_text",
                          "no paper is included"])
        self.decide(self.zeng, "include", stage="full_text")
        self.assertEqual((self.found()["included"], gate.problems(self.db, self.a, self.pid, "inclusion")),
                         ([self.zeng], []))


class TwoReviews(Review):
    """A second signed review in the same project, with a paper of its own."""

    def setUp(self):
        super().setUp()
        folder = self.dir.parent / "another-review"
        folder.mkdir()
        (folder / "protocol.yaml").write_text(yaml.safe_dump(dict(REVIEW, id="another-review")), encoding="utf-8")
        out = lit.record_search(
            self.db, project_id=self.a, protocol=protocol.sign(folder, "human:owner", "review_protocol"),
            registry="openalex", query=QUERY, prov=tool(name="tool:openalex"), records=[
                record(doi="10.5555/fourth", arxiv_id="2403.00001v1", openalex_id="W4", title="A Fourth Paper",
                       authors=["Rui Melo"], year=2024)])
        self.other, (self.melo,) = out["protocol_id"], out["paper_ids"]

    def test_each_review_has_its_own_list_and_its_own_requests(self):
        self.assertNotIn(self.melo, self.states())
        self.everything_decided()
        first = self.ask()
        lit.screen(self.db, project_id=self.a, protocol_id=self.other, paper_id=self.melo, stage="title_abstract",
                   verdict="include", prov=HUMAN)
        lit.add_document(self.db, project_id=self.a, paper_id=self.melo, text=TEXT, version="arxiv:2403.00001v1",
                         extractor="pdftotext", access="open", prov=tool(name="tool:reader"))
        lit.screen(self.db, project_id=self.a, protocol_id=self.other, paper_id=self.melo, stage="full_text",
                   verdict="include", prov=HUMAN)
        second = gate.submit(self.db, self.a, self.other, "inclusion", HUMAN)
        self.assertEqual((approvals.get(self.db, first)["state"], approvals.get(self.db, second)["state"]),
                         ("waiting", "waiting"))               # a request of one review does not replace the other's
        approve(self.db, second)
        found = {review["review"]: review for review in gate.state(self.db, self.a)}
        self.assertEqual((found[REVIEW["id"]]["inclusion"], found["another-review"]["inclusion"]),
                         ({"approval": first, "state": "waiting", "current": True},
                          {"approval": second, "state": "approved", "current": True}))
        self.assertEqual(gate.changed(self.db, approvals.get(self.db, first)), [])


class TheInclusionRequest(Review):
    def refused(self, said, part="inclusion", prov=HUMAN):
        before = self.db.one("SELECT COUNT(*) AS n FROM approval")["n"]
        with self.assertRaises(gate.GateError) as raised:
            self.ask(part, prov)
        self.assertIn(said, str(raised.exception))
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM approval")["n"], before)

    def test_it_is_refused_while_a_paper_waits_for_his_decision_and_names_the_paper(self):
        self.decide(self.zeng, "include")
        self.text(self.zeng)
        self.decide(self.nie, "unsure")
        self.assertEqual(sorted(gate.problems(self.db, self.a, self.pid, "inclusion")), sorted([
            f"{self.zeng} has a stored text and no decision of the owner at full_text",
            f"{self.nie} is 'unsure' at title_abstract: the owner decides it",
            f"{self.lima} has no decision of the owner at title_abstract",
            "no paper is included"]))
        self.refused(f"{self.lima} has no decision of the owner at title_abstract")

    def test_it_is_refused_while_no_paper_is_included(self):
        for paper in (self.zeng, self.nie):
            self.decide(paper, "exclude")
        self.decide(self.lima, "include")                     # never retrieved: not included
        self.assertEqual(gate.problems(self.db, self.a, self.pid, "inclusion"), ["no paper is included"])
        self.refused("no paper is included")

    def test_it_is_refused_for_a_version_that_is_not_signed(self):
        body = dict(REVIEW, version="0.2.0")
        (self.dir / "protocol.yaml").write_text(yaml.safe_dump(body), encoding="utf-8")
        unsigned = lit.register_protocol(self.db, self.a, self.proto(signed=False), HUMAN)
        with self.assertRaises(gate.GateError) as raised:
            gate.submit(self.db, self.a, unsigned, "inclusion", HUMAN)
        self.assertIn("is not signed", str(raised.exception))

    def test_only_a_person_asks_and_the_request_is_written_in_a_tool_s_name(self):
        self.everything_decided()
        for prov in (agent("agent:screener"), tool(name="tool:literature")):
            self.refused("the owner asks", prov=prov)
        with self.assertRaises(gate.GateError):
            self.ask("everything")
        row = approvals.get(self.db, self.ask())
        self.assertEqual((row["gate"], row["action"], row["subject_type"], row["subject_id"], row["state"]),
                         (6, "approve_inclusion", "inclusion_list", self.pid, "waiting"))
        self.assertEqual((row["requested_by"], row["max_budget_usd"]), ("tool:literature", 0.0))
        self.assertEqual(row["protocol_sha256"],
                         self.db.one("SELECT sha256 FROM protocol WHERE id = ?", (self.pid,))["sha256"])
        self.assertEqual(sorted(row["bundle"]), ["code", "config", "data"])
        self.assertEqual(row["bundle"], gate.bundle(self.db, self.a, self.pid, "inclusion"))
        self.assertEqual(self.ask(), row["id"])               # asking twice is one request

    def test_the_owner_approves_it_and_no_agent_or_tool_can(self):
        self.everything_decided()
        asked = self.ask()
        for prov in (agent("agent:screener"), tool(name="tool:literature")):
            with self.assertRaises(approvals.ApprovalError):
                approvals.decide(self.db, asked, verdict="approved", prov=prov, review_seconds=None)
        approve(self.db, asked)
        self.assertEqual(approvals.get(self.db, asked)["state"], "approved")

    def test_an_approval_after_a_decision_changed_is_refused_and_the_request_cancelled(self):
        self.everything_decided()
        asked = self.ask()
        self.decide(self.nie, "include")
        with self.assertRaises(approvals.StaleApproval) as raised:
            approve(self.db, asked)
        self.assertIn("the inclusion list changed after the request (the owner's decisions); ask again",
                      str(raised.exception))
        self.assertEqual(approvals.get(self.db, asked)["state"], "cancelled")

    def test_a_rejection_is_recorded_whatever_changed(self):
        self.everything_decided()
        asked = self.ask()
        self.decide(self.nie, "include")
        approvals.decide(self.db, asked, verdict="rejected", prov=HUMAN, review_seconds=None, rationale="not yet")
        self.assertEqual(approvals.get(self.db, asked)["state"], "rejected")

    def test_a_newer_request_replaces_the_one_still_waiting(self):
        self.everything_decided()
        first = self.ask()
        self.text(self.lima)
        self.decide(self.lima, "include", stage="full_text")
        second = self.ask()
        self.assertNotEqual(first, second)
        row = approvals.get(self.db, first)
        self.assertEqual(row["state"], "cancelled")
        self.assertIn(f"a newer request on this inclusion list replaces it: {second}", row["state_reason"])
        self.assertEqual(approvals.get(self.db, second)["state"], "waiting")

    def test_asking_again_for_a_list_whose_request_was_cancelled_makes_a_new_request(self):
        self.everything_decided()
        first = self.ask()
        self.decide(self.nie, "include")
        with self.assertRaises(approvals.StaleApproval):
            approve(self.db, first)
        self.decide(self.nie, "exclude")                      # the list is again what the first request hashed
        second = self.ask()
        self.assertNotEqual(first, second)
        self.assertEqual((approvals.get(self.db, second)["state"], self.ask()), ("waiting", second))
        approve(self.db, second)

    def test_a_request_he_rejected_can_be_asked_again_for_the_same_records(self):
        self.everything_decided()
        first = self.ask()
        approvals.decide(self.db, first, verdict="rejected", prov=HUMAN, review_seconds=1.0, rationale="not yet")
        second = self.ask()
        self.assertNotEqual(first, second)
        self.assertEqual((approvals.get(self.db, first)["state"], approvals.get(self.db, second)["state"], self.ask()),
                         ("rejected", "waiting", second))
        approve(self.db, second)

    def test_records_that_return_to_a_state_asked_earlier_get_a_new_request(self):
        self.everything_decided()
        first = self.ask()
        approve(self.db, first)
        self.decide(self.nie, "include")
        second = self.ask()
        self.decide(self.nie, "exclude")                      # again the list the first request was approved for
        third = self.ask()
        self.assertNotIn(third, (first, second))
        self.assertEqual((approvals.get(self.db, second)["state"], approvals.get(self.db, third)["state"]),
                         ("cancelled", "waiting"))
        approve(self.db, third)
        (review,) = gate.state(self.db, self.a)
        self.assertEqual(review["inclusion"], {"approval": third, "state": "approved", "current": True})

    def test_asking_for_a_list_that_is_approved_and_unchanged_writes_nothing(self):
        self.everything_decided()
        first = self.ask()
        approve(self.db, first)
        before = self.db.one("SELECT COUNT(*) AS n FROM approval")["n"]
        self.assertEqual(self.ask(), first)
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM approval")["n"], before)

    def test_a_search_that_brings_a_new_paper_after_the_approval_reopens_the_list(self):
        self.everything_decided()
        asked = self.ask()
        approve(self.db, asked)
        self.search([record(doi="10.5555/later", arxiv_id="2405.00001v1", openalex_id="W8", title="Found Later",
                            authors=["Rui Melo"], year=2024)])
        self.assertEqual(gate.changed(self.db, approvals.get(self.db, asked)),
                         ["the papers found and the texts waiting for a decision"])
        (review,) = gate.state(self.db, self.a)
        self.assertEqual(review["inclusion"], {"approval": asked, "state": "approved", "current": False})

    def test_a_text_that_changes_the_state_of_no_paper_changes_nothing(self):
        self.everything_decided()
        asked = self.ask()
        self.text(self.nie, OTHER_TEXT)                       # Nie was excluded by its abstract
        self.assertEqual(gate.changed(self.db, approvals.get(self.db, asked)), [])
        approve(self.db, asked)

    def direct(self, part, prov):
        row, _ = lit._review_protocol(self.db, self.a, self.pid)
        action, subject = gate.PARTS[part]
        return approvals.request(self.db, project_id=self.a, gate=6, action=action, subject_type=subject,
                                 subject_id=self.pid, bundle=gate.bundle(self.db, self.a, self.pid, part),
                                 max_budget_usd=0.0, protocol_sha256=row["sha256"], prov=prov)

    def test_only_literature_submit_makes_a_request_of_gate_six(self):
        self.everything_decided()
        for part in gate.PARTS:
            for prov in (agent("agent:planner"), HUMAN, tool(name="tool:flow")):
                with self.assertRaises(approvals.ApprovalError) as raised:
                    self.direct(part, prov)
                self.assertIn("`literature submit`", str(raised.exception))
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM approval")["n"], 0)

    def test_a_request_made_while_a_paper_waits_is_never_approved(self):
        self.decide(self.zeng, "include")
        self.text(self.zeng)
        self.decide(self.zeng, "include", stage="full_text")           # Nie and Lima wait for him
        asked = self.direct("inclusion", tool(name="tool:literature"))  # not through `submit`, which refuses
        self.assertEqual(gate.changed(self.db, approvals.get(self.db, asked)), [])
        stopped = gate.problems(self.db, self.a, self.pid, "inclusion")
        self.assertEqual((len(stopped), gate.shown(self.db, approvals.get(self.db, asked))["problems"]), (2, stopped))
        with self.assertRaises(approvals.StaleApproval) as raised:
            approve(self.db, asked)
        self.assertIn(f"{self.nie} has no decision of the owner at title_abstract", str(raised.exception))
        self.assertEqual(approvals.get(self.db, asked)["state"], "cancelled")

    def test_the_request_says_who_ordered_it(self):
        self.everything_decided()
        row = self.db.one("SELECT actor, source FROM approval WHERE id = ?", (self.ask(),))
        self.assertEqual((row["actor"], row["source"]),
                         ("tool:literature", f"review:{self.pid}:inclusion asked by human:owner"))

    def test_a_proposal_of_a_screener_after_the_request_changes_nothing(self):
        self.everything_decided()
        asked = self.ask()
        self.decide(self.nie, "include", prov=agent("agent:screener"))
        self.assertEqual(self.ask(), asked)
        approve(self.db, asked)

    def test_what_the_owner_is_shown(self):
        self.everything_decided()
        asked = approvals.get(self.db, self.ask())
        shown = gate.shown(self.db, asked)
        self.assertEqual((shown["part"], shown["same"], shown["changed"]), ("inclusion", True, []))
        self.assertEqual(shown["searches"], [{"registry": "openalex", "query": QUERY, "found": 3}])
        self.assertEqual((shown["distinct"], shown["stages"]), (3, ["title_abstract", "full_text"]))
        self.assertEqual(shown["excluded"], {"title_abstract": {"E1": 1}, "full_text": {}})
        self.assertEqual(shown["included"], [{"paper_id": self.zeng,
                                              "title": "Are Transformers Effective for Time Series Forecasting?"}])
        self.assertEqual(shown["not_retrieved"], [{"paper_id": self.lima, "title": "A Third Paper"}])
        self.decide(self.zeng, "exclude", stage="full_text", criterion="E2")
        shown = gate.shown(self.db, asked)
        self.assertEqual((shown["same"], shown["changed"]), (False, ["the owner's decisions"]))
        self.assertEqual(shown["excluded"], {"title_abstract": {"E1": 1}, "full_text": {"E2": 1}})

    def test_a_text_stored_for_a_paper_that_was_not_retrieved_is_named_as_what_changed(self):
        self.everything_decided()
        asked = approvals.get(self.db, self.ask())
        self.text(self.lima)                                  # Lima now waits for his full-text decision
        self.assertEqual(gate.shown(self.db, asked)["changed"], ["the papers found and the texts waiting for a decision"])
        self.assertEqual(gate.refusal(self.db, asked), "the inclusion list changed after the request (the papers "
                                                       "found and the texts waiting for a decision); ask again")


class Citations(World):
    """Two included papers with texts and extractions (`test_synthesis.build`); a synthesis on request."""

    def setUp(self):
        super().setUp()
        self._home = self.dir.parent / "var"
        self.pid, self.zeng, self.nie = build(self.db, self.a, self.proto())

    def synthesize(self, *statements_):
        out = synthesis.synthesize(self.db, self.a, self.pid, providers=[provider({"statements": list(statements_)})],
                                   run_ref=f"run_{len(statements_)}_{self.db.one('SELECT COUNT(*) AS n FROM claim')['n']}",
                                   home=self._home)
        return [row["claim_id"] for row in out["recorded"]]

    def links(self, claim):
        return [row["claim_passage_id"] for row in lit.citation_status(self.db, project_id=self.a, claim_id=claim)]

    def judge(self, link, supports=True):
        return synthesis.judge(self.db, self.a, link, supports=supports, prov=HUMAN)

    def ask(self, prov=HUMAN):
        return gate.submit(self.db, self.a, self.pid, "citations", prov)

    def judged(self):
        (claim,) = self.synthesize(statement(STATEMENT, ZENG_MSE, NIE_MSE))
        links = self.links(claim)
        for link in links:
            self.judge(link)
        return claim, links


class TheKeysOfAStatement(Citations):
    """A key once shown never changes: a statement is read back over the list of the rule it was written with."""

    def test_a_statement_written_under_an_earlier_rule_keeps_the_papers_it_was_shown(self):
        out = lit.record_search(
            self.db, project_id=self.a, protocol=self.proto(), registry="openalex", query=QUERY,
            prov=tool(name="tool:openalex"), records=[record(doi="10.5555/third", arxiv_id="2404.00001v1",
                                                             openalex_id="W7", title="A Third Paper",
                                                             authors=["Ana Lima"], year=2024)])
        third = next(paper for paper in out["paper_ids"] if paper not in (self.zeng, self.nie))
        lit.screen(self.db, project_id=self.a, protocol_id=self.pid, paper_id=third, stage="title_abstract",
                   verdict="include", prov=HUMAN)             # by its abstract only: not on the inclusion list
        with mock.patch.object(synthesis, "KEY_RULE", 2):     # as the synthesis wrote before gate 6
            (old,) = self.synthesize(statement(STATEMENT, ZENG_MSE, NIE_MSE))
        (new,) = self.synthesize(statement(ONE, ZENG_MSE))
        self.assertEqual(sorted(synthesis.keys_of(self.db, self.a, self.pid, old)), sorted([self.zeng, self.nie, third]))
        self.assertEqual(sorted(synthesis.keys_of(self.db, self.a, self.pid, new)), sorted([self.zeng, self.nie]))
        source = self.db.one("SELECT source FROM claim WHERE id = ?", (new,))["source"]
        self.assertTrue(source.endswith("k3"), source)


class TheCitationsRequest(Citations):
    def test_it_is_refused_while_no_synthesis_is_recorded(self):
        self.assertEqual(gate.problems(self.db, self.a, self.pid, "citations"),
                         ["no statement of a synthesis is recorded for this review"])
        with self.assertRaises(gate.GateError):
            self.ask()

    def test_it_is_refused_while_a_citation_waits_for_his_judgment_and_names_it(self):
        (claim,) = self.synthesize(statement(STATEMENT, ZENG_MSE, NIE_MSE))
        first, second = self.links(claim)
        self.judge(first)
        lit.check(self.db, project_id=self.a, claim_passage_id=second, level=4, outcome="pass",      # a proposal:
                  method="model-judgment", prov=tool(name="tool:challenge"), details={"verdict": "supports"})
        self.assertEqual(gate.problems(self.db, self.a, self.pid, "citations"),                    # not his judgment
                         [f"the citation {second} of {claim} has no judgment of the owner"])
        with self.assertRaises(gate.GateError) as raised:
            self.ask()
        self.assertIn(second, str(raised.exception))

    def test_it_is_refused_while_no_citation_is_usable(self):
        (claim,) = self.synthesize(statement(STATEMENT, ZENG_MSE, NIE_MSE))
        for link in self.links(claim):
            self.judge(link, supports=False)
        self.assertEqual(gate.problems(self.db, self.a, self.pid, "citations"), ["no citation is usable"])

    def test_the_request_and_its_approval(self):
        self.judged()
        row = approvals.get(self.db, self.ask())
        self.assertEqual((row["gate"], row["action"], row["subject_type"], row["subject_id"], row["requested_by"]),
                         (6, "approve_citations", "citation_list", self.pid, "tool:literature"))
        self.assertEqual(self.ask(), row["id"])
        approve(self.db, row["id"])
        self.assertEqual(approvals.get(self.db, row["id"])["state"], "approved")

    def test_a_judgment_changed_after_the_request_refuses_the_approval(self):
        _, links = self.judged()
        asked = self.ask()
        self.judge(links[0], supports=False)
        with self.assertRaises(approvals.StaleApproval) as raised:
            approve(self.db, asked)
        self.assertIn("the citations changed after the request (the checks of the citations); ask again",
                      str(raised.exception))
        self.assertEqual(approvals.get(self.db, asked)["state"], "cancelled")

    def test_a_new_synthesis_changes_what_was_asked_and_a_newer_request_replaces_it(self):
        self.judged()
        first = self.ask()
        (claim,) = self.synthesize(statement(ONE, ZENG_MSE))
        self.assertEqual(gate.shown(self.db, approvals.get(self.db, first))["changed"],
                         ["the statements", "the checks of the citations"])
        for link in self.links(claim):
            self.judge(link)
        second = self.ask()
        self.assertNotEqual(first, second)
        self.assertEqual(approvals.get(self.db, first)["state"], "cancelled")

    def test_a_reading_of_a_second_reader_after_the_owner_s_changes_nothing(self):
        _, links = self.judged()
        asked = self.ask()
        lit.check(self.db, project_id=self.a, claim_passage_id=links[0], level=4, outcome="fail",
                  method="model-judgment", prov=tool(name="tool:challenge"), details={"verdict": "contradicts"})
        self.assertEqual(self.ask(), asked)
        approve(self.db, asked)

    def exclude(self, paper):
        return lit.screen(self.db, project_id=self.a, protocol_id=self.pid, paper_id=paper, stage="full_text",
                          verdict="exclude", criterion="E1", prov=HUMAN)

    def test_a_citation_of_a_paper_that_left_the_list_is_not_usable_and_the_approval_stops_holding(self):
        _, links = self.judged()
        asked = self.ask()
        approve(self.db, asked)
        self.exclude(self.nie)
        self.assertEqual(gate.changed(self.db, approvals.get(self.db, asked)), ["the checks of the citations"])
        (found,) = gate.citations(self.db, self.a, self.pid)
        self.assertEqual([(link["claim_passage_id"], link["on_list"], link["usable"]) for link in found["citations"]],
                         [(links[0], True, True), (links[1], False, False)])
        (shown,) = gate.shown(self.db, approvals.get(self.db, asked))["statements"]
        self.assertEqual([(link["on_list"], link["usable"]) for link in shown["citations"]],
                         [(True, True), (False, False)])
        self.assertEqual((shown["strength"]["citations"], shown["strength"]["usable"], shown["strength"]["off_list"]),
                         (2, 1, 1))
        self.assertEqual(gate.problems(self.db, self.a, self.pid, "citations"), [])
        again = self.ask()
        self.assertNotEqual(again, asked)
        approve(self.db, again)
        self.exclude(self.zeng)
        self.assertEqual(gate.problems(self.db, self.a, self.pid, "citations"), ["no citation is usable"])

    def test_a_citation_of_a_paper_off_the_list_needs_no_judgment_of_his(self):
        (claim,) = self.synthesize(statement(STATEMENT, ZENG_MSE, NIE_MSE))
        first, second = self.links(claim)
        self.judge(first)
        self.assertEqual(gate.problems(self.db, self.a, self.pid, "citations"),
                         [f"the citation {second} of {claim} has no judgment of the owner"])
        self.exclude(self.nie)
        self.assertEqual(gate.problems(self.db, self.a, self.pid, "citations"), [])

    def test_a_request_made_while_a_citation_waits_is_never_approved(self):
        (claim,) = self.synthesize(statement(STATEMENT, ZENG_MSE, NIE_MSE))
        first, second = self.links(claim)
        self.judge(first)
        row, _ = lit._review_protocol(self.db, self.a, self.pid)
        asked = approvals.request(self.db, project_id=self.a, gate=6, action="approve_citations",
                                  subject_type="citation_list", subject_id=self.pid,
                                  bundle=gate.bundle(self.db, self.a, self.pid, "citations"), max_budget_usd=0.0,
                                  protocol_sha256=row["sha256"], prov=tool(name="tool:literature"))
        with self.assertRaises(approvals.StaleApproval) as raised:
            approve(self.db, asked)
        self.assertIn(f"the citation {second} of {claim} has no judgment of the owner", str(raised.exception))

    def test_a_check_of_the_version_that_fails_after_the_request_refuses_the_approval(self):
        _, links = self.judged()
        asked = self.ask()
        lit.check(self.db, project_id=self.a, claim_passage_id=links[0], level=2, outcome="fail",
                  method="version-match", prov=tool(name="tool:literature"))
        self.assertEqual(gate.shown(self.db, approvals.get(self.db, asked))["changed"], ["the checks of the citations"])
        with self.assertRaises(approvals.StaleApproval):
            approve(self.db, asked)

    def test_what_the_owner_is_shown(self):
        claim, links = self.judged()
        self.judge(links[1], supports=False)
        shown = gate.shown(self.db, approvals.get(self.db, self.ask()))
        self.assertEqual((shown["part"], shown["same"], len(shown["statements"])), ("citations", True, 1))
        (found,) = shown["statements"]
        self.assertEqual((found["claim_id"], found["text"], found["strength"]["label"]),
                         (claim, STATEMENT, "several sources"))
        self.assertEqual([(row["claim_passage_id"], row["relation"], row["usable"], row["owner"])
                          for row in found["citations"]],
                         [(links[0], "supports", True, "supports"), (links[1], "supports", False, "does not support")])
        self.assertEqual(sorted(found["citations"][0]), ["claim_passage_id", "left_out", "on_list", "owner", "paper",
                                                         "quote", "relation", "usable"])


class TheState(Citations):
    def state(self):
        (found,) = gate.state(self.db, self.a)
        return found

    def test_a_review_with_nothing_asked(self):
        found = self.state()
        self.assertEqual((found["review"], found["protocol_id"], found["closed"]), (REVIEW["id"], self.pid, False))
        self.assertEqual((found["inclusion"], found["citations"]),
                         ({"approval": None, "state": "not asked", "current": None},
                          {"approval": None, "state": "not asked", "current": None}))

    def test_both_approved_and_current_closes_it_and_a_change_reopens_it(self):
        for paper in (self.zeng, self.nie):
            lit.screen(self.db, project_id=self.a, protocol_id=self.pid, paper_id=paper, stage="title_abstract",
                       verdict="include", prov=HUMAN)
        first = gate.submit(self.db, self.a, self.pid, "inclusion", HUMAN)
        self.assertEqual(self.state()["inclusion"], {"approval": first, "state": "waiting", "current": True})
        _, links = self.judged()
        second = self.ask()
        found = self.state()                                  # both asked, both current, neither approved
        self.assertEqual((found["closed"], found["inclusion"]["state"], found["citations"]),
                         (False, "waiting", {"approval": second, "state": "waiting", "current": True}))
        approve(self.db, first)
        self.assertFalse(self.state()["closed"])
        approve(self.db, second)
        found = self.state()
        self.assertEqual((found["closed"], found["inclusion"], found["citations"]),
                         (True, {"approval": first, "state": "approved", "current": True},
                          {"approval": second, "state": "approved", "current": True}))
        self.judge(links[0], supports=False)
        found = self.state()
        self.assertEqual((found["closed"], found["citations"]),
                         (False, {"approval": second, "state": "approved", "current": False}))
        self.assertEqual(found["inclusion"]["current"], True)

    def test_the_newest_signed_version_of_a_review_is_the_one_that_counts(self):
        body = dict(REVIEW, version="0.2.0")
        (self.dir / "protocol.yaml").write_text(yaml.safe_dump(body), encoding="utf-8")
        newer = lit.register_protocol(self.db, self.a, self.proto(), HUMAN)
        self.assertEqual(self.state()["protocol_id"], newer)
        (self.dir / "protocol.yaml").write_text(yaml.safe_dump(dict(REVIEW, version="0.3.0")), encoding="utf-8")
        unsigned = lit.register_protocol(self.db, self.a, self.proto(signed=False), HUMAN)
        self.assertNotEqual(unsigned, newer)
        self.assertEqual(self.state()["protocol_id"], newer)      # a version nobody signed is not a review yet
        with self.assertRaises(gate.GateError) as raised:         # and nothing is asked on the version before
            gate.submit(self.db, self.a, self.pid, "inclusion", HUMAN)
        self.assertIn(f"version {REVIEW['version']} of the review protocol {REVIEW['id']} is not its newest signed "
                      "version (0.2.0)", str(raised.exception))
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM approval")["n"], 0)

    def test_a_request_waiting_on_an_earlier_version_is_cancelled_when_the_newer_one_is_asked_for(self):
        for paper in (self.zeng, self.nie):
            lit.screen(self.db, project_id=self.a, protocol_id=self.pid, paper_id=paper, stage="title_abstract",
                       verdict="include", prov=HUMAN)
        old = gate.submit(self.db, self.a, self.pid, "inclusion", HUMAN)
        self.judged()
        other = self.ask()                                            # the citations of the earlier version
        (self.dir / "protocol.yaml").write_text(yaml.safe_dump(dict(REVIEW, version="0.2.0")), encoding="utf-8")
        newer, _, _ = build(self.db, self.a, self.proto())
        new = gate.submit(self.db, self.a, newer, "inclusion", HUMAN)
        self.assertEqual([approvals.get(self.db, row)["state"] for row in (old, other, new)],
                         ["cancelled", "waiting", "waiting"])         # the part asked for, and no other
        self.assertIn(f"a newer signed version of the review {REVIEW['id']} was asked for: {new}",
                      approvals.get(self.db, old)["state_reason"])

    def test_a_paper_excluded_later_keeps_the_key_its_statement_was_written_with(self):
        self.judged()
        lit.screen(self.db, project_id=self.a, protocol_id=self.pid, paper_id=self.nie, stage="full_text",
                   verdict="exclude", criterion="E1", prov=HUMAN)
        (found,) = gate.citations(self.db, self.a, self.pid)
        self.assertEqual([link["paper"] for link in found["citations"]], ["Zeng2023", "Nie2022"])


class ACitationRefusedLater(unittest.TestCase):
    """G6: a statement of a manuscript that cites a passage goes stale when the owner refuses the citation."""

    def setUp(self):
        import test_manuscript
        self.world = test_manuscript.World("setUp")
        self.world.setUp()
        self.addCleanup(self.world.doCleanups)
        self.db, self.project = self.world.db, self.world.alpha

    def stale(self, statement_id):
        return self.db.one("SELECT stale, stale_reason FROM statement WHERE id = ?", (statement_id,))

    def test_the_statement_that_cites_it_goes_stale(self):
        link = self.world.citation()
        written = self.world.state(r"As shown before \cite{k1}.", [self.world.bound("k1", link, "citation")])
        self.assertEqual(self.stale(written["statement"])["stale"], 0)
        synthesis.judge(self.db, self.project, link, supports=False, prov=HUMAN)
        row = self.stale(written["statement"])
        self.assertEqual(row["stale"], 1)
        self.assertIn(f"the owner judged that the citation {link} does not support its statement", row["stale_reason"])

    def test_the_build_made_from_it_goes_stale_with_its_approval_and_nothing_else_does(self):
        import test_manuscript_build
        world = test_manuscript_build.Built("setUp")
        world.setUp()
        self.addCleanup(world.doCleanups)
        db, project = world.db, world.alpha
        link = world.draft()["link"]
        made = world.build()
        approve(db, made["approval"])
        citing = db.one("SELECT statement_id FROM binding WHERE record_id = ?", (link,))["statement_id"]
        reach = synthesis.refusal_reach(db, project, link)
        self.assertEqual(sorted(reach), sorted([("statement", citing), ("manuscript_build", made["build"])]))
        synthesis.judge(db, project, link, supports=True, prov=HUMAN)
        self.assertEqual(db.one("SELECT stale FROM manuscript_build WHERE id = ?", (made["build"],))["stale"], 0)
        synthesis.judge(db, project, link, supports=False, prov=HUMAN)
        self.assertEqual(db.one("SELECT stale FROM manuscript_build WHERE id = ?", (made["build"],))["stale"], 1)
        self.assertEqual(approvals.get(db, made["approval"])["state"], "cancelled")
        self.assertEqual([row["id"] for row in db.query("SELECT id FROM statement WHERE stale = 1")], [citing])
        self.assertEqual(synthesis.refusal_reach(db, project, link), [])      # nothing is left to mark

    def test_a_refusal_rolled_back_marks_nothing(self):
        link = self.world.citation()
        written = self.world.state(r"As shown before \cite{k1}.", [self.world.bound("k1", link, "citation")])
        with self.assertRaises(RuntimeError), self.db.tx():
            synthesis.judge(self.db, self.project, link, supports=False, prov=HUMAN)
            raise RuntimeError("the caller fails after the judgment")
        self.assertEqual(self.stale(written["statement"])["stale"], 0)
        self.assertEqual(synthesis.fourth_check(self.db, link)["outcome"], "pass")

    def test_a_judgment_that_leaves_it_usable_marks_nothing(self):
        link = self.world.citation()
        written = self.world.state(r"As shown before \cite{k1}.", [self.world.bound("k1", link, "citation")])
        synthesis.judge(self.db, self.project, link, supports=True, prov=HUMAN)
        self.assertEqual(self.stale(written["statement"])["stale"], 0)

    def test_a_refusal_marks_also_when_another_check_had_already_failed(self):
        link = self.world.citation()
        written = self.world.state(r"As shown before \cite{k1}.", [self.world.bound("k1", link, "citation")])
        lit.check(self.db, project_id=self.project, claim_passage_id=link, level=2, outcome="fail",
                  method="version-match", prov=tool(name="tool:literature"))  # no longer usable, nothing marked
        self.assertEqual(self.stale(written["statement"])["stale"], 0)
        marked = []
        synthesis.judge(self.db, self.project, link, supports=False, prov=HUMAN, marked=marked)
        self.assertEqual((self.stale(written["statement"])["stale"], marked), (1, [("statement", written["statement"])]))

    def test_it_reaches_statements_and_builds_and_nothing_else_that_depends_on_the_citation(self):
        import test_manuscript_build

        from auditpapers import store
        world = test_manuscript_build.Built("setUp")
        world.setUp()
        self.addCleanup(world.doCleanups)
        made = world.draft()
        store.insert(world.db, "dependency", {
            "project_id": world.alpha, "dependent_type": "claim", "dependent_id": made["claim"],
            "depends_on_type": "claim_passage", "depends_on_id": made["link"]}, tool(name="tool:test"))
        self.assertNotIn(("claim", made["claim"]), synthesis.refusal_reach(world.db, world.alpha, made["link"]))
        synthesis.judge(world.db, world.alpha, made["link"], supports=False, prov=HUMAN)
        self.assertEqual(world.db.one("SELECT stale FROM claim WHERE id = ?", (made["claim"],))["stale"], 0)


if __name__ == "__main__":
    unittest.main()
