"""Gate 4 on the conclusions of a review (decision G8).

One request per review, asked by the owner and written in a tool's name. It hashes the statements
with their stored grades, their citations and the counts of the newest report; it is approved only
while those are what the database holds. The papers, texts and statements are made up.
"""

import unittest

import yaml
from _util import HUMAN, agent, tool
from test_literature import REVIEW
from test_literature_gate import ONE, approve
from test_review_grades import AGAINST, Survey
from test_synthesis import NIE_MSE, ZENG_MSE, build, statement

from auditpapers import approvals, literature_report
from auditpapers import literature as lit
from auditpapers import literature_gate as gate
from auditpapers import review_conclusions as conclusions

STATEMENTS = "the statements and their grades"
CITATIONS = "the citations (a judgment, a check, or whether a cited paper is on the inclusion list)"
COUNTS = "the counts of the review"
OTHER = "Nie2022 reports an MSE of 0.370 on ETTh1."


class Asked(Survey):
    def report(self):
        return literature_report.report(self.db, self.a, self.pid, HUMAN)

    def ready(self):
        """One statement graded `supported`, and a report that is current."""
        claim, links = self.supported()
        self.report()
        return claim, links

    def ask(self, prov=HUMAN, protocol_id=None):
        return conclusions.submit(self.db, self.a, protocol_id or self.pid, prov)

    def missing(self):
        return conclusions.problems(self.db, self.a, self.pid)

    def row(self, approval_id):
        return approvals.get(self.db, approval_id)

    def refused(self, asked, said):
        with self.assertRaises(approvals.StaleApproval) as raised:
            approve(self.db, asked)
        self.assertIn(said, str(raised.exception))
        self.assertEqual(self.row(asked)["state"], "cancelled")


class WhatStopsIt(Asked):
    def stopped(self, *said):
        before = self.count("approval")
        with self.assertRaises(conclusions.ConclusionsError) as raised:
            self.ask()
        self.assertEqual(raised.exception.problems, list(said))
        self.assertIn("the request for the conclusions of the review cannot be made: " + said[0], str(raised.exception))
        self.assertEqual(self.count("approval"), before)

    def test_no_synthesis(self):
        self.stopped("no statement of a synthesis is recorded for this review")

    def test_a_statement_that_was_not_graded_yet_and_no_report(self):
        claim, _ = self.judged()
        self.stopped(f"{claim} has no grade and the records now give supported: run `literature conclude`",
                     "no report of the review is recorded: run `literature report`")

    def test_no_statement_that_can_be_graded(self):
        self.synthesize(statement(ONE, ZENG_MSE))                  # nobody judged its citation
        self.report()
        self.stopped("no statement of the newest synthesis can be given a grade: `literature conclude` says why")

    def test_a_grade_that_is_out_of_date(self):
        claim, _ = self.ready()
        self.exclude(self.nie)
        self.report()
        self.stopped(f"{claim} is graded supported and the records now give no grade: run `literature conclude`",
                     "no statement of the newest synthesis can be given a grade: `literature conclude` says why")

    def test_a_report_that_is_not_current(self):
        self.ready()
        self.judge(self.links(self.synthesize(statement(ONE, ZENG_MSE))[0])[0])
        self.conclude()
        self.assertEqual(self.missing(), [])                       # a judgment and a grade are not in the counts
        self.search([])                                            # a search is
        self.stopped("the review changed since its report: run `literature report` again")

    def test_a_version_that_is_not_the_newest_signed_one(self):
        self.ready()
        (self.dir / "protocol.yaml").write_text(yaml.safe_dump(dict(REVIEW, version="0.2.0")), encoding="utf-8")
        lit.register_protocol(self.db, self.a, self.proto(), HUMAN)
        self.stopped(f"version {REVIEW['version']} of the review protocol {REVIEW['id']} is not its newest signed "
                     "version (0.2.0): the literature phase reads the newest one")

    def test_it_does_not_ask_that_gate_six_be_approved(self):
        self.ready()
        self.assertEqual(self.missing(), [])
        self.assertEqual([found["closed"] for found in gate.state(self.db, self.a)], [False])
        self.assertEqual(self.row(self.ask())["state"], "waiting")


class TheRequest(Asked):
    def test_it_is_written_in_a_tool_s_name_on_the_protocol_row_and_the_owner_decides_it(self):
        self.ready()
        row = self.row(self.ask())
        self.assertEqual((row["gate"], row["action"], row["subject_type"], row["subject_id"], row["requested_by"]),
                         (4, "approve_synthesis", "review_conclusions", self.pid, "tool:literature"))
        source = self.db.one("SELECT source FROM approval WHERE id = ?", (row["id"],))["source"]
        self.assertEqual(source, f"review:{self.pid}:conclusions asked by human:owner")
        self.assertTrue(conclusions.is_request(row))
        self.assertIsNone(gate.part_of(row))                       # it is no request of gate 6
        for prov in (agent("agent:judge"), tool(name="tool:literature")):
            with self.assertRaises(approvals.ApprovalError):
                approvals.decide(self.db, row["id"], verdict="approved", prov=prov, review_seconds=1.0)
        approve(self.db, row["id"])
        self.assertEqual(self.row(row["id"])["state"], "approved")

    def test_only_a_person_asks(self):
        self.ready()
        for prov in (agent("agent:synthesizer"), tool(name="tool:literature")):
            with self.assertRaises(conclusions.ConclusionsError) as raised:
                self.ask(prov)
            self.assertIn("the owner asks for gate 4 on the conclusions of a review", str(raised.exception))
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM approval WHERE gate = 4")["n"], 0)

    def test_only_literature_submit_makes_the_request(self):
        self.ready()
        row, _ = lit.review_protocol(self.db, self.a, self.pid)
        for prov in (agent("agent:planner"), HUMAN, tool(name="tool:flow")):
            with self.assertRaises(approvals.ApprovalError) as raised:
                approvals.request(self.db, project_id=self.a, gate=4, action="approve_synthesis",
                                  subject_type="review_conclusions", subject_id=self.pid,
                                  bundle=conclusions.bundle(self.db, self.a, self.pid), max_budget_usd=0.0,
                                  protocol_sha256=row["sha256"], prov=prov)
            self.assertIn("a request of gate 4 on a review is made by `literature submit`", str(raised.exception))
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM approval WHERE gate = 4")["n"], 0)

    def test_asking_twice_for_the_same_records_is_one_request_waiting_or_approved(self):
        self.ready()
        asked = self.ask()
        self.assertEqual(self.ask(), asked)
        approve(self.db, asked)
        self.assertEqual(self.ask(), asked)
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM approval WHERE gate = 4")["n"], 1)

    def test_a_request_he_rejected_can_be_asked_again_for_the_same_records(self):
        self.ready()
        first = self.ask()
        approvals.decide(self.db, first, verdict="rejected", prov=HUMAN, review_seconds=1.0, rationale="not yet")
        second = self.ask()
        self.assertNotEqual(first, second)
        self.assertEqual((self.row(first)["state"], self.row(second)["state"]), ("rejected", "waiting"))
        approve(self.db, second)

    def test_a_newer_request_replaces_the_one_still_waiting(self):
        self.ready()
        first = self.ask()
        self.judge(self.links(self.synthesize(statement(ONE, ZENG_MSE))[0])[0])
        self.conclude()
        second = self.ask()
        self.assertNotEqual(first, second)
        self.assertEqual((self.row(first)["state"], self.row(second)["state"]), ("cancelled", "waiting"))

    def test_a_request_waiting_on_an_earlier_version_is_cancelled_when_the_newer_one_is_asked_for(self):
        self.ready()
        old = self.ask()
        (self.dir / "protocol.yaml").write_text(yaml.safe_dump(dict(REVIEW, version="0.2.0")), encoding="utf-8")
        self.pid, self.zeng, self.nie = build(self.db, self.a, self.proto())
        self.ready()
        new = self.ask()
        self.assertEqual((self.row(old)["state"], self.row(new)["state"]), ("cancelled", "waiting"))
        self.assertIn(f"a newer signed version of the review {REVIEW['id']} was asked for: {new}",
                      self.row(old)["state_reason"])


class WhatChangesIt(Asked):
    """An approval is refused, and the request cancelled, once what it hashed is no longer what the database holds."""

    def test_a_refused_citation(self):
        _, (first, _) = self.ready()
        asked = self.ask()
        self.judge(first, supports=False)                          # the grade falls with it
        self.assertEqual(conclusions.changed(self.db, self.row(asked)), [STATEMENTS, CITATIONS])
        self.refused(asked, f"the conclusions of the review changed after the request ({STATEMENTS} and {CITATIONS}); "
                            "ask again")

    def test_a_new_synthesis(self):
        self.ready()
        asked = self.ask()
        self.synthesize(statement(ONE, ZENG_MSE))
        self.assertEqual(conclusions.changed(self.db, self.row(asked)), [STATEMENTS, CITATIONS])
        self.refused(asked, STATEMENTS)

    def test_a_cited_paper_that_leaves_the_list_before_and_after_he_concludes(self):
        self.ready()
        asked = self.ask()
        self.exclude(self.nie)                                     # the list is what the counts read, too
        self.assertEqual(conclusions.changed(self.db, self.row(asked)), [CITATIONS, COUNTS])
        self.conclude()
        self.assertEqual(conclusions.changed(self.db, self.row(asked)), [STATEMENTS, CITATIONS, COUNTS])
        self.refused(asked, COUNTS)

    def test_a_decision_with_no_new_report_and_then_the_new_report(self):
        self.ready()
        asked = self.ask()
        self.search([])
        self.assertEqual(conclusions.changed(self.db, self.row(asked)), [COUNTS])
        self.report()
        self.assertEqual(conclusions.changed(self.db, self.row(asked)), [COUNTS])
        self.refused(asked, f"the conclusions of the review changed after the request ({COUNTS}); ask again")

    def test_a_check_whose_outcome_changes(self):
        _, (first, _) = self.ready()
        asked = self.ask()
        lit.check(self.db, project_id=self.a, claim_passage_id=first, level=2, outcome="fail",
                  method="version-match", prov=tool(name="tool:literature"))
        self.assertEqual(conclusions.changed(self.db, self.row(asked)), [CITATIONS])
        self.refused(asked, CITATIONS)

    def test_a_reading_of_a_second_reader_changes_nothing(self):
        _, (first, _) = self.ready()
        asked = self.ask()
        lit.check(self.db, project_id=self.a, claim_passage_id=first, level=4, outcome="fail",
                  method="model-judgment", prov=tool(name="tool:challenge"), details={"verdict": "contradicts"})
        self.assertEqual(self.ask(), asked)
        approve(self.db, asked)

    def test_a_request_made_while_a_grade_is_out_of_date_is_never_approved(self):
        claim, _ = self.judged()
        self.report()
        row, _ = lit.review_protocol(self.db, self.a, self.pid)
        asked = approvals.request(                                 # not through `submit`, which refuses
            self.db, project_id=self.a, gate=4, action="approve_synthesis", subject_type="review_conclusions",
            subject_id=self.pid, bundle=conclusions.bundle(self.db, self.a, self.pid), max_budget_usd=0.0,
            protocol_sha256=row["sha256"], prov=tool(name="tool:literature"))
        self.assertEqual(conclusions.changed(self.db, self.row(asked)), [])
        self.refused(asked, f"the conclusions of the review cannot be approved: {claim} has no grade and the records "
                            "now give supported: run `literature conclude`")

    def test_a_rejection_is_recorded_whatever_changed(self):
        _, (first, _) = self.ready()
        asked = self.ask()
        self.judge(first, supports=False)
        approvals.decide(self.db, asked, verdict="rejected", prov=HUMAN, review_seconds=1.0, rationale="no")
        self.assertEqual(self.row(asked)["state"], "rejected")


class WhatIsShown(Asked):
    def test_the_grades_the_citations_with_their_relation_what_was_left_out_and_the_counts(self):
        graded, later = self.synthesize(statement(ONE, ZENG_MSE, AGAINST), statement(OTHER, NIE_MSE))
        for found in self.links(graded):
            self.judge(found)
        waiting = self.links(later)[0]
        self.conclude()
        made = self.report()
        shown = conclusions.shown(self.db, self.row(self.ask()))
        self.assertEqual((shown["review"], shown["version"], shown["same"], shown["changed"], shown["problems"]),
                         (REVIEW["id"], REVIEW["version"], True, [], []))
        (said,) = shown["statements"]
        self.assertEqual((said["claim_id"], said["text"], said["grade"], said["now"]), (graded, ONE, "weak", "weak"))
        self.assertEqual((said["strength"]["label"], said["strength"]["usable"]), ("contested", 2))
        self.assertEqual([(found["relation"], found["paper"], found["owner"], found["usable"])
                          for found in said["citations"]],
                         [("supports", "Zeng2023", "supports", True), ("contradicts", "Nie2022", "supports", True)])
        self.assertEqual(shown["left_out"], [{"claim_id": later, "text": OTHER, "reasons": [
            f"the citation {waiting} waits for the owner's judgment"]}])
        self.assertEqual((shown["report"], shown["counts"]), (made["report"], made["counts"]))

    def test_it_says_when_the_records_are_not_what_was_asked_for(self):
        _, (first, _) = self.ready()
        asked = self.ask()
        self.judge(first, supports=False)
        shown = conclusions.shown(self.db, self.row(asked))
        self.assertEqual((shown["same"], shown["changed"], shown["statements"]), (False, [STATEMENTS, CITATIONS], []))
        self.assertEqual(shown["left_out"][0]["reasons"], [f"the citation {first} was refused by the owner"])

    def test_a_request_of_another_kind_is_not_shown_here(self):
        self.judged()
        other = self.row(gate.submit(self.db, self.a, self.pid, "citations", HUMAN))
        self.assertFalse(conclusions.is_request(other))
        self.assertEqual((conclusions.changed(self.db, other), conclusions.refusal(self.db, other)), ([], None))
        with self.assertRaises(conclusions.ConclusionsError):
            conclusions.shown(self.db, other)


class TheState(Asked):
    def state(self):
        (found,) = conclusions.state(self.db, self.a)
        return found

    def test_not_asked_waiting_approved_and_changed(self):
        found = self.state()
        self.assertEqual((found["review"], found["version"], found["protocol_id"], found["statements"]),
                         (REVIEW["id"], REVIEW["version"], self.pid, 0))
        self.assertEqual((found["approval"], found["state"], found["current"], found["closed"]),
                         (None, "not asked", None, False))
        _, (first, _) = self.ready()
        asked = self.ask()
        found = self.state()
        self.assertEqual((found["approval"], found["state"], found["current"], found["closed"], found["statements"]),
                         (asked, "waiting", True, False, 1))
        approve(self.db, asked)
        self.assertEqual((self.state()["state"], self.state()["current"], self.state()["closed"]),
                         ("approved", True, True))
        self.judge(first, supports=False)
        self.assertEqual((self.state()["state"], self.state()["current"], self.state()["closed"]),
                         ("approved", False, False))

    def test_the_two_requests_of_gate_six_are_what_they_were(self):
        self.ready()
        approve(self.db, self.ask())
        (found,) = gate.state(self.db, self.a)
        self.assertEqual((found["inclusion"]["state"], found["citations"]["state"], found["closed"]),
                         ("not asked", "not asked", False))
        both = [gate.submit(self.db, self.a, self.pid, part, HUMAN) for part in gate.PARTS]
        for asked in both:
            approve(self.db, asked)
        self.assertTrue(gate.state(self.db, self.a)[0]["closed"])
        self.assertTrue(self.state()["closed"])                    # and gate 6 changed nothing gate 4 hashed


if __name__ == "__main__":
    unittest.main()
