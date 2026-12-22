"""Code grades a statement of a review from the owner's judgments (decision G8).

`supported` and `weak` both need a usable supporting citation, and one citation that is not usable
keeps a statement without a grade. A grade is given again and the statement is never stale: what
a manuscript wrote on a former grade is. The papers, texts and statements are made up, and every
model is a scripted answer.
"""

import unittest
from pathlib import Path

from _util import HUMAN, agent, temp_home, tool
from test_literature_gate import ONE, STATEMENT, Citations, approve
from test_manuscript import OUTLINE
from test_synthesis import NIE_MSE, ZENG_MSE, statement

from auditpapers import approvals, manuscript, manuscript_build, synthesis
from auditpapers import literature as lit
from auditpapers import review_conclusions as conclusions

AGAINST = {"ref": "Nie2022:2", "quote": "we find that the linear baseline is not competitive on Traffic",
           "relation": "contradicts"}
RESTS = "Linear models hold their ground on this benchmark."


def link(name="cps_1", **changes):
    """One citation as `literature_gate.citations` gives it; usable unless a change says otherwise."""
    found = {"claim_passage_id": name, "relation": "supports", "on_list": True, "checks": ["pass", "pass", "pass"],
             "owner": "supports", **changes}
    found["usable"] = (found["on_list"] and found["checks"] == ["pass", "pass", "pass"]
                       and found["owner"] == "supports")
    return found


class TheRule(unittest.TestCase):
    def given(self, *links):
        return conclusions.grade(list(links))

    def test_every_citation_usable_and_supporting_gives_supported(self):
        self.assertEqual(self.given(link(), link("cps_2")), {"grade": "supported", "reasons": []})

    def test_every_citation_usable_and_one_contradicting_gives_weak(self):
        self.assertEqual(self.given(link(), link("cps_2", relation="contradicts")), {"grade": "weak", "reasons": []})

    def test_a_citation_that_waits_for_the_owner_leaves_it_without_a_grade_and_is_named(self):
        self.assertEqual(self.given(link(), link("cps_2", owner=None)),
                         {"grade": "proposed", "reasons": ["the citation cps_2 waits for the owner's judgment"]})

    def test_a_citation_the_owner_refused_leaves_it_without_a_grade_and_is_named(self):
        self.assertEqual(self.given(link(), link("cps_2", owner="does not support")),
                         {"grade": "proposed", "reasons": ["the citation cps_2 was refused by the owner"]})

    def test_a_check_that_failed_and_one_never_made_are_told_apart(self):
        failed = self.given(link(checks=["pass", "pass", "fail"]))
        self.assertEqual(failed, {"grade": "proposed", "reasons": ["check 3 of the citation cps_1 failed"]})
        never = self.given(link(checks=["pass", None, "pass"]))
        self.assertEqual(never["grade"], "proposed")
        self.assertEqual(never["reasons"], [("check 2 of the citation cps_1 was never made (`literature "
                                             "attest-version` records the version of a file)")])
        self.assertEqual(self.given(link(checks=[None, "pass", "pass"]))["reasons"],
                         ["check 1 of the citation cps_1 was never made"])

    def test_a_citation_of_a_paper_off_the_inclusion_list_leaves_it_without_a_grade(self):
        self.assertEqual(self.given(link(), link("cps_2", on_list=False)), {
            "grade": "proposed", "reasons": ["the citation cps_2 is of a paper that is not on the inclusion list"]})

    def test_every_reason_of_every_citation_is_listed(self):
        found = self.given(link(owner=None, checks=["pass", "fail", "pass"]), link("cps_2", owner="does not support"))
        self.assertEqual(found["reasons"], ["check 2 of the citation cps_1 failed",
                                            "the citation cps_1 waits for the owner's judgment",
                                            "the citation cps_2 was refused by the owner"])

    def test_usable_citations_that_all_contradict_give_no_grade(self):
        self.assertEqual(self.given(link(relation="contradicts"), link("cps_2", relation="contradicts")),
                         {"grade": "proposed", "reasons": ["no usable citation supports it"]})

    def test_no_citation_gives_no_grade(self):
        self.assertEqual(self.given(), {"grade": "proposed", "reasons": ["it has no citation"]})

    def test_the_rule_never_gives_refuted(self):
        cases = [[link(relation=one, owner=owner), link("cps_2", relation=other)]
                 for one in ("supports", "contradicts") for other in ("supports", "contradicts")
                 for owner in ("supports", "does not support", None)]
        self.assertEqual({conclusions.grade(case)["grade"] for case in cases}, {"supported", "weak", "proposed"})


class Survey(Citations):
    """A review with two included papers, and a manuscript of the same project under an approved outline."""

    def setUp(self):
        super().setUp()
        self.paper = manuscript.create(self.db, self.a, "article", HUMAN)
        approve(self.db, manuscript.record_outline(self.db, self.a, self.paper, OUTLINE, HUMAN)["approval"])
        self._built = temp_home()
        self.addCleanup(self._built.cleanup)

    def state(self, text, bindings, section="results", prov=HUMAN):
        return manuscript.add_statement(self.db, self.a, self.paper, section, text, list(bindings), prov)

    def rests_on(self, claim, text=RESTS):
        return self.state(text, [{"key": "c1", "kind": "claim", "record": claim}])["statement"]

    def build(self):
        return manuscript_build.build(self.db, self.a, self.paper, Path(self._built.name), HUMAN)

    def conclude(self, prov=HUMAN):
        return conclusions.conclude(self.db, self.a, self.pid, prov)

    def held(self, claim):
        row = self.db.one("SELECT assessment, stale FROM claim WHERE id = ?", (claim,))
        return row["assessment"], row["stale"]

    def stale(self, table, row_id):
        return self.db.one(f"SELECT stale FROM {table} WHERE id = ?", (row_id,))["stale"]  # nosec B608

    def exclude(self, paper):
        return lit.screen(self.db, project_id=self.a, protocol_id=self.pid, paper_id=paper, stage="title_abstract",
                          verdict="exclude", criterion="E1", prov=HUMAN)

    def count(self, table):
        return self.db.one(f"SELECT COUNT(*) AS n FROM {table}")["n"]  # nosec B608

    def supported(self):
        """One statement with two citations, both judged by the owner, graded `supported`."""
        claim, links = self.judged()
        self.conclude()
        return claim, links


class TheRuleOnRecords(Survey):
    def now(self):
        (found,) = conclusions.graded(self.db, self.a, self.pid)
        return found["grade"], found["reasons"]

    def test_two_supporting_citations_he_judged_give_supported(self):
        self.judged()
        self.assertEqual(self.now(), ("supported", []))

    def test_a_contradicting_citation_he_confirmed_gives_weak(self):
        (claim,) = self.synthesize(statement(ONE, ZENG_MSE, AGAINST))
        for found in self.links(claim):
            self.judge(found)
        self.assertEqual(self.now(), ("weak", []))

    def test_a_pass_of_a_second_reader_is_not_the_owner_s(self):
        (claim,) = self.synthesize(statement(STATEMENT, ZENG_MSE, NIE_MSE))
        first, second = self.links(claim)
        self.judge(first)
        lit.check(self.db, project_id=self.a, claim_passage_id=second, level=4, outcome="pass",
                  method="model-judgment", prov=tool(name="tool:challenge"))
        self.assertEqual(self.now(), ("proposed", [f"the citation {second} waits for the owner's judgment"]))

    def test_a_check_of_the_version_that_fails_takes_the_grade_away(self):
        _, (first, _) = self.judged()
        lit.check(self.db, project_id=self.a, claim_passage_id=first, level=2, outcome="fail",
                  method="version-match", prov=tool(name="tool:literature"))
        self.assertEqual(self.now(), ("proposed", [f"check 2 of the citation {first} failed"]))

    def test_a_cited_paper_that_left_the_list_takes_the_grade_away(self):
        _, (_, second) = self.judged()
        self.exclude(self.nie)
        self.assertEqual(self.now(), ("proposed", [(f"the citation {second} is of a paper that is not on the "
                                                    "inclusion list")]))


class Concluding(Survey):
    def test_the_grade_is_written_in_a_tool_s_name_with_an_audit_row_and_an_observation(self):
        claim, _ = self.judged()
        self.assertEqual(self.held(claim), ("proposed", 0))
        out = self.conclude()
        self.assertEqual(self.held(claim), ("supported", 0))
        self.assertEqual(out, {"stale": [], "statements": [{
            "claim_id": claim, "text": STATEMENT, "grade": "supported", "was": "proposed", "changed": True,
            "reasons": [], "stale": False}]})
        row = self.db.one("SELECT actor, details_json FROM audit_log WHERE action = 'claim:assessed' "
                          "AND subject_id = ?", (claim,))
        self.assertEqual(row["actor"], "tool:review-conclusions")
        self.assertIn('"assessment":"supported"', row["details_json"].replace(" ", ""))
        self.assertIn("graded on the order of human:owner", row["details_json"])
        seen = self.db.one("SELECT actor, source, text FROM observation ORDER BY id DESC LIMIT 1")
        self.assertEqual((seen["actor"], seen["source"]),
                         ("tool:review-conclusions", f"review:{self.pid} graded on the order of human:owner"))
        self.assertIn(f"grade of the review statement {claim}: supported (was no grade)", seen["text"])

    def test_a_caller_that_is_not_a_person_is_refused_and_nothing_is_written(self):
        claim, _ = self.judged()
        for prov in (agent("agent:synthesizer"), tool(name="tool:literature")):
            with self.assertRaises(conclusions.ConclusionsError) as raised:
                self.conclude(prov)
            self.assertIn("the owner orders the grading", str(raised.exception))
        self.assertEqual((self.held(claim), self.count("observation")), (("proposed", 0), 0))

    def test_a_review_with_no_synthesis_is_refused(self):
        with self.assertRaises(conclusions.ConclusionsError) as raised:
            self.conclude()
        self.assertIn("no statement of a synthesis is recorded for this review", str(raised.exception))

    def test_a_statement_that_cannot_be_graded_is_left_out_with_the_reasons(self):
        (claim,) = self.synthesize(statement(STATEMENT, ZENG_MSE, NIE_MSE))
        first, second = self.links(claim)
        self.judge(first)
        (said,) = self.conclude()["statements"]
        self.assertEqual((said["grade"], said["changed"], said["reasons"]),
                         ("proposed", False, [f"the citation {second} waits for the owner's judgment"]))
        self.assertEqual((self.held(claim), self.count("observation")), (("proposed", 0), 0))

    def test_only_the_statements_of_the_newest_synthesis_are_graded(self):
        earlier, _ = self.supported()
        (later,) = self.synthesize(statement(ONE, ZENG_MSE))
        self.judge(self.links(later)[0])
        out = self.conclude()
        self.assertEqual([item["claim_id"] for item in out["statements"]], [later])
        self.assertEqual((self.held(earlier), self.held(later)), (("supported", 0), ("supported", 0)))

    def test_a_second_run_with_nothing_changed_writes_nothing(self):
        self.supported()
        before = (self.count("observation"), self.count("audit_log"))
        (said,) = self.conclude()["statements"]
        self.assertEqual((said["grade"], said["was"], said["changed"]), ("supported", "supported", False))
        self.assertEqual((self.count("observation"), self.count("audit_log")), before)

    def test_a_first_grade_marks_nothing_stale(self):
        self.judged()
        self.assertEqual(conclusions.reach(self.db, self.a, self.pid), [])
        self.assertEqual(self.conclude()["stale"], [])
        self.assertEqual(self.db.query("SELECT id FROM statement WHERE stale = 1"), [])

    def test_a_grade_that_changes_marks_what_a_manuscript_wrote_on_it_and_says_so_before(self):
        claim, (_, second) = self.supported()
        written = self.rests_on(claim)
        made = self.build()
        approve(self.db, made["approval"])
        self.exclude(self.nie)                       # not a refusal: the grade is out of date until he concludes
        self.assertEqual((self.held(claim), self.stale("statement", written)), (("supported", 0), 0))
        expected = [("statement", written), ("manuscript_build", made["build"])]
        self.assertEqual(conclusions.reach(self.db, self.a, self.pid), expected)
        out = self.conclude()
        self.assertEqual(out["stale"], expected)
        (said,) = out["statements"]
        self.assertEqual((said["grade"], said["was"], said["changed"], said["reasons"]),
                         ("proposed", "supported", True,
                          [f"the citation {second} is of a paper that is not on the inclusion list"]))
        self.assertEqual(self.held(claim), ("proposed", 0))                       # given again, never stale
        self.assertEqual((self.stale("statement", written), self.stale("manuscript_build", made["build"])), (1, 1))
        self.assertEqual(approvals.get(self.db, made["approval"])["state"], "cancelled")
        reason = self.db.one("SELECT stale_reason FROM statement WHERE id = ?", (written,))["stale_reason"]
        self.assertIn(f"the grade of the review statement {claim} went from supported to no grade", reason)
        self.assertEqual(conclusions.reach(self.db, self.a, self.pid), [])

    def test_a_manuscript_statement_stays_as_it_is_when_the_grade_is_the_same(self):
        claim, _ = self.supported()
        written = self.rests_on(claim)
        self.assertEqual(conclusions.reach(self.db, self.a, self.pid), [])     # nothing would go stale
        self.assertEqual(self.conclude()["stale"], [])
        self.assertEqual(self.stale("statement", written), 0)

    def test_a_stale_statement_is_left_out_and_said(self):
        claim, _ = self.supported()
        self.db.execute("UPDATE claim SET stale = 1, stale_reason = 'tests' WHERE id = ?", (claim,))
        (said,) = self.conclude()["statements"]
        self.assertEqual((said["stale"], said["changed"], said["reasons"]), (True, False, ["the statement is stale"]))
        self.assertEqual(self.held(claim), ("supported", 1))

    def test_a_failure_while_grading_writes_no_grade(self):
        first, _ = self.judged()
        with self.assertRaises(RuntimeError), self.db.tx():
            self.conclude()
            raise RuntimeError("the caller fails after the grading")
        self.assertEqual((self.held(first), self.count("observation")), (("proposed", 0), 0))


class AJudgment(Survey):
    def test_a_refusal_lowers_the_grade_at_once_and_the_statement_is_not_stale(self):
        claim, (first, _) = self.supported()
        marked = []
        synthesis.judge(self.db, self.a, first, supports=False, prov=HUMAN, marked=marked)
        self.assertEqual((self.held(claim), marked), (("proposed", 0), []))
        seen = self.db.one("SELECT source, text FROM observation ORDER BY id DESC LIMIT 1")
        self.assertEqual(seen["source"], f"review:{self.pid} after the owner refused the citation {first}")
        self.assertIn(f"the citation {first} was refused by the owner", seen["text"])

    def test_judging_it_again_does_not_raise_the_grade_and_concluding_does(self):
        claim, (first, _) = self.supported()
        self.judge(first, supports=False)
        self.judge(first, supports=True)             # a verdict typed wrong, then corrected
        self.assertEqual(self.held(claim), ("proposed", 0))
        (said,) = self.conclude()["statements"]
        self.assertEqual((said["grade"], said["was"], self.held(claim)), ("supported", "proposed", ("supported", 0)))

    def test_a_judgment_gives_no_first_grade(self):
        claim, links = self.judged()
        for found in links:
            self.judge(found)
        self.assertEqual((self.held(claim), self.count("observation")), (("proposed", 0), 0))
        self.judge(links[0], supports=False)                                      # nor does a refusal write one
        self.assertEqual((self.held(claim), self.count("observation")), (("proposed", 0), 0))

    def test_a_judgment_that_supports_changes_no_grade(self):
        claim, (first, _) = self.supported()
        self.exclude(self.nie)                       # the rule would now give no grade
        before = self.count("observation")
        self.judge(first, supports=True)
        self.assertEqual((self.held(claim), self.count("observation")), (("supported", 0), before))

    def test_a_refusal_marks_what_a_manuscript_wrote_on_the_grade_and_lists_it_before(self):
        claim, (first, _) = self.supported()
        written = self.rests_on(claim)
        made = self.build()
        approve(self.db, made["approval"])
        expected = [("statement", written), ("manuscript_build", made["build"])]
        self.assertEqual(synthesis.refusal_reach(self.db, self.a, first), expected)
        self.assertEqual(conclusions.refusal_reach(self.db, self.a, first), expected)
        marked = []
        synthesis.judge(self.db, self.a, first, supports=False, prov=HUMAN, marked=marked)
        self.assertEqual(marked, expected)
        self.assertEqual((self.stale("statement", written), self.stale("manuscript_build", made["build"])), (1, 1))
        self.assertEqual(approvals.get(self.db, made["approval"])["state"], "cancelled")
        self.assertEqual(synthesis.refusal_reach(self.db, self.a, first), [])

    def test_a_statement_that_cites_the_link_and_rests_on_its_statement_is_listed_once(self):
        claim, (first, _) = self.supported()
        written = self.state(r"Linear models hold their ground \cite{k1}.", [
            {"key": "k1", "kind": "citation", "record": first}, {"key": "c1", "kind": "claim", "record": claim}])
        self.assertEqual(synthesis.refusal_reach(self.db, self.a, first), [("statement", written["statement"])])

    def test_a_refusal_leaves_a_stale_statement_as_it_is(self):
        claim, (first, _) = self.supported()
        self.db.execute("UPDATE claim SET stale = 1, stale_reason = 'tests' WHERE id = ?", (claim,))
        before = self.count("observation")
        self.assertEqual(conclusions.refusal_reach(self.db, self.a, first), [])
        self.judge(first, supports=False)
        self.assertEqual((self.held(claim), self.count("observation")), (("supported", 1), before))

    def test_a_judgment_that_supports_a_citation_refused_before_writes_no_grade(self):
        claim, (first, _) = self.supported()
        self.judge(first, supports=False)
        before = (self.count("observation"), self.count("audit_log"))
        self.assertEqual(conclusions.regrade(self.db, self.a, claim, HUMAN, cause="tests"), [])   # it holds no grade
        self.assertEqual((self.count("observation"), self.count("audit_log")), before)

    def test_a_refusal_rolled_back_leaves_the_grade(self):
        claim, (first, _) = self.supported()
        with self.assertRaises(RuntimeError), self.db.tx():
            synthesis.judge(self.db, self.a, first, supports=False, prov=HUMAN)
            raise RuntimeError("the caller fails after the judgment")
        self.assertEqual(self.held(claim), ("supported", 0))

    def test_a_refused_citation_of_a_claim_that_is_no_statement_of_a_review_grades_nothing(self):
        claim = self.claim()
        passage = self.db.one("SELECT ps.id FROM passage ps JOIN document d ON d.id = ps.document_id "
                              "WHERE d.paper_id = ? AND ps.ordinal = 1", (self.zeng,))["id"]
        found = lit.cite(self.db, project_id=self.a, claim_id=claim, passage_id=passage,
                         quote="LTSF-Linear outperforms existing complex", prov=tool(name="tool:literature"))
        self.db.execute("UPDATE claim SET assessment = 'supported' WHERE id = ?", (claim,))
        self.assertIsNone(conclusions.review_of(self.db, self.a, claim))
        self.assertEqual(conclusions.refusal_reach(self.db, self.a, found), [])
        self.judge(found, supports=False)
        self.assertEqual((self.held(claim), self.count("observation")), (("supported", 0), 0))


class AGradeOutOfDate(Survey):
    """Between a change that is not a refusal and the next `literature conclude`."""

    def test_a_manuscript_binds_no_statement_whose_grade_is_out_of_date(self):
        claim, (_, second) = self.supported()
        self.assertIsNone(conclusions.current_problem(self.db, self.a, claim))
        self.assertIsNone(manuscript.record_problem(self.db, self.a, "claim", claim))
        self.exclude(self.nie)
        said = manuscript.record_problem(self.db, self.a, "claim", claim)
        self.assertEqual(said, conclusions.current_problem(self.db, self.a, claim))
        self.assertIn(f"the grade of the statement {claim} is supported and the records now give no grade", said)
        self.assertIn(f"the citation {second} is of a paper that is not on the inclusion list", said)
        self.assertIn("`literature conclude` grades it again", said)
        with self.assertRaises(manuscript.ManuscriptError) as raised:
            self.rests_on(claim)
        self.assertIn("the records now give no grade", str(raised.exception))

    def test_a_build_is_refused_on_a_statement_whose_grade_is_out_of_date(self):
        claim, _ = self.supported()
        self.rests_on(claim)
        self.exclude(self.nie)
        with self.assertRaises(manuscript_build.BuildError) as raised:
            self.build()
        self.assertIn("the records now give no grade", str(raised.exception))

    def test_a_statement_with_no_grade_is_not_judged_whatever_the_rule_gives(self):
        claim, _ = self.judged()                     # the rule gives supported; he has not concluded
        self.assertEqual(manuscript.record_problem(self.db, self.a, "claim", claim), f"the claim {claim} was not judged")

    def test_a_claim_that_is_no_statement_of_a_review_is_read_as_before(self):
        claim = self.claim()
        self.db.execute("UPDATE claim SET assessment = 'weak' WHERE id = ?", (claim,))
        self.assertIsNone(conclusions.current_problem(self.db, self.a, claim))
        self.assertIsNone(manuscript.record_problem(self.db, self.a, "claim", claim))

    def test_a_graded_statement_of_an_earlier_synthesis_may_still_be_bound_and_is_lowered_like_any_other(self):
        earlier, (first, _) = self.supported()
        self.synthesize(statement(ONE, ZENG_MSE))
        self.assertIsNone(manuscript.record_problem(self.db, self.a, "claim", earlier))
        written = self.rests_on(earlier)
        marked = []
        synthesis.judge(self.db, self.a, first, supports=False, prov=HUMAN, marked=marked)
        self.assertEqual((self.held(earlier), marked), (("proposed", 0), [("statement", written)]))
        self.judge(first, supports=True)
        self.conclude()                              # grades the newest synthesis only: nothing raises it again
        self.assertEqual(self.held(earlier), ("proposed", 0))


if __name__ == "__main__":
    unittest.main()
