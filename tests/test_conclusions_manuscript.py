"""A claim judged again: the statements of a manuscript that rest on it go stale when its grade changes.

The judge of gate 4 grades a claim, and a statement of a manuscript may rest on a judged claim
(ADR-060). When a later judgement changes the grade (here, a leak found in what the claim is read
from), the statement no longer holds as it was written: it is marked stale as a correction would
mark it (`invalidation.propagate`, from the claim), and a build that holds it fails until it is
revised. The claim itself is not stale: it was judged again, on its current numbers. A judgement
that gives the same grade leaves the statement as it was, and a first grade marks nothing: nothing
was written on a grade before there was one (the pilot writes its report, which depends on its
claims, before the judge reads them). A later change of grade leaves such a report as it was: it
lists the claim and prints no grade, so the change reaches the statements and the builds made from
them and nothing else (`invalidation.propagate`, `only`). The numbers are made up.
"""
import unittest
from pathlib import Path
from unittest import mock

from _util import HUMAN, temp_home
from test_conclusions_study import STUDY, A, World, cell

from auditpapers import approvals, invalidation, manuscript, manuscript_build

OUTLINE = {"sections": [{"key": "results", "title": "Results", "role": "results", "says": "What the runs gave."}],
           "open": ["the research question, in the owner's words"]}
LEAK = "the leak check found in this cell: val targets overlap or precede train targets"


class Written(unittest.TestCase):
    def setUp(self):
        self.world = World(cell(A))
        self.claim = self.world.claim(A)
        self.assertEqual(self.world.verdict(self.claim), ("supported", ""))
        db, project = self.world.db, self.world.project
        self.paper = manuscript.create(db, project, "article", HUMAN)
        approval = manuscript.record_outline(db, project, self.paper, OUTLINE, HUMAN)["approval"]
        approvals.decide(db, approval, verdict="approved", prov=HUMAN, review_seconds=1.0)
        self.statement = manuscript.add_statement(db, project, self.paper, "results", "The studied model does better.",
                                                  [{"key": "c1", "kind": "claim", "record": self.claim}],
                                                  HUMAN)["statement"]

    def row(self, table, row_id):
        return self.world.db.one(f"SELECT * FROM {table} WHERE id = ?", (row_id,))  # nosec B608

    def leaked(self):
        return self.world.verdict(self.claim, study={**STUDY, "leaks": {self.claim: [LEAK]}})

    def test_a_judgement_that_changes_the_grade_marks_the_statement_stale(self):
        self.assertEqual(self.leaked()[0], "refuted")
        statement = self.row("statement", self.statement)
        self.assertEqual(statement["stale"], 1)
        self.assertIn(f"claim {self.claim}", statement["stale_reason"])
        self.assertIn("from supported to refuted", statement["stale_reason"])
        self.assertEqual([row["statement"] for row in manuscript.to_revise(self.world.db, self.world.project,
                                                                           self.paper)], [self.statement])
        self.assertEqual((self.row("claim", self.claim)["stale"], self.row("claim", self.claim)["assessment"]),
                         (0, "refuted"))
        marked = self.world.db.query("SELECT actor, project_id FROM audit_log WHERE action = 'mark_stale' "
                                     "AND subject_id = ?", (self.statement,))
        self.assertEqual([row["actor"] for row in marked], ["tool:advocate"])
        # Sweep S-094: the entry named no project, so a reading of the log by project missed it.
        self.assertEqual([row["project_id"] for row in marked], [self.world.project])

    def test_a_build_that_holds_the_statement_goes_stale_with_it_and_its_approval_is_cancelled(self):
        # The change of grade is followed from the statement to what was built from it.
        home = temp_home()
        self.addCleanup(home.cleanup)
        built = manuscript_build.build(self.world.db, self.world.project, self.paper, Path(home.name), HUMAN)
        self.assertEqual(self.row("manuscript_build", built["build"])["stale"], 0)
        self.assertEqual(self.leaked()[0], "refuted")
        build = self.row("manuscript_build", built["build"])
        self.assertEqual(build["stale"], 1)
        self.assertIn("from supported to refuted", build["stale_reason"])
        self.assertEqual(approvals.get(self.world.db, built["approval"])["state"], "cancelled")

    def test_a_judgement_that_gives_the_same_grade_leaves_the_statement_as_it_was(self):
        self.assertEqual(self.world.verdict(self.claim), ("supported", ""))
        self.assertEqual(self.row("statement", self.statement)["stale"], 0)
        self.assertEqual(manuscript.to_revise(self.world.db, self.world.project, self.paper), [])

    def test_the_grade_and_what_goes_stale_with_it_are_written_together_or_not_at_all(self):
        before = self.world.db.one("SELECT COUNT(*) AS n FROM observation")["n"]
        with mock.patch.object(invalidation, "propagate", side_effect=RuntimeError("the disk is full")), \
                self.assertRaises(RuntimeError):
            self.leaked()
        self.assertEqual(self.row("claim", self.claim)["assessment"], "supported")
        self.assertEqual(self.row("statement", self.statement)["stale"], 0)
        self.assertEqual(self.world.db.one("SELECT COUNT(*) AS n FROM observation")["n"], before)


class Report(unittest.TestCase):
    """The pilot writes its report, which depends on its claims, before the judge has read them."""

    def setUp(self):
        self.world = World(cell(A))
        self.claim = self.world.claim(A)
        self.report = self.world._add("artifact", run_id=None, kind="report", uri="reports/p.md", sha256="r" * 64,
                                      format="markdown", bytes=1)
        self.world._add("dependency", dependent_type="artifact", dependent_id=self.report, depends_on_type="claim",
                        depends_on_id=self.claim)

    def stale(self):
        return self.world.db.one("SELECT stale FROM artifact WHERE id = ?", (self.report,))["stale"]

    def test_the_first_judgement_of_a_claim_marks_nothing_stale(self):
        self.assertEqual(self.world.verdict(self.claim), ("supported", ""))
        self.assertEqual(self.stale(), 0)

    def test_a_later_change_of_grade_leaves_the_report_as_it_was(self):
        # The report lists the claim and prints no grade: nothing in it changed.
        self.assertEqual(self.world.verdict(self.claim), ("supported", ""))
        grade, _ = self.world.verdict(self.claim, study={**STUDY, "leaks": {self.claim: [LEAK]}})
        self.assertEqual(grade, "refuted")
        self.assertEqual(self.stale(), 0)
        self.assertEqual(self.world.db.one("SELECT COUNT(*) AS n FROM audit_log WHERE action = 'mark_stale'")["n"], 0)

    def test_a_correction_of_the_claim_s_metric_still_reaches_the_report(self):
        # The filter is the judge's alone: a corrected value marks the claim and what depends on it.
        self.assertEqual(self.world.verdict(self.claim), ("supported", ""))
        metric = self.world.db.one("SELECT metric_id FROM claim_evidence WHERE claim_id = ?", (self.claim,))["metric_id"]
        invalidation.correct_metric(self.world.db, self.world.project, metric, 0.9, "recomputed", HUMAN)
        self.assertEqual(self.stale(), 1)


if __name__ == "__main__":
    unittest.main()
