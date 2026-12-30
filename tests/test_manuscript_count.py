"""A statement of a manuscript prints a count of a review (decision G9).

The count is a row of the newest report of its review, bound like a metric: the build prints the
whole number, and a count that stopped being current is refused when the statement is recorded
and again at the build. The papers, decisions and statements are made up.
"""

import json
import sqlite3
import unittest

from _util import HUMAN
from test_literature import include
from test_literature_gate import approve
from test_manuscript import raw_insert
from test_review_grades import Survey

from auditpapers import approvals, literature_report, manuscript, manuscript_build
from auditpapers.agents import build_content, manuscript_reviewer, writer

INCLUDED = r"The review included \res{n1} papers."
OUT_OF_DATE = "the review changed since this count: run `literature report` again"


class Counted(Survey):
    def report(self):
        return {item["name"]: item["id"] for item in literature_report.report(self.db, self.a, self.pid, HUMAN)["counts"]}

    def bound(self, record, key="n1", **more):
        return {"key": key, "kind": "count", "record": record, **more}

    def prints(self, record, text=INCLUDED, key="n1"):
        return self.state(text, [self.bound(record, key)])

    def refused(self, said, text, bindings):
        before = (self.count("statement"), self.count("binding"), self.count("dependency"))
        with self.assertRaises(manuscript.ManuscriptError) as raised:
            self.state(text, bindings)
        self.assertIn(said, str(raised.exception))
        self.assertEqual((self.count("statement"), self.count("binding"), self.count("dependency")), before)


class TheBinding(Counted):
    def test_a_statement_prints_a_count_and_depends_on_it(self):
        counts = self.report()
        written = self.prints(counts["included"])
        (bound,) = self.db.query("SELECT key, kind, record_id, field FROM binding WHERE statement_id = ?",
                                 (written["statement"],))
        self.assertEqual((bound["key"], bound["kind"], bound["record_id"], bound["field"]),
                         ("n1", "count", counts["included"], None))
        (depends,) = self.db.query("SELECT depends_on_type, depends_on_id FROM dependency WHERE dependent_id = ?",
                                   (written["statement"],))
        self.assertEqual((depends["depends_on_type"], depends["depends_on_id"]), ("review_count", counts["included"]))

    def test_a_count_names_no_field_and_is_a_count_of_this_project(self):
        counts = self.report()
        self.refused("a count binding names no field", INCLUDED, [self.bound(counts["included"], field="n")])
        self.refused("rct_nothing is not a count of this project", INCLUDED, [self.bound("rct_nothing")])
        self.assertEqual(manuscript.record_problem(self.db, self.b, "count", counts["included"]),
                         f"{counts['included']} is not a count of this project")

    def test_a_count_bound_and_not_printed_is_refused_like_any_unused_key(self):
        counts = self.report()
        self.refused("'n1' is bound and not used in the text", "The review included some papers.",
                     [self.bound(counts["included"])])

    def test_the_macro_prints_a_metric_a_test_or_a_count_and_nothing_else(self):
        claim, _ = self.supported()
        self.refused(r"\res{n1} prints a number: it is bound to a metric, a test or a count, not to a claim",
                     INCLUDED, [{"key": "n1", "kind": "claim", "record": claim}])

    def test_a_count_whose_review_changed_with_no_new_report_is_refused(self):
        counts = self.report()
        self.search([])
        self.refused(f"the count {counts['included']} (included): {OUT_OF_DATE}", INCLUDED,
                     [self.bound(counts["included"])])

    def test_a_count_of_a_former_report_is_refused_also_when_its_number_is_the_same(self):
        former = self.report()
        self.search([])
        newest = self.report()
        self.assertNotEqual(former["included"], newest["included"])
        said = (f"the count {former['included']} (included) is of a former report: the newest report holds it as "
                f"{newest['included']}; say the statement again with that count")
        self.refused(said, INCLUDED, [self.bound(former["included"])])
        self.prints(newest["included"])
        self.search([])                              # and once the newest report is out of date too, that is said
        self.refused(f"the count {former['included']} (included): {OUT_OF_DATE}", INCLUDED,
                     [self.bound(former["included"])])

    def test_a_count_of_a_former_report_is_not_current_when_the_review_returns_to_the_state_it_counted(self):
        former = self.report()
        self.exclude(self.nie)
        self.report()
        include(self.db, self.a, self.pid, self.nie)           # the state the former report counted; no new report
        self.refused(f"the count {former['included']} (included): {OUT_OF_DATE}", INCLUDED,
                     [self.bound(former["included"])])
        newest = self.report()                                 # a report is written: the newest one counted another
        self.prints(newest["included"])

    def test_a_statement_that_prints_an_unchanged_number_is_said_again_with_the_new_row_before_a_build(self):
        former = self.report()
        written = self.prints(former["included"])["statement"]
        self.build()
        self.search([])
        newest = self.report()
        self.assertEqual(self.stale("statement", written), 0)
        with self.assertRaises(manuscript_build.BuildError) as raised:
            self.build()
        self.assertIn(f"the newest report holds it as {newest['included']}", str(raised.exception))
        manuscript.add_statement(self.db, self.a, self.paper, "results", INCLUDED, [self.bound(newest["included"])],
                                 HUMAN, supersedes=written)
        self.build()


class TheDatabase(Counted):
    def raw(self, record, **changes):
        written = self.state("A sentence with no key.", [])
        row = {"id": f"bnd_{self.count('binding'):03d}x", "project_id": self.a, "manuscript_id": self.paper,
               "statement_id": written["statement"], "key": "n1", "kind": "count", "record_id": record, "field": None,
               "actor": "tool:manuscript", "source": "tests", "run_ref": "run_test",
               "created_at": "2026-12-22T00:00:00Z", **changes}
        return raw_insert(self.db, "binding", row)

    def refused(self, record, **changes):
        with self.assertRaises(sqlite3.IntegrityError) as raised:
            self.raw(record, **changes)
        self.assertIn("a citation, or a count of the newest report of its review", str(raised.exception))

    def test_it_accepts_a_count_of_the_newest_report_and_refuses_the_others(self):
        former = self.report()
        self.raw(former["included"])
        self.search([])
        newest = self.report()
        self.refused(former["included"])                       # of a former report
        self.refused("rct_nothing")
        self.refused(newest["included"], field="n")
        self.raw(newest["included"])
        self.assertEqual(self.count("binding"), 2)

    def test_it_refuses_a_count_of_another_project(self):
        counts = self.report()
        other = manuscript.create(self.db, self.b, "other", HUMAN)
        with self.assertRaises(sqlite3.IntegrityError):
            self.raw(counts["included"], project_id=self.b, manuscript_id=other)

    def test_the_four_older_kinds_are_bound_as_before(self):
        claim, (first, _) = self.supported()
        self.state(r"Linear models hold their ground \cite{k1}.", [
            {"key": "k1", "kind": "citation", "record": first}, {"key": "c1", "kind": "claim", "record": claim}])
        with self.assertRaises(sqlite3.IntegrityError):
            self.raw("met_nothing", kind="metric")
        with self.assertRaises(sqlite3.IntegrityError):
            self.raw(claim, kind="rumour")


class TheBuild(Counted):
    def test_it_prints_the_whole_number_and_records_it(self):
        counts = self.report()
        written = self.prints(counts["included"])
        made = self.build()
        tex = made["tex"].read_text(encoding="utf-8")
        self.assertIn(r"\expandafter\def\csname res@n1\endcsname{\ensuremath{2}}", tex)
        row = self.db.one("SELECT made_from_json FROM manuscript_build WHERE id = ?", (made["build"],))
        (item,) = json.loads(row["made_from_json"])["statements"]
        self.assertEqual((item["statement"], item["bindings"]),
                         (written["statement"], {"n1": ["count", counts["included"], None, "2"]}))
        printed = self.db.one("SELECT printed FROM manuscript_build_binding WHERE build_id = ?", (made["build"],))
        self.assertEqual(printed["printed"], "2")
        self.assertEqual(manuscript_build.value_of(self.db, self.a, {"kind": "count", "record": counts["included"]}),
                         "2")

    def test_it_is_refused_once_the_count_is_no_longer_current(self):
        counts = self.report()
        self.prints(counts["included"])
        self.search([])
        with self.assertRaises(manuscript_build.BuildError) as raised:
            self.build()
        self.assertIn(OUT_OF_DATE, str(raised.exception))


class ANewReport(Counted):
    """What a manuscript wrote on a count goes stale when a newer report gives another number."""

    def test_the_statements_that_print_a_number_that_changed_go_stale_with_the_build_and_its_approval(self):
        counts = self.report()
        changes = self.prints(counts["included"])["statement"]
        stays = self.prints(counts["not_retrieved"], r"\res{n2} papers could not be retrieved.", "n2")["statement"]
        made = self.build()
        approve(self.db, made["approval"])
        self.exclude(self.nie)                                 # included goes from two to one
        self.assertEqual((self.stale("statement", changes), self.stale("manuscript_build", made["build"])), (0, 0))
        out = literature_report.report(self.db, self.a, self.pid, HUMAN)
        self.assertEqual(out["stale"], [("statement", changes), ("manuscript_build", made["build"])])
        self.assertEqual((self.stale("statement", changes), self.stale("statement", stays)), (1, 0))
        self.assertEqual(approvals.get(self.db, made["approval"])["state"], "cancelled")
        reason = self.db.one("SELECT stale_reason FROM statement WHERE id = ?", (changes,))["stale_reason"]
        self.assertIn(f"the count included of the review ltsf-linear-baselines was 2 and is 1 in the report "
                      f"{out['report']}", reason)

    def test_a_report_with_the_same_numbers_marks_nothing(self):
        counts = self.report()
        written = self.prints(counts["included"])["statement"]
        made = self.build()
        approve(self.db, made["approval"])
        self.search([])                                        # another search that brings no paper
        out = literature_report.report(self.db, self.a, self.pid, HUMAN)
        self.assertEqual((out["written"], out["stale"]), (True, []))
        self.assertEqual((self.stale("statement", written), approvals.get(self.db, made["approval"])["state"]),
                         (0, "approved"))

    def test_decisions_that_return_to_what_was_counted_need_no_new_report(self):
        counts = self.report()
        self.exclude(self.nie)
        self.assertFalse(literature_report.current(self.db, self.a, counts["included"]))
        include(self.db, self.a, self.pid, self.nie)           # he includes it again: the state is what was counted
        self.assertTrue(literature_report.current(self.db, self.a, counts["included"]))
        self.assertFalse(literature_report.report(self.db, self.a, self.pid, HUMAN)["written"])

    def test_a_number_that_changes_two_reports_later_still_reaches_the_statement(self):
        counts = self.report()
        written = self.prints(counts["included"])["statement"]
        self.search([])
        self.report()                                          # the same number: the statement stays
        self.assertEqual(self.stale("statement", written), 0)
        self.exclude(self.nie)
        out = literature_report.report(self.db, self.a, self.pid, HUMAN)
        self.assertEqual((out["stale"], self.stale("statement", written)), ([("statement", written)], 1))


class TheAgents(Counted):
    def test_the_internal_reviewer_and_the_responder_are_shown_a_count_as_a_count(self):
        counts = self.report()
        self.prints(counts["included"])
        made = self.build()
        shown = manuscript_reviewer.shown(self.db, self.a, made["build"], "statistician")
        self.assertEqual(json.loads(shown["records"]), [{
            "key": "n1", "kind": "count", "record": counts["included"], "value": "2",
            "what": "the papers included in the review ltsf-linear-baselines"}])

    def test_a_kind_the_reviewer_does_not_know_is_not_read_as_a_citation(self):
        with self.assertRaises(ValueError) as raised:
            build_content.record_shown(self.db, self.a, "x1", "rumour", "rec_1", None, None)
        self.assertIn("'rumour' is not a kind of record", str(raised.exception))

    def test_the_writer_is_given_a_count_under_a_key_with_its_words(self):
        counts = self.report()
        found = writer.records(self.db, self.a, self.paper, counts=(counts["included"], counts["papers"]))
        self.assertEqual(found, {
            "n1": {"kind": "count", "record": counts["included"], "field": None,
                   "about": "the papers included in the review ltsf-linear-baselines"},
            "n2": {"kind": "count", "record": counts["papers"], "field": None,
                   "about": "the distinct papers of the review ltsf-linear-baselines"}})
        self.prints(counts["papers"], r"The searches found \res{n7} papers.", "n7")
        again = writer.records(self.db, self.a, self.paper, counts=(counts["papers"],))
        self.assertEqual(list(again), ["n7"])                  # a count a statement binds keeps its key

    def test_the_writer_is_given_no_count_that_is_not_current(self):
        counts = self.report()
        self.search([])
        for wanted, said in ((counts["included"], OUT_OF_DATE), ("rct_nothing", "is not a count of this project")):
            with self.assertRaises(writer.WriterError) as raised:
                writer.records(self.db, self.a, self.paper, counts=(wanted,))
            self.assertIn("the writer cannot be given these records", str(raised.exception))
            self.assertIn(said, str(raised.exception))


if __name__ == "__main__":
    unittest.main()
