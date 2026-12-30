"""The product of a survey on the command line: `literature conclude`, `literature report`,
`literature submit --part conclusions`, what the inbox shows, and a count in a manuscript.

No real provider is reachable here: the base class replaces the two adapters of the command line
by one that fails the test if it is ever built. The papers and statements are made up.
"""

import json

from _util import HUMAN
from click.testing import CliRunner
from test_cli_literature_gate import ONE, CommandLine
from test_manuscript import OUTLINE
from test_synthesis import NIE_MSE, ZENG_MSE, build, provider, statement

from auditpapers import approvals, literature_report, manuscript, manuscript_build, synthesis
from auditpapers import literature as lit
from auditpapers import review_conclusions as conclusions
from auditpapers.cli import main

OTHER = "Nie2022 reports an MSE of 0.370 on\x1b[31m ETTh1."


class Product(CommandLine):
    """A review with two included papers and a synthesis of two statements; the first is judged."""

    def setUp(self):
        super().setUp()
        self.pid, self.zeng, self.nie = build(self.file_db, self.project, self.signed)
        out = synthesis.synthesize(self.file_db, self.project, self.pid, run_ref="run_test", home=self.home, providers=[
            provider({"statements": [statement(ONE, ZENG_MSE), statement(OTHER, NIE_MSE)]})])
        self.first, self.second = (row["claim_id"] for row in out["recorded"])
        (self.link,) = self.links(self.first)
        (self.waiting,) = self.links(self.second)
        synthesis.judge(self.file_db, self.project, self.link, supports=True, prov=HUMAN)
        self.name = self.signed.body["id"]

    def links(self, claim):
        return [row["claim_passage_id"] for row in lit.citation_status(self.file_db, project_id=self.project,
                                                                       claim_id=claim)]

    def ok(self, *words, typed=None):
        done = CliRunner().invoke(main, list(words), env=self.env, input=typed)
        self.assertEqual(done.exit_code, 0, done.output)
        return done.output

    def refused(self, *words, typed=None):
        done = CliRunner().invoke(main, list(words), env=self.env, input=typed)
        self.assertNotEqual(done.exit_code, 0, done.output)
        return done.output

    def lit(self, *words):
        return ("literature", *words, "--dir", str(self.dir))

    def grade(self, claim):
        return self.file_db.one("SELECT assessment FROM claim WHERE id = ?", (claim,))["assessment"]

    def a_manuscript(self):
        paper = manuscript.create(self.file_db, self.project, "article", HUMAN)
        approvals.decide(self.file_db, manuscript.record_outline(self.file_db, self.project, paper, OUTLINE,
                                                                 HUMAN)["approval"],
                         verdict="approved", prov=HUMAN, review_seconds=None)
        return paper

    def stale(self, statement_id):
        return self.file_db.one("SELECT stale FROM statement WHERE id = ?", (statement_id,))["stale"]


class Conclude(Product):
    def test_it_grades_says_why_a_statement_has_no_grade_and_a_second_run_changes_nothing(self):
        said = self.ok(*self.lit("conclude"))
        self.assertIn(f"supported {self.first}  (was no grade)", said)
        self.assertIn(f"no grade  {self.second}", said)
        self.assertIn(f"    no grade: the citation {self.waiting} waits for the owner's judgment", said)
        self.assertIn("1 of 2 statement(s) hold a grade; 1 changed in this run", said)
        self.assertIn("on?[31m ETTh1.", said)
        self.assertNotIn("\x1b", said)
        self.assertEqual((self.grade(self.first), self.grade(self.second)), ("supported", "proposed"))
        again = self.ok(*self.lit("conclude"))
        self.assertIn(f"supported {self.first}\n", again)
        self.assertIn("1 of 2 statement(s) hold a grade; 0 changed in this run", again)

    def test_the_claims_listing_shows_the_stored_grade(self):
        self.assertIn("grade: no grade", self.ok(*self.lit("claims")))
        self.ok(*self.lit("conclude"))
        said = self.ok(*self.lit("claims"))
        self.assertIn("citations usable]  grade: supported", said)
        self.assertIn("citations usable]  grade: no grade", said)

    def test_a_name_that_is_not_a_person_s_grades_nothing(self):
        done = CliRunner().invoke(main, list(self.lit("conclude")), env={**self.env, "AUDITPAPERS_HUMAN": "agent:x"})
        self.assertNotEqual(done.exit_code, 0)
        self.assertIn("AUDITPAPERS_HUMAN holds 'agent:x'", done.output)
        self.assertEqual(self.grade(self.first), "proposed")

    def written_on_the_grade(self):
        self.ok(*self.lit("conclude"))
        paper = self.a_manuscript()
        return manuscript.add_statement(self.file_db, self.project, paper, "results", "Linear models hold up.",
                                        [{"key": "c1", "kind": "claim", "record": self.first}], HUMAN)["statement"]

    def test_a_grade_that_would_change_lists_what_goes_stale_and_writes_nothing_without_his_yes(self):
        written = self.written_on_the_grade()
        lit.screen(self.file_db, project_id=self.project, protocol_id=self.pid, paper_id=self.zeng,
                   stage="title_abstract", verdict="exclude", criterion="E1", prov=HUMAN)
        for typed in ("n\n", None):
            said = self.refused(*self.lit("conclude"), typed=typed)
            self.assertIn("grading again makes these go stale for good", said)
            self.assertIn(f"  statement {written}", said)
            self.assertEqual((self.grade(self.first), self.stale(written)), ("supported", 0))
        said = self.ok(*self.lit("conclude"), typed="y\n")
        self.assertIn(f"no grade  {self.first}  (was supported)", said)
        self.assertIn(f"marked stale: statement {written}", said)
        self.assertNotIn("it was not listed", said)
        self.assertEqual((self.grade(self.first), self.stale(written)), ("proposed", 1))

    def test_yes_on_the_command_line_asks_nothing(self):
        written = self.written_on_the_grade()
        lit.screen(self.file_db, project_id=self.project, protocol_id=self.pid, paper_id=self.zeng,
                   stage="title_abstract", verdict="exclude", criterion="E1", prov=HUMAN)
        said = self.ok(*self.lit("conclude", "--yes"))
        self.assertNotIn("[y/N]", said)
        self.assertEqual(self.stale(written), 1)

    def test_a_refusal_lists_what_was_written_on_the_grade_and_lowers_it(self):
        written = self.written_on_the_grade()
        said = self.refused(*self.lit("judge", self.link, "does-not-support"), typed="n\n")
        self.assertIn(f"  statement {written}", said)
        self.assertEqual((self.grade(self.first), self.stale(written)), ("supported", 0))
        said = self.ok(*self.lit("judge", self.link, "does-not-support"), typed="y\n")
        self.assertIn(f"marked stale: statement {written}", said)
        self.assertEqual((self.grade(self.first), self.stale(written)), ("proposed", 1))


class Report(Product):
    def test_it_records_the_counts_once_and_a_run_with_nothing_changed_writes_nothing(self):
        said = self.ok(*self.lit("report"))
        rows = self.file_db.query("SELECT id, name, value, actor FROM review_count ORDER BY id")
        self.assertTrue(rows)
        self.assertEqual({row["actor"] for row in rows}, {"tool:review-report"})
        report = self.file_db.one("SELECT DISTINCT report FROM review_count")["report"]
        self.assertIn(f"report   {report}  recorded", said)
        for row in rows:
            self.assertIn(f"  {row['id']}  {row['value']:6d}  {row['name']}", said)
        included = next(row for row in rows if row["name"] == "included")
        self.assertEqual(included["value"], 2)
        again = self.ok(*self.lit("report"))
        self.assertIn(f"report   {report}  nothing changed since it was recorded; nothing was written", again)
        self.assertEqual(self.file_db.one("SELECT COUNT(*) AS n FROM review_count")["n"], len(rows))

    def test_a_new_report_says_what_it_marked_stale(self):
        self.ok(*self.lit("report"))
        counts = {row["name"]: row["id"] for row in self.file_db.query("SELECT id, name FROM review_count")}
        paper = self.a_manuscript()
        written = manuscript.add_statement(
            self.file_db, self.project, paper, "results", r"The review included \res{n1} papers.",
            [{"key": "n1", "kind": "count", "record": counts["included"]}], HUMAN)["statement"]
        lit.screen(self.file_db, project_id=self.project, protocol_id=self.pid, paper_id=self.nie,
                   stage="title_abstract", verdict="exclude", criterion="E1", prov=HUMAN)
        said = self.ok(*self.lit("report"))
        self.assertIn(f"marked stale: statement {written}", said)
        self.assertEqual(self.stale(written), 1)

    def test_a_name_that_is_not_a_person_s_records_nothing(self):
        done = CliRunner().invoke(main, list(self.lit("report")), env={**self.env, "AUDITPAPERS_HUMAN": "tool:x"})
        self.assertNotEqual(done.exit_code, 0)
        self.assertIn("AUDITPAPERS_HUMAN holds 'tool:x'", done.output)
        self.assertEqual(self.file_db.one("SELECT COUNT(*) AS n FROM review_count")["n"], 0)


class SubmitTheConclusions(Product):
    def fourth(self):
        return self.file_db.query("SELECT id, gate, action, subject_type, requested_by, state FROM approval "
                                  "WHERE gate = 4 ORDER BY created_at, id")

    def test_what_is_missing_is_listed_then_it_is_asked_shown_and_approved(self):
        said = self.refused(*self.lit("submit", "--part", "conclusions"))
        self.assertIn(f"missing  {self.first} has no grade and the records now give supported: run `literature "
                      "conclude`", said)
        self.assertIn("missing  no report of the review is recorded: run `literature report`", said)
        self.assertIn("2 thing(s) stand between this review and a request for the conclusions of the review; nothing "
                      "was asked", said)
        self.assertEqual(self.fourth(), [])
        self.ok(*self.lit("conclude"))
        self.ok(*self.lit("report"))
        said = self.ok(*self.lit("submit", "--part", "conclusions"))
        (row,) = self.fourth()
        self.assertEqual((row["action"], row["subject_type"], row["requested_by"], row["state"]),
                         ("approve_synthesis", "review_conclusions", "tool:literature", "waiting"))
        self.assertIn(f"asked    {row['id']}  gate 4, the conclusions of the review of {self.name}", said)
        twice = self.ok(*self.lit("submit", "--part", "conclusions"))
        self.assertIn(f"waiting  {row['id']}  gate 4, the conclusions of the review of {self.name}: it already waits",
                      twice)
        shown = self.ok("inbox", "show", row["id"])
        included = self.file_db.one("SELECT id FROM review_count WHERE name = 'included'")["id"]
        report = self.file_db.one("SELECT DISTINCT report FROM review_count")["report"]
        for line in ("gate       4 (conclusions)  action approve_synthesis",
                     f"review     {self.name} version {self.signed.body['version']}",
                     "statements 1 with a grade, of the newest synthesis, as they are recorded now",
                     f"  [supported] {self.first}  (", f"      {ONE}",
                     f"      {self.link}  recorded as: supports  paper Zeng2023  your judgment: supports  usable",
                     "left out   1 statement(s) with no grade: no manuscript can rest on them",
                     f"  {self.second}  Nie2022 reports an MSE of 0.370 on?[31m ETTh1.",
                     f"      the citation {self.waiting} waits for the owner's judgment",
                     f", of the report {report}", f"  {included}       2  included",
                     "this is what the request was made for"):
            self.assertIn(line, shown)
        self.assertNotIn("\x1b", shown)
        self.assertNotIn("claims     ", shown)                 # not read as the gate 4 request of an experiment
        self.assertNotIn("list       ", shown)                 # nor as one of gate 6
        self.ok("inbox", "approve", row["id"])
        (found,) = conclusions.state(self.file_db, self.project)
        self.assertEqual((found["state"], found["current"], found["closed"]), ("approved", True, True))
        once_more = self.ok(*self.lit("submit", "--part", "conclusions"))
        self.assertIn(f"approved {row['id']}  gate 4, the conclusions of the review of {self.name}: it is approved",
                      once_more)
        self.assertEqual(len(self.fourth()), 1)

    def test_a_change_is_said_in_the_inbox_and_the_approval_is_refused(self):
        self.ok(*self.lit("conclude"))
        self.ok(*self.lit("report"))
        self.ok(*self.lit("submit", "--part", "conclusions"))
        (row,) = self.fourth()
        self.ok(*self.lit("judge", self.link, "does-not-support"))
        shown = self.ok("inbox", "show", row["id"])
        self.assertIn("this is NOT what the request was made for. Changed since the request: the statements and their "
                      "grades, the citations (a judgment, a check, or whether a cited paper is on the inclusion "
                      "list). An approval will be refused and the request cancelled", shown)
        self.assertIn("statements 0 with a grade", shown)
        said = self.refused("inbox", "approve", row["id"])
        self.assertIn("the conclusions of the review changed after the request", said)
        self.assertEqual(self.fourth()[0]["state"], "cancelled")

    def test_what_stops_an_approval_is_said_under_a_request_that_waits(self):
        self.ok(*self.lit("conclude"))
        self.ok(*self.lit("report"))
        self.ok(*self.lit("submit", "--part", "conclusions"))
        (row,) = self.fourth()
        lit.record_search(self.file_db, project_id=self.project, protocol=self.signed, registry="openalex",
                          query=self.signed.body["searches"][0]["query"], records=[], prov=HUMAN)
        shown = self.ok("inbox", "show", row["id"])
        self.assertIn("this is NOT what the request was made for. Changed since the request: the counts of the review",
                      shown)

    def test_a_name_that_is_not_a_person_s_asks_nothing(self):
        self.ok(*self.lit("conclude"))
        self.ok(*self.lit("report"))
        done = CliRunner().invoke(main, list(self.lit("submit", "--part", "conclusions")),
                                  env={**self.env, "AUDITPAPERS_HUMAN": "agent:synthesizer"})
        self.assertNotEqual(done.exit_code, 0)
        self.assertIn("AUDITPAPERS_HUMAN holds 'agent:synthesizer'", done.output)
        self.assertEqual(self.fourth(), [])


class ACountInAManuscript(Product):
    ON = ("--project", "ltsf-linear-baselines", "--manuscript", "article")

    def setUp(self):
        super().setUp()
        self.ok(*self.lit("report"))
        self.counts = {row["name"]: row["id"] for row in self.file_db.query("SELECT id, name FROM review_count")}
        self.paper = self.a_manuscript()

    def test_the_owner_binds_a_count_and_the_build_prints_it(self):
        self.ok("manuscript", "state", *self.ON, "--section", "results", "--bind",
                f"n1=count:{self.counts['included']}", r"The review included \res{n1} papers.")
        self.assertIn(f"n1 -> count {self.counts['included']}", self.ok("manuscript", "show", *self.ON))
        made = manuscript_build.build(self.file_db, self.project, self.paper, self.home, HUMAN)
        self.assertIn(r"\csname res@n1\endcsname{\ensuremath{2}}", made["tex"].read_text(encoding="utf-8"))

    def test_the_writer_is_given_a_count_by_key_and_its_statement_is_recorded(self):
        answers = self.home / "answers.json"
        answers.write_text(json.dumps([{"statements": [{"text": r"The review included \res{n1} papers.",
                                                        "bindings": ["n1"]}], "missing": []}]), encoding="utf-8")
        said = self.ok("manuscript", "write", *self.ON, "--section", "results", "--count", self.counts["included"],
                       "--provider", "answers", "--answers", str(answers))
        self.assertIn("recorded 1 statement(s) in the name of agent:writer", said)
        bound = self.file_db.one("SELECT kind, record_id FROM binding")
        self.assertEqual((bound["kind"], bound["record_id"]), ("count", self.counts["included"]))

    def test_a_count_that_is_no_longer_current_is_not_given_to_the_writer(self):
        lit.record_search(self.file_db, project_id=self.project, protocol=self.signed, registry="openalex",
                          query=self.signed.body["searches"][0]["query"], records=[], prov=HUMAN)
        answers = self.home / "answers.json"
        answers.write_text(json.dumps([{"statements": [], "missing": []}]), encoding="utf-8")
        said = self.refused("manuscript", "write", *self.ON, "--section", "results", "--count",
                            self.counts["included"], "--provider", "answers", "--answers", str(answers))
        self.assertIn(literature_report.OUT_OF_DATE, said)
        self.assertEqual(self.file_db.one("SELECT COUNT(*) AS n FROM statement")["n"], 0)
