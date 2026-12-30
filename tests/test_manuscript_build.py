"""The build of a manuscript (ADR-060): the LaTeX text made from the records, checked, hashed and sent to gate 4.

The values are filled in by code; the statement of the use of AI comes from who wrote each
wording; a build fails on any finding of the manuscript check; a build that holds a statement
that goes stale goes stale with it, and its approval is cancelled. The numbers are made up.
"""
import json
import re
import sqlite3
import unittest
from pathlib import Path
from unittest import mock

from _util import HUMAN, agent, temp_home, tool
from test_manuscript import WRITER, World, a_claim, a_test, approve

from auditpapers import (
    approvals,
    invalidation,
    keepout,
    manuscript,
    manuscript_build,
    manuscript_lint,
)
from auditpapers.manuscript_build import BuildError
from auditpapers.manuscript_text import Unprintable, format_value


class Values(unittest.TestCase):
    def test_each_value_is_written_with_the_places_it_keeps(self):
        for value, field, printed in (
                (0.38123, "metric", "0.381"), (12.3456, "metric", "12.346"), (0.0123456, "metric", "0.0123"),
                (0.00012345, "metric", "0.000123"), (1.5e-5, "metric", r"1.50\times 10^{-5}"),
                (2e6, "metric", r"2.00\times 10^{6}"), (-0.0123, "mean_difference", "-0.0123"), (0, "metric", "0"),
                (0.0123, "p_value", "0.012"), (0.0004, "adjusted_p_value", r"4.0\times 10^{-4}"),
                (1.0, "p_value", "1.000"), (2.5, "statistic", "2.50"), (50.0, "n", "50"), (0.05, "alpha", "0.05")):
            with self.subTest(value=value, field=field):
                self.assertEqual(format_value(value, field), printed)

    def test_an_alpha_below_the_fixed_range_is_written_in_scientific_notation(self):
        """Final review R-0712: an alpha of 0.00005 was written '5e-05', which LaTeX prints as a formula in letters."""
        self.assertEqual(format_value(0.00005, "alpha"), r"5.0\times 10^{-5}")
        self.assertEqual(format_value(0.0001, "alpha"), "0.0001")

    def test_a_value_that_cannot_be_printed_truthfully_is_refused(self):
        for value, field in ((float("nan"), "metric"), (float("inf"), "metric"), (True, "metric"), ("0.3", "metric"),
                             (0.0, "p_value"), (1.5, "p_value"), (50.5, "n"), (-1, "n")):
            with self.subTest(value=value, field=field), self.assertRaises(Unprintable):
                format_value(value, field)


class TheStatementOfTheUseOfAI(unittest.TestCase):
    SECTIONS = ({"key": "methods", "title": "Methods"}, {"key": "results", "title": "Results"},
                {"key": "discussion", "title": "Discussion"})

    def test_it_says_who_drafted_and_who_reworded_each_section_and_holds_no_digit(self):
        said = manuscript_build.ai_statement(self.SECTIONS, {
            "methods": [["agent:writer"], ["agent:writer", "human:owner"]],
            "results": [["agent:writer", "agent:writer"], ["human:owner"]],
            "discussion": [["human:owner"]]})
        self.assertIn(r"\texttt{agent:writer}", said)
        self.assertIn("In the section Methods, every statement was first drafted by an agent, and the authors reworded some of "
                      "them.", said)
        self.assertIn("In the section Results, some statements were first drafted by an agent, and the authors kept the agent's "
                      "wording.", said)
        self.assertIn("The authors wrote the section Discussion without an agent.", said)
        self.assertIsNone(re.search(r"\d", said))

    def test_a_text_no_agent_touched_says_so(self):
        said = manuscript_build.ai_statement(self.SECTIONS, {"results": [["human:owner", "human:owner"]]})
        self.assertTrue(said.startswith("No AI tool drafted or revised any statement"))

    def test_text_from_a_name_is_escaped(self):
        self.assertEqual(manuscript_build.escape("a_b & c% {d} ~ ^ \\"),
                         r"a\_b \& c\% \{d\} \textasciitilde{} \textasciicircum{} \textbackslash{}")


class Built(World):
    def setUp(self):
        super().setUp()
        self._home = temp_home()
        self.addCleanup(self._home.cleanup)
        self.home = Path(self._home.name)

    def draft(self):
        """A small manuscript: a metric, a test, a judged claim and a verified citation."""
        test = a_test(self.db, self.alpha)
        claim = a_claim(self.db, self.alpha)
        link = self.citation()
        self.state(r"We compare the model with a baseline that repeats the last value \citep{zeng2023}.",
                   [self.bound("zeng2023", link, "citation")], prov=WRITER, section="methods")
        self.state(r"The model reaches an error of \res{m1}.", [self.bound()], prov=WRITER)
        self.state(r"The difference is significant ($p = \res{p1}$).",
                   [self.bound("p1", test, "analysis", "adjusted_p_value"), self.bound("c1", claim, "claim")])
        self.state("Why this matters is the owner's to say.", section="introduction")
        return {"test": test, "claim": claim, "link": link}

    def build(self, **more):
        return manuscript_build.build(self.db, self.alpha, self.paper, self.home, HUMAN, **more)

    def test_the_text_is_made_from_the_records_and_holds_no_number_code_did_not_write(self):
        self.draft()
        found = self.build()
        tex = found["tex"].read_text(encoding="utf-8")
        body = tex[tex.index(r"\begin{document}"):]
        self.assertIn(r"The model reaches an error of \res{m1}.", body)
        self.assertIn(r"\expandafter\def\csname res@m1\endcsname{\ensuremath{0.380}}", tex)
        self.assertIn(r"\expandafter\def\csname res@p1\endcsname{\ensuremath{0.030}}", tex)
        self.assertEqual(re.findall(r"^\\expandafter\\def\\csname res@([^\\]+)\\endcsname", tex, re.MULTILINE),
                         ["m1", "p1"])
        self.assertLess(body.index(r"\aiuse{"), body.index(r"\section{"))
        # Sweep S-102: a statement may hold \ref (it is on the closed list), and no section had a label.
        self.assertEqual(body.count(r"\label{sec:"), body.count(r"\section{"))
        self.assertIn(r"\label{sec:results}", body)
        self.assertEqual([title for title in re.findall(r"\\section\{([^}]*)\}", body)],
                         ["Introduction", "Methods", "Results", "Discussion"])
        self.assertEqual(manuscript_lint.lint(tex, results={"m1", "p1"}, citations={"zeng2023"}), [])
        self.assertIsNone(re.search(r"(?<![A-Za-z0-9_@{])\d", body.replace(r"\begin{document}", "")))
        bib = found["bib"].read_text(encoding="utf-8")
        self.assertTrue(bib.startswith("@article{zeng2023,"))
        self.assertIn("doi = {10.1609/aaai.v37i9.26317}", bib)
        self.assertIn(r"\bibliography{references}", body)

    def test_the_text_asks_for_fonts_a_reader_can_copy_and_search(self):
        """Seen when a build was first compiled (2026-12-20): with the T1 encoding alone the fonts of the PDF were
        bitmaps, and text copied from it lost its ligatures ("first" came out as "rst")."""
        self.draft()
        tex = self.build()["tex"].read_text(encoding="utf-8")
        preamble = tex[:tex.index(r"\begin{document}")].splitlines()
        self.assertIn(r"\usepackage{lmodern}", preamble)
        self.assertLess(preamble.index(r"\usepackage[T1]{fontenc}"), preamble.index(r"\usepackage{lmodern}"))

    def test_the_build_is_recorded_with_what_it_printed_and_what_it_rests_on(self):
        self.draft()
        found = self.build()
        row = self.db.one("SELECT * FROM manuscript_build WHERE id = ?", (found["build"],))
        self.assertEqual((row["actor"], row["stale"], row["tex_uri"]),
                         ("tool:manuscript", 0, f"manuscripts/{self.paper}/{found['build']}/main.tex"))
        self.assertEqual(row["tex_sha256"], found["tex_sha256"])
        printed = {r["key"]: r["printed"] for r in self.db.query(
            "SELECT b.key, p.printed FROM manuscript_build_binding p JOIN binding b ON b.id = p.binding_id "
            "WHERE p.build_id = ?", (found["build"],))}
        self.assertEqual(printed, {"zeng2023": None, "m1": "0.380", "p1": "0.030", "c1": None})
        made_from = json.loads(row["made_from_json"])
        self.assertEqual([item["wordings"] for item in made_from["statements"]],
                         [["human:owner"], ["agent:writer"], ["agent:writer"], ["human:owner"]])
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM dependency WHERE dependent_id = ?",
                                     (found["build"],))["n"], 4)
        request = approvals.get(self.db, found["approval"])
        self.assertEqual((request["gate"], request["subject_type"], request["subject_id"], request["state"],
                          request["requested_by"], request["bundle"]["code"]),
                         (4, "manuscript_build", found["build"], "waiting", "tool:manuscript", row["tex_sha256"]))
        self.assertEqual(manuscript_build.verify(self.db, self.alpha, found["build"], self.home), [])

    def test_the_same_records_give_the_same_text(self):
        self.draft()
        first, second = self.build(), self.build()
        self.assertNotEqual(first["build"], second["build"])
        self.assertEqual(first["tex_sha256"], second["tex_sha256"])

    def test_a_correction_makes_the_build_stale_and_cancels_its_approval(self):
        self.draft()
        found = self.build()
        approve(self.db, found["approval"])
        invalidation.correct_metric(self.db, self.alpha, self.metric, 0.40, "recomputed", tool())
        row = self.db.one("SELECT stale, stale_reason FROM manuscript_build WHERE id = ?", (found["build"],))
        self.assertEqual(row["stale"], 1)
        self.assertEqual(approvals.get(self.db, found["approval"])["state"], "cancelled")
        problems = manuscript_build.verify(self.db, self.alpha, found["build"], self.home)
        self.assertTrue(any("the build is stale" in problem for problem in problems))
        with self.assertRaises(BuildError) as raised:
            self.build()
        self.assertIn("is stale", str(raised.exception))
        stale = manuscript.to_revise(self.db, self.alpha, self.paper)[0]
        new = self.db.one("SELECT id FROM metric WHERE supersedes_id = ?", (self.metric,))["id"]
        self.state(r"The model reaches an error of \res{m1}.", [self.bound(record=new)], prov=WRITER,
                   supersedes=stale["statement"])
        again = self.build()
        self.assertIn(r"{\ensuremath{0.400}}", again["tex"].read_text(encoding="utf-8"))

    def test_a_changed_file_is_found(self):
        self.draft()
        found = self.build()
        found["tex"].write_text(found["tex"].read_text(encoding="utf-8").replace("0.380", "0.300"), encoding="utf-8")
        self.assertEqual(manuscript_build.verify(self.db, self.alpha, found["build"], self.home),
                         [f"the text manuscripts/{self.paper}/{found['build']}/main.tex changed after the build"])

    def test_the_files_and_the_record_are_checked_apart_and_verify_says_both(self):
        """Final review R-0818: the release and the checklist each picked lines of ``verify`` by
        their words, so a stale reason holding the word "missing" counted as a missing file."""
        self.draft()
        found = self.build()
        invalidation.correct_metric(self.db, self.alpha, self.metric, 0.40, "a seed was missing", tool())
        row = self.db.one("SELECT * FROM manuscript_build WHERE id = ?", (found["build"],))
        self.assertEqual(manuscript_build.file_problems(row, self.home), [])
        record = manuscript_build.record_problems(self.db, self.alpha, row)
        self.assertTrue(record and all(line.startswith("statement ") for line in record), record)
        self.assertEqual(manuscript_build.verify(self.db, self.alpha, found["build"], self.home),
                         [f"the build is stale: {row['stale_reason']}"] + record)
        found["bib"].unlink()
        self.assertEqual(manuscript_build.file_problems(row, self.home),
                         [f"the bibliography {row['bib_uri']} is missing"])

    def test_nothing_is_written_when_the_manuscript_has_a_problem(self):
        empty = manuscript.create(self.db, self.alpha, "empty", HUMAN)
        with self.assertRaises(BuildError) as raised:
            manuscript_build.build(self.db, self.alpha, empty, self.home, HUMAN)
        self.assertIn("no outline of the manuscript is approved", str(raised.exception))
        self.draft()
        listed = Path(self.home) / "keep-out.txt"
        listed.write_text("baseline\n", encoding="utf-8")
        keepout.record(self.db, self.alpha, listed, self.home, HUMAN)
        with self.assertRaisesRegex(BuildError, "M005"):
            self.build()
        self.assertFalse((self.home / "manuscripts").exists())
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM manuscript_build")["n"], 0)

    def test_a_term_kept_out_that_ends_a_section_title_stops_the_build(self):
        """Review of the sweep's fixes, R-07: the label written after a title joined the title's last word
        to the label in the reading the check makes, and a title is checked nowhere else."""
        sections = [{"key": "intro", "title": "Results at Acme"}]
        tex = manuscript_build.document(sections, [], {}, "none", False, "heading")
        self.assertIn("\\section{Results at Acme}\n\\label{sec:intro}", tex)
        found = manuscript_lint.lint(tex, keep_out=("Acme",), require_ai_statement=True)
        self.assertEqual([finding.rule for finding in found], ["M005"])

    def test_a_term_kept_out_that_only_the_reference_list_holds_stops_the_build(self):
        """Sweep S-101: the check read main.tex only; the title of a cited paper went out in references.bib."""
        self.draft()
        listed = Path(self.home) / "keep-out.txt"
        listed.write_text("2205.13504v3\n", encoding="utf-8")            # in the title of the cited paper only
        keepout.record(self.db, self.alpha, listed, self.home, HUMAN)
        with self.assertRaises(BuildError) as raised:
            self.build()
        self.assertIn("the reference list holds a term of the keep-out list in the entry of zeng2023",
                      str(raised.exception))
        self.assertNotIn("2205.13504v3", str(raised.exception))
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM manuscript_build")["n"], 0)

    def test_the_build_fails_on_any_finding_of_the_manuscript_check_on_the_whole_text(self):
        self.draft()
        with mock.patch.object(manuscript_build, "ai_statement", return_value="Drafted on 12 May."), \
                self.assertRaises(BuildError) as raised:
            self.build()
        self.assertIn("M001", str(raised.exception))
        with mock.patch.object(manuscript_build, "ai_statement", return_value=" "), \
                self.assertRaises(BuildError) as raised:
            self.build()
        self.assertIn("M004", str(raised.exception))
        self.assertFalse((self.home / "manuscripts").exists())
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM manuscript_build")["n"], 0)

    def test_nothing_is_left_behind_when_recording_fails(self):
        self.draft()
        with mock.patch.object(approvals, "request", side_effect=RuntimeError("the disk is full")), \
                self.assertRaises(RuntimeError):
            self.build()
        self.assertEqual(list((self.home / "manuscripts" / self.paper).iterdir()), [])
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM manuscript_build")["n"], 0)

    def test_nothing_is_left_behind_when_the_commit_fails(self):
        """Final review R-0717: a build whose commit failed left its folder and files with no row that names them."""

        class CommitFails:
            """The connection, except that COMMIT fails as it does when a reader holds the file too long."""

            def __init__(self, conn):
                self.conn = conn

            def execute(self, sql, *args):
                if sql == "COMMIT":
                    raise sqlite3.OperationalError("database is locked")
                return self.conn.execute(sql, *args)

            def __getattr__(self, name):
                return getattr(self.conn, name)

        self.draft()
        with mock.patch.object(self.db, "_conn", CommitFails(self.db._conn)), \
                self.assertRaises(sqlite3.OperationalError):
            self.build()
        self.assertEqual(list((self.home / "manuscripts" / self.paper).iterdir()), [])
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM manuscript_build")["n"], 0)

    def test_a_test_whose_p_value_is_zero_is_not_printed(self):
        zero = a_test(self.db, self.alpha, result={"p_value": 0.0, "alpha": 0.05, "result": {"statistic": 40.0}})
        with self.assertRaises(manuscript.ManuscriptError) as raised:
            self.state(r"It is significant ($p = \res{p0}$).", [self.bound("p0", zero, "analysis", "p_value")])
        self.assertIn("print the statistic", str(raised.exception))
        self.state(r"Its statistic is \res{s0}.", [self.bound("s0", zero, "analysis", "statistic")])
        self.assertIn(r"{\ensuremath{40.00}}", self.build()["tex"].read_text(encoding="utf-8"))

    def test_a_value_the_build_cannot_print_is_a_refusal_that_names_the_statement_and_the_key(self):
        """Final review R-0093: the rule of what can be printed moved to manuscript_text, and a value it
        refuses while the build prints it must still end the build as a BuildError, not a bare ValueError."""
        self.draft()
        with mock.patch.object(manuscript_build, "format_value", side_effect=Unprintable("it is not finite")), \
                self.assertRaises(BuildError) as raised:
            self.build()
        self.assertRegex(str(raised.exception), r"^the manuscript was not built: \S+, '\w+': it is not finite$")
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM manuscript_build")["n"], 0)

    def test_an_agent_does_not_ask_for_a_build(self):
        self.draft()
        with self.assertRaises(BuildError):
            manuscript_build.build(self.db, self.alpha, self.paper, self.home, agent("agent:writer"))

    def test_a_section_title_with_a_number_is_refused_with_the_outline(self):
        body = {"sections": [{"key": "results", "title": "Results 2", "role": "results", "says": "x"}], "open": []}
        with self.assertRaises(manuscript.ManuscriptError) as raised:
            manuscript.record_outline(self.db, self.alpha, self.paper, body, HUMAN)
        self.assertIn("M001", str(raised.exception))


class TheBuildTables(World):
    def test_a_build_and_what_it_printed_cannot_be_changed_or_removed(self):
        home = temp_home()
        self.addCleanup(home.cleanup)
        self.state(r"It reaches \res{m1}.", [self.bound()])
        found = manuscript_build.build(self.db, self.alpha, self.paper, home.name, HUMAN)
        printed = self.db.one("SELECT id FROM manuscript_build_binding WHERE build_id = ?", (found["build"],))["id"]
        import sqlite3
        for sql, row in (("UPDATE manuscript_build SET tex_sha256 = 'x' WHERE id = ?", found["build"]),
                         ("UPDATE manuscript_build SET stale = 0 WHERE id = ?", found["build"]),
                         ("DELETE FROM manuscript_build WHERE id = ?", found["build"]),
                         ("UPDATE manuscript_build_binding SET printed = '0.1' WHERE id = ?", printed),
                         ("DELETE FROM manuscript_build_binding WHERE id = ?", printed)):
            with self.subTest(sql=sql), self.assertRaises(sqlite3.DatabaseError):
                self.db.execute(sql, (row,))
        self.db.execute("UPDATE manuscript_build SET stale = 1, stale_reason = 'x' WHERE id = ?", (found["build"],))
        with self.assertRaises(sqlite3.DatabaseError):
            self.db.execute("UPDATE manuscript_build SET stale = 0, stale_reason = NULL WHERE id = ?",
                            (found["build"],))
        row = dict(self.db.one("SELECT * FROM manuscript_build WHERE id = ?", (found["build"],)))
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute(f"INSERT INTO manuscript_build ({', '.join(row)}) VALUES ({', '.join('?' for _ in row)})",
                            [{"id": "bld_x", "actor": "agent:writer"}.get(k, v) for k, v in row.items()])


if __name__ == "__main__":
    unittest.main()
