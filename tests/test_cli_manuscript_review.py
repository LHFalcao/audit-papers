"""The internal review from the command line: a reading by a stand-in judge, the comments, the owner's answers.

A rehearsal with placeholder content: the judges are files of scripted answers, held to a scratch
home, and nothing here asks a real model. The numbers are made up.
"""
import json
import os
import unittest
from pathlib import Path
from unittest import mock

from _util import HUMAN, temp_home
from click.testing import CliRunner
from test_manuscript import OUTLINE, a_metric

from auditpapers import approvals, cli, manuscript, manuscript_build, store
from auditpapers import manuscript_review as review
from auditpapers.cli import main
from auditpapers.db import connect

ON = ["--project", "alpha", "--manuscript", "article"]


class Rehearsal(unittest.TestCase):
    def setUp(self):
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        self.home = Path(self._tmp.name).resolve() / "home"
        self.home.mkdir()
        patch = mock.patch.dict(os.environ, {"AUDITPAPERS_HOME": str(self.home)})
        patch.start()
        self.addCleanup(patch.stop)
        os.environ.pop("AUDITPAPERS_DB_URL", None)
        self.db = connect(f"sqlite:///{(self.home / 'auditpapers.sqlite').as_posix()}")
        self.addCleanup(self.db.close)
        self.project = store.ensure_project(self.db, "alpha", HUMAN)
        self.paper = manuscript.create(self.db, self.project, "article", HUMAN)
        self.approve(manuscript.record_outline(self.db, self.project, self.paper, OUTLINE, HUMAN)["approval"])
        metric = a_metric(self.db, self.project)
        self.statement = manuscript.add_statement(
            self.db, self.project, self.paper, "results", r"The model reaches an error of \res{m1}.",
            [{"key": "m1", "kind": "metric", "record": metric}], HUMAN)["statement"]
        built = manuscript_build.build(self.db, self.project, self.paper, self.home, HUMAN)
        self.build = built["build"]
        self.approve(built["approval"])
        self.runner = CliRunner()

    def approve(self, approval_id):
        approvals.decide(self.db, approval_id, verdict="approved", prov=HUMAN, review_seconds=1.0)

    def run_ok(self, *words):
        done = self.runner.invoke(main, ["manuscript", *words])
        self.assertEqual(done.exit_code, 0, done.output)
        return done.output

    def on_a_terminal(self, *words):
        """Run as on a terminal: click keeps escape sequences there and strips them from a pipe."""
        done = self.runner.invoke(main, ["manuscript", *words], color=True)
        self.assertEqual(done.exit_code, 0, done.output)
        return done.output

    def run_refused(self, *words):
        done = self.runner.invoke(main, ["manuscript", *words])
        self.assertNotEqual(done.exit_code, 0, done.output)
        self.assertNotIn("Traceback", done.output)
        return done.output

    def answers(self, *comments, name="answers.json"):
        path = self.home / name
        path.write_text(json.dumps([{"summary": "Read from the first statement to the last.", "comments": [
            {"severity": "major", "target_kind": kind, "target": target, "comment": "The sentence says more than the record.",
             "resolve_by": "Say only what the record holds.",
             "failure_scenario": "A reader takes the sentence for a result the runs did not give."}
            for kind, target in comments]}]), encoding="utf-8")
        return str(path)

    def read(self, profile, judge="a", *comments):
        return self.run_ok("review", *ON, "--profile", profile, "--provider", "answers", "--answers",
                           self.answers(*comments), "--judge", judge)

    def test_a_reading_its_comments_and_the_owner_s_answers(self):
        said = self.read("statistician", "a", ("statement", self.statement), ("section", "appendix"))
        self.assertIn(f"statistician read the build {self.build}", said)
        self.assertIn("answers-a (family standin-a)", said)
        self.assertIn("1 comment(s)", said)
        self.assertIn("refused: appendix is not a section of this build", said)
        (target,) = [row["id"] for row in self.db.query("SELECT id FROM review_comment")]

        listed = self.run_ok("comments", *ON)
        for shown in (target, "major", f"statement {self.statement}", "The sentence says more than the record.",
                      "to resolve: Say only what the record holds.", "no answer yet", "1 comment(s) wait"):
            self.assertIn(shown, listed)
        self.assertIn("the internal review is not closed", listed)

        self.assertIn("an answer needs a reason", self.run_refused("resolve", "--project", "alpha", target,
                                                                   "--as", "rejected", "--reason", " "))
        said = self.run_ok("resolve", "--project", "alpha", target, "--as", "rejected", "--reason",
                           "The record says exactly this.")
        self.assertIn(f"{target}: rejected by human:owner", said)
        self.assertIn("is not a comment of this project",
                      self.run_refused("resolve", "--project", "alpha", "cmt_nothing", "--as", "fix", "--reason", "x"))
        listed = self.run_ok("comments", *ON)
        self.assertIn("rejected by human:owner: The record says exactly this.", listed)
        self.assertNotIn(target, self.run_ok("comments", *ON, "--open"))
        found = json.loads(self.run_ok("comments", *ON, "--json"))
        self.assertEqual((found["state"]["open"], found["comments"][0]["resolution"]), ([], "rejected"))

    def test_a_judge_s_words_cannot_move_the_terminal_or_write_a_line_of_their_own(self):
        """Final review R-0396: a judge's summary and comment reached the terminal as written, escape and line break."""
        forged = "\x1b[2J\n    no answer yet"
        path = self.home / "forged.json"
        path.write_text(json.dumps([{"summary": f"Read it all.{forged}", "comments": [
            {"severity": "major", "target_kind": "statement", "target": self.statement,
             "comment": f"The sentence says more.{forged}", "resolve_by": f"Say less.{forged}",
             "failure_scenario": f"A reader is misled.{forged}"}]}]), encoding="utf-8")
        said = self.on_a_terminal("review", *ON, "--profile", "statistician", "--provider", "answers",
                                  "--answers", str(path), "--judge", "a")
        self.assertIn("it said: Read it all.?[2J?    no answer yet", said)
        (target,) = [row["id"] for row in self.db.query("SELECT id FROM review_comment")]
        self.run_ok("resolve", "--project", "alpha", target, "--as", "rejected", "--reason", "It holds.")
        listed = self.on_a_terminal("comments", *ON)
        self.assertNotIn("\x1b", said + listed)
        self.assertIn("    The sentence says more.?[2J?    no answer yet", listed)
        self.assertIn("    to resolve: Say less.?[2J?    no answer yet", listed)
        self.assertIn("    misleads when: A reader is misled.?[2J?    no answer yet", listed)
        self.assertNotIn("\n    no answer yet", listed)

    def test_every_required_reading_closes_the_review(self):
        for profile in review.REQUIRED:
            self.read(profile)
        self.assertIn("the internal review is not closed", self.run_ok("comments", *ON))
        self.read("board", "b")
        said = self.run_ok("comments", *ON)
        self.assertIn("the internal review is closed: every required profile read a build", said)
        self.assertIn("standin-a, standin-b", said)

    def test_the_third_family_reads_as_one_named_gemini_model(self):
        from auditpapers.providers.base import Capabilities, FakeProvider

        made = []

        def stand_in(model):
            made.append(model)
            answer = {"summary": "Read from the first statement to the last.", "comments": []}
            return FakeProvider(name="antigravity", model=model, script=[json.dumps(answer)],
                                capabilities=Capabilities(billing="subscription", family="google", auth_context="x"))

        slug = "gemini-4-hydrogen-medium"
        with mock.patch.object(cli, "AntigravityProvider", side_effect=stand_in):
            said = self.run_ok("review", *ON, "--profile", "board", "--provider", "antigravity", "--model", slug)
        self.assertEqual(made, [slug])
        self.assertIn("antigravity (family google)", said)
        row = self.db.one("SELECT provider, model, family FROM manuscript_review")
        self.assertEqual((row["provider"], row["model"], row["family"]), ("antigravity", slug, "google"))

    def test_the_third_family_is_refused_without_a_model_or_with_one_that_is_not_a_single_gemini_model(self):
        base = ("review", *ON, "--profile", "board", "--provider", "antigravity")
        self.assertIn("needs --model", self.run_refused(*base))
        for model in ("default", "claude-sonnet-5-5", "gemini-pro-orchestrator"):
            self.assertIn("single Gemini model", self.run_refused(*base, "--model", model))
        for other in ("claude", "codex"):
            said = self.run_refused("review", *ON, "--profile", "board", "--provider", other, "--model", "gemini-4-x")
            self.assertIn("--model goes with --provider antigravity", said)
        said = self.run_refused("review", *ON, "--profile", "board", "--provider", "answers", "--answers",
                                self.answers(), "--judge", "a", "--model", "gemini-4-x")
        self.assertIn("--model goes with --provider antigravity", said)
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM manuscript_review")["n"], 0)

    def test_a_judge_reads_a_build_once(self):
        self.read("statistician")
        said = self.run_refused("review", *ON, "--profile", "statistician", "--provider", "answers", "--answers",
                                self.answers(), "--judge", "a")
        self.assertIn("already read", said)

    def test_a_stand_in_judge_needs_its_answers_and_its_name(self):
        said = self.run_refused("review", *ON, "--profile", "board", "--provider", "answers")
        self.assertIn("--provider answers needs --answers FILE and --judge NAME", said)
        said = self.run_refused("review", *ON, "--profile", "board", "--provider", "answers", "--answers",
                                self.answers(), "--judge", "Not A Name")
        self.assertIn("--judge", said)
        said = self.run_refused("review", *ON, "--profile", "board", "--provider", "codex", "--judge", "a")
        self.assertIn("--judge names a stand-in", said)

    def test_the_build_read_is_the_newest_unless_one_is_named(self):
        manuscript.add_statement(self.db, self.project, self.paper, "results", "One more sentence.", [], HUMAN)
        newer = manuscript_build.build(self.db, self.project, self.paper, self.home, HUMAN)["build"]
        self.assertIn(newer, self.read("statistician"))
        said = self.run_ok("review", *ON, "--profile", "statistician", "--build", self.build, "--provider", "answers",
                           "--answers", self.answers(), "--judge", "b")
        self.assertIn(self.build, said)
        self.assertIn("is not a build of this manuscript",
                      self.run_refused("review", *ON, "--profile", "board", "--build", "bld_nothing", "--provider",
                                       "answers", "--answers", self.answers(), "--judge", "a"))


if __name__ == "__main__":
    unittest.main()
