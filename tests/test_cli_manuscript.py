"""The manuscript from the command line: outline, statements, the writer with scripted answers, build and verify.

A rehearsal of the whole path with placeholder content and a stand-in for the model: nothing
here asks a real model. The numbers are made up.
"""
import json
import os
import unittest
from pathlib import Path
from unittest import mock

from _util import HUMAN, no_real_provider, temp_home
from click.testing import CliRunner
from test_manuscript import OUTLINE, a_metric

from auditpapers import approvals, store
from auditpapers.cli import main
from auditpapers.db import connect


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
        self.metric = a_metric(self.db, self.project)
        self.runner = CliRunner()
        no_real_provider(self)

    def run_ok(self, *words):
        done = self.runner.invoke(main, ["manuscript", *words])
        self.assertEqual(done.exit_code, 0, done.output)
        return done.output

    def run_refused(self, *words):
        done = self.runner.invoke(main, ["manuscript", *words])
        self.assertNotEqual(done.exit_code, 0, done.output)
        return done.output

    def test_the_whole_path_from_the_command_line(self):
        on = ["--project", "alpha", "--manuscript", "article"]
        self.run_ok("create", "--project", "alpha", "article")
        outline = self.home / "outline.json"
        outline.write_text(json.dumps(OUTLINE), encoding="utf-8")
        said = self.run_ok("outline", *on, str(outline))
        approval = said.split("gate 1 request: ")[1].split()[0]
        self.assertIn("no outline is approved yet", self.run_ok("show", *on))
        # Sweep S-059: the request the owner is told to approve showed three hashes and nothing of the outline.
        seen = self.runner.invoke(main, ["inbox", "show", approval])
        self.assertEqual(seen.exit_code, 0, seen.output)
        self.assertIn(f"outline    version 1, {len(OUTLINE['sections'])} section(s)", seen.output)
        self.assertIn("  results  [results]  Results", seen.output)
        self.assertIn("approved outline", self.run_refused("state", *on, "--section", "results", "A sentence."))
        approvals.decide(self.db, approval, verdict="approved", prov=HUMAN, review_seconds=1.0)
        self.assertIn("3. results [results] Results", self.run_ok("show", *on))

        self.run_ok("state", *on, "--section", "introduction", "Why it matters is the owner's to say.")
        self.assertIn("has no binding", self.run_refused("state", *on, "--section", "results", r"It is \res{m1}."))
        self.assertIn("is not key=kind:record",
                      self.run_refused("state", *on, "--section", "results", "--bind", "m1", r"It is \res{m1}."))
        answers = self.home / "answers.json"
        answers.write_text(json.dumps([{"statements": [{"text": r"The model reaches an error of \res{m1}.",
                                                        "bindings": ["m1"]}], "missing": []}]), encoding="utf-8")
        said = self.run_ok("write", *on, "--section", "results", "--metric", self.metric, "--provider", "answers",
                           "--answers", str(answers))
        self.assertIn("recorded 1 statement(s) in the name of agent:writer", said)
        shown = self.run_ok("show", *on)
        self.assertIn("agent:writer", shown)
        self.assertIn(f"m1 -> metric {self.metric}", shown)

        self.assertIn("nothing keeps the manuscript from being built", self.run_ok("check", *on))
        keep_out = self.home / "keep-out.txt"
        keep_out.write_text("# terms the text must not hold\nreaches\n", encoding="utf-8")
        listed = self.runner.invoke(main, ["article", "keep-out", "--project", "alpha", str(keep_out)])
        self.assertEqual(listed.exit_code, 0, listed.output)
        self.assertIn("M005", self.run_refused("check", *on))
        keep_out.write_text("# nothing is to be kept out\n", encoding="utf-8")
        self.runner.invoke(main, ["article", "keep-out", "--project", "alpha", str(keep_out)])
        built = self.run_ok("build", *on)
        build = built.split("build ")[1].split(":")[0]
        self.assertTrue((self.home / "manuscripts").is_dir())
        self.assertIn(f"the build {build} holds", self.run_ok("verify", "--project", "alpha", build))
        asked = self.db.one("SELECT id FROM approval WHERE subject_id = ?", (build,))["id"]
        seen = self.runner.invoke(main, ["inbox", "show", asked])
        self.assertEqual(seen.exit_code, 0, seen.output)
        self.assertIn("main.tex", seen.output)
        self.assertIn("the build holds", seen.output)
        tex = next((self.home / "manuscripts").rglob("main.tex"))
        kept = tex.read_bytes()
        tex.write_bytes(kept + b"% edited by hand\n")
        self.assertIn("PROBLEM  the text", self.runner.invoke(main, ["inbox", "show", asked]).output)
        tex.write_bytes(kept)

        statement = self.db.one("SELECT id FROM statement WHERE actor = 'agent:writer'")["id"]
        self.assertIn(f"withdrawn: {statement}", self.run_ok("withdraw", *on, "--reason", "said elsewhere", statement))
        self.assertNotIn(statement, self.run_ok("show", *on))

    def test_an_answers_file_without_the_stand_in_provider_is_refused_and_no_model_is_built(self):
        """Sweep S-003: `--answers FILE` with the default provider started a real writer and never read the file."""
        self.run_ok("create", "--project", "alpha", "article")
        answers = self.home / "answers.json"
        answers.write_text("[]", encoding="utf-8")
        with mock.patch("auditpapers.cli.ClaudeCodeProvider", side_effect=AssertionError("a real writer was built")), \
                mock.patch("auditpapers.cli.CodexProvider", side_effect=AssertionError("a real writer was built")):
            said = self.run_refused("write", "--project", "alpha", "--manuscript", "article", "--section", "results",
                                    "--answers", str(answers))
        self.assertIn("--answers goes with --provider answers", said)

    def test_the_writer_needs_its_answers_file_when_it_is_a_stand_in(self):
        self.run_ok("create", "--project", "alpha", "article")
        said = self.run_refused("write", "--project", "alpha", "--manuscript", "article", "--section", "results",
                                "--provider", "answers")
        self.assertIn("--provider answers needs --answers FILE", said)


if __name__ == "__main__":
    unittest.main()
