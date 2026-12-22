"""Submission from the command line: the keep-out list, the checklist, the bundle, the owner's record.

A rehearsal with placeholder content in a scratch home. The readings of the internal review are
recorded straight through the library, as stand-ins: no command here asks a model.
"""
import datetime
import json
import os
import unittest
from pathlib import Path
from unittest import mock

import yaml
from _util import HUMAN, temp_home
from click.testing import CliRunner
from test_charter import complete
from test_charter_venue import ASKED
from test_manuscript import OUTLINE, a_metric

from auditpapers import approvals, charter, cli, manuscript, signing
from auditpapers import manuscript_review as review
from auditpapers.cli import main
from auditpapers.db import connect

ON = ["--project", "alpha", "--manuscript", "article"]
TODAY = datetime.date.today().isoformat()


class Rehearsal(unittest.TestCase):
    def setUp(self):
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name).resolve()
        self.home = self.root / "home"
        self.home.mkdir()
        patch = mock.patch.dict(os.environ, {"AUDITPAPERS_HOME": str(self.home)})
        patch.start()
        self.addCleanup(patch.stop)
        os.environ.pop("AUDITPAPERS_DB_URL", None)
        for name in ("ClaudeCodeProvider", "CodexProvider", "AntigravityProvider"):          # no test here may reach a real provider
            real = mock.patch.object(cli, name, side_effect=AssertionError(f"a test reached {name}"))
            real.start()
            self.addCleanup(real.stop)
        self.db = connect(f"sqlite:///{(self.home / 'auditpapers.sqlite').as_posix()}")
        self.addCleanup(self.db.close)
        body = complete(id="alpha")
        body["venue"] = {**body["venue"], "page_limit": 9, "requirements": [ASKED]}
        folder = self.root / "charter"
        folder.mkdir()
        (folder / charter.FILE_NAME).write_text(yaml.safe_dump(body), encoding="utf-8")
        self.project = signing.sign(self.db, folder, HUMAN, shown_sha256=charter.load(folder).sha256,
                                    contract="charter")["project_id"]
        self.paper = manuscript.create(self.db, self.project, "article", HUMAN)
        self.approve(manuscript.record_outline(self.db, self.project, self.paper, OUTLINE, HUMAN)["approval"])
        self.metric = a_metric(self.db, self.project)
        self.runner = CliRunner()

    def approve(self, approval_id):
        approvals.decide(self.db, approval_id, verdict="approved", prov=HUMAN, review_seconds=1.0)

    def run_ok(self, *words):
        done = self.runner.invoke(main, list(words))
        self.assertEqual(done.exit_code, 0, done.output)
        return done.output

    def run_refused(self, *words):
        done = self.runner.invoke(main, list(words))
        self.assertNotEqual(done.exit_code, 0, done.output)
        self.assertNotIn("Traceback", done.output)
        return done.output

    def listed(self, *terms):
        path = self.root / "keep-out.txt"
        path.write_text("# what the text must not hold\n" + "".join(f"{term}\n" for term in terms), encoding="utf-8")
        return self.run_ok("article", "keep-out", "--project", "alpha", str(path))

    def state(self, text, *more):
        return self.run_ok("manuscript", "state", *ON, "--section", "results", "--bind", f"m1=metric:{self.metric}",
                           *more, text)

    def built_and_read(self):
        said = self.run_ok("manuscript", "build", *ON)
        build = said.split("build ")[1].split(":")[0]
        self.approve(self.db.one("SELECT id FROM approval WHERE subject_id = ?", (build,))["id"])
        for profile in review.REQUIRED:
            for family in ("standin-a", "standin-b") if profile == review.BOARD else ("standin-a",):
                review.record_round(self.db, self.project, build, profile, provider=f"answers-{family}",
                                    model="scripted", family=family, run_ref="run_rehearsal",
                                    answer={"summary": "Read.", "comments": []})
        return build


class TheKeepOutList(Rehearsal):
    def test_the_owner_records_it_and_every_manuscript_command_reads_it(self):
        said = self.listed("Kestrel", "Blue Lab")
        self.assertRegex(said, r"keep-out list kol_\w+: 2 term\(s\)")
        self.assertNotIn("Kestrel", said)
        self.assertIn("already the list in force", self.listed("Kestrel", "Blue Lab"))
        refused = self.run_refused("manuscript", "state", *ON, "--section", "results", "--bind",
                                   f"m1=metric:{self.metric}", r"On the Kestrel cluster the error is \res{m1}.")
        self.assertIn("M005", refused)
        self.state(r"The model reaches an error of \res{m1}.")
        self.assertIn("nothing keeps the manuscript from being built", self.run_ok("manuscript", "check", *ON))
        self.listed("reaches")
        self.assertIn("M005", self.run_refused("manuscript", "check", *ON))
        self.assertIn("M005", self.run_refused("manuscript", "build", *ON))

    def test_the_commands_take_no_list_of_their_own(self):
        path = self.root / "other.txt"
        path.write_text("reaches\n", encoding="utf-8")
        for command in ("check", "build"):
            with self.subTest(command=command):
                self.assertIn("No such option", self.run_refused("manuscript", command, *ON, "--keep-out", str(path)))

    def test_an_article_with_no_list_is_told_by_check_and_by_build(self):
        self.state(r"The model reaches an error of \res{m1}.")
        for command in ("check", "build"):
            with self.subTest(command=command):
                self.assertIn("no keep-out list on record", self.run_refused("manuscript", command, *ON))

    def test_the_writer_s_statements_are_checked_against_it_too(self):
        self.listed("Kestrel")
        answers = self.root / "answers.json"
        answers.write_text(json.dumps([{"statements": [
            {"text": r"On the Kestrel cluster the error is \res{m1}.", "bindings": ["m1"]}], "missing": []}] * 2),
            encoding="utf-8")
        said = self.run_refused("manuscript", "write", *ON, "--section", "results", "--metric", self.metric,
                                "--provider", "answers", "--answers", str(answers))
        self.assertIn("M005", said)
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM statement")["n"], 0)

    def test_a_file_that_cannot_be_read_is_refused_in_a_sentence(self):
        self.assertIn("does not exist", self.run_refused("article", "keep-out", "--project", "alpha",
                                                         str(self.root / "nothing.txt")))


class FromTheChecklistToTheRecord(Rehearsal):
    def setUp(self):
        super().setUp()
        self.listed("Kestrel")
        self.state(r"The model reaches an error of \res{m1}.")

    def test_the_whole_path(self):
        said = self.run_refused("article", "checklist", *ON)
        self.assertRegex(said, r"failed +build +the manuscript has no build")
        build = self.built_and_read()
        said = self.run_ok("article", "checklist", *ON)
        self.assertRegex(said, rf"passed +build +the newest build is {build}")
        self.assertRegex(said, r"the owner's judgment +ai_policy")
        self.assertIn("0 failed, 7 passed, 5 yours to judge", said)
        found = json.loads(self.run_ok("article", "checklist", *ON, "--json"))
        self.assertEqual((found["build"], found["failed"]), (build, []))

        said = self.run_ok("article", "bundle", *ON)
        bundle = self.db.one("SELECT id, uri, sha256 FROM artifact WHERE kind = 'package'")
        self.assertIn(f"bundle {bundle['id']} of the build {build}", said)
        self.assertIn(str(self.home / bundle["uri"]), said)
        self.assertIn("5 item(s) of the checklist are yours to judge", said)
        self.assertIn(f"auditpapers article submitted --project alpha --bundle {bundle['id']} --on", said)
        self.assertIn("already exported", self.run_ok("article", "bundle", *ON))
        status = self.run_ok("article", "status", "--project", "alpha")
        self.assertRegex(status, r"phase 10 submission +open +the bundle")

        self.assertIn("YYYY-MM-DD", self.run_refused("article", "submitted", "--project", "alpha", "--bundle",
                                                     bundle["id"], "--on", "today"))
        said = self.run_ok("article", "submitted", "--project", "alpha", "--bundle", bundle["id"], "--on", TODAY,
                           "--reference", "paper 1234")
        self.assertRegex(said, rf"submission vsb_\w+: the build {build} was submitted to .+ on {TODAY}")
        self.assertIn("by human:owner", said)
        self.assertIn("already recorded as submitted",
                      self.run_refused("article", "submitted", "--project", "alpha", "--bundle", bundle["id"],
                                       "--on", TODAY))
        status = self.run_ok("article", "status", "--project", "alpha")
        self.assertRegex(status, rf"phase 10 submission +closed +the build {build} was submitted to")

    def test_a_failed_item_stops_the_bundle_and_says_which(self):
        self.built_and_read()
        self.listed("reaches")
        said = self.run_refused("article", "checklist", *ON)
        self.assertRegex(said, r"failed +keep_out +a term of the keep-out list is in main.tex, line \d+")
        self.assertNotIn("reaches is on", said)
        self.assertIn("1 failed", said)
        said = self.run_refused("article", "bundle", *ON)
        self.assertIn("the bundle was not exported: keep_out", said)
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM artifact WHERE kind = 'package'")["n"], 0)

    def test_a_project_that_is_not_an_article_is_told(self):
        from auditpapers import store
        store.ensure_project(self.db, "a-pilot", HUMAN)
        manuscript.create(self.db, self.db.one("SELECT id FROM project WHERE name = 'a-pilot'")["id"], "article", HUMAN)
        for command in ("checklist", "bundle"):
            with self.subTest(command=command):
                self.assertIn("is not an article",
                              self.run_refused("article", command, "--project", "a-pilot", "--manuscript", "article"))


if __name__ == "__main__":
    unittest.main()
