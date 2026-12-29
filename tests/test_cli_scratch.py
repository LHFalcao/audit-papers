"""The commands that write only to a scratch home refuse the main home and any other database.

study run, conclude, submit and record, remote record, measure review-standin and a stand-in
judge of `manuscript review` promise (README, ADR-049, ADR-053) that they write only to a scratch home. Each test runs in a
temporary folder used as the working directory, so a guard that let a command through
would write there and never into the project's own var/.
"""

import os
import unittest
from pathlib import Path
from unittest import mock

from _util import temp_home
from click.testing import CliRunner

from auditpapers.cli import main
from auditpapers.session import hook


class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name).resolve()
        patch = mock.patch.dict(os.environ, {})
        patch.start()
        self.addCleanup(patch.stop)
        os.environ.pop("AUDITPAPERS_DB_URL", None)
        os.environ.pop("AUDITPAPERS_HOME", None)
        here = os.getcwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, here)
        for name in ("study", "returned", "package", "protocol", "review"):
            (self.root / name).mkdir()
        self.runner = CliRunner()

    def commands(self):
        return {
            "study run": ["study", "run", "study"],
            "study conclude": ["study", "conclude", "study"],
            "study submit": ["study", "submit", "study"],
            "study record": ["study", "record", "study", "--plan-key", "k", "--returned", "returned"],
            "remote record": ["remote", "record", "returned", "--package", "package", "--protocol", "protocol",
                              "--executor", "manual", "--key", "k", "--dataset-manifest", __file__],
            # A stand-in judge of the internal review: scripted answers recorded as a reading.
            "manuscript review": ["manuscript", "review", "--project", "p", "--manuscript", "m", "--profile", "board",
                                  "--provider", "answers", "--answers", __file__, "--judge", "a"],
            # A stand-in writer: scripted answers recorded as statements of agent:writer (sweep S-004).
            "manuscript write": ["manuscript", "write", "--project", "p", "--manuscript", "m", "--section", "results",
                                 "--provider", "answers", "--answers", __file__],
            # A stand-in responder: scripted answers recorded as items of a response letter (sweep S-136).
            "article respond": ["article", "respond", "--project", "p", "--review", "rcv_x", "--provider", "answers",
                                "--answers", __file__],
        }

    def refused(self, words, says):
        done = self.runner.invoke(main, words)
        self.assertNotEqual(done.exit_code, 0, done.output)
        self.assertIsNone(done.exception if not isinstance(done.exception, SystemExit) else None, done.output)
        self.assertIn(says, done.output)
        return done


class Guard(Base):
    def test_the_main_home_is_refused_and_nothing_is_written(self):
        os.environ["AUDITPAPERS_HOME"] = "var"
        for name, words in self.commands().items():
            with self.subTest(name):
                self.refused(words, "main home")
                self.assertFalse((self.root / "var").exists())

    def test_the_main_home_named_by_its_full_path_is_refused(self):
        os.environ["AUDITPAPERS_HOME"] = str(self.root / "var")
        for name, words in self.commands().items():
            with self.subTest(name):
                self.refused(words, "main home")
                self.assertFalse((self.root / "var").exists())

    def absolute(self):
        names = {"study", "returned", "package", "protocol"}
        return {name: words[:2] + [str(self.root / word) if word in names else word for word in words[2:]]
                for name, words in self.commands().items()}

    def test_the_project_s_var_named_from_a_subfolder_is_refused(self):
        """cli-check-3: ../var from notes/ of a folder holding AGENTS.md is the main home."""
        (self.root / "AGENTS.md").write_text("rules\n", encoding="utf-8")
        (self.root / "notes").mkdir()
        os.chdir(self.root / "notes")
        os.environ["AUDITPAPERS_HOME"] = "../var"
        for name, words in self.absolute().items():
            with self.subTest(name):
                self.refused(words, "main home")
                self.assertFalse((self.root / "var").exists())

    def test_the_project_s_var_named_by_its_full_path_from_elsewhere_is_refused(self):
        (self.root / "project").mkdir()
        (self.root / "project" / "AGENTS.md").write_text("rules\n", encoding="utf-8")
        (self.root / "elsewhere").mkdir()
        os.chdir(self.root / "elsewhere")
        os.environ["AUDITPAPERS_HOME"] = str(self.root / "project" / "var")
        for name, words in self.absolute().items():
            with self.subTest(name):
                self.refused(words, "main home")
                self.assertFalse((self.root / "project" / "var").exists())

    def test_a_scratch_home_with_another_database_is_refused(self):
        os.environ["AUDITPAPERS_HOME"] = str(self.root / "scratch-a")
        os.environ["AUDITPAPERS_DB_URL"] = f"sqlite:///{(self.root / 'elsewhere.sqlite').as_posix()}"
        for name, words in self.commands().items():
            with self.subTest(name):
                self.refused(words, "AUDITPAPERS_DB_URL")
                self.assertFalse((self.root / "elsewhere.sqlite").exists())
                self.assertFalse((self.root / "scratch-a").exists())

    def test_a_postgres_url_is_refused(self):
        os.environ["AUDITPAPERS_HOME"] = str(self.root / "scratch-a")
        os.environ["AUDITPAPERS_DB_URL"] = "postgresql://somewhere/main"
        for name, words in self.commands().items():
            with self.subTest(name):
                self.refused(words, "AUDITPAPERS_DB_URL")

    def test_the_home_s_own_file_named_as_the_url_is_accepted_by_the_guard(self):
        home = self.root / "scratch-a"
        os.environ["AUDITPAPERS_HOME"] = str(home)
        os.environ["AUDITPAPERS_DB_URL"] = f"sqlite:///{(home / 'auditpapers.sqlite').as_posix()}"
        done = self.runner.invoke(main, ["study", "conclude", "study"])
        self.assertNotIn("AUDITPAPERS_DB_URL", done.output)
        self.assertNotIn("main home", done.output)
        # Sweep S-137: the three lines above also pass on another refusal of the guard and on a crash.
        # Past the guard, the command stops at what comes next: the empty folder holds no protocol.
        self.assertIsInstance(done.exception, SystemExit, repr(done.exception))
        self.assertNotIn("scratch home", done.output)
        self.assertNotIn("symbolic link", done.output)
        self.assertIn("Error:", done.output)

    def test_an_unset_home_keeps_its_refusal(self):
        for name, words in self.commands().items():
            with self.subTest(name):
                self.refused(words, "set AUDITPAPERS_HOME to a scratch home")
                self.assertFalse((self.root / "var").exists())

    def test_an_empty_home_is_the_default_home_and_not_the_working_folder(self):
        """Final review R-0370: an empty AUDITPAPERS_HOME made the working folder the home, though the guard read it as unset."""
        for value in ("", "  "):
            with self.subTest(value=value), mock.patch.dict(os.environ, {"AUDITPAPERS_HOME": value}):
                done = self.runner.invoke(main, ["init"])
                self.assertEqual(done.exit_code, 0, done.output)
                self.assertIn(f"home: {self.root / 'var'}", done.output)
                self.assertTrue((self.root / "var" / "auditpapers.sqlite").is_file())
                self.assertFalse((self.root / "auditpapers.sqlite").exists())
                self.assertEqual(hook._arguments(["pre", "--project", "p", "--role", "agent:writer", "--session", "ses_1",
                                                  "--workspace", str(self.root)]).home, "var")


class ReviewStandin(Base):
    def test_a_home_that_is_not_scratch_is_refused_before_anything_is_opened(self):
        os.environ["AUDITPAPERS_HOME"] = str(self.root / "rehearsal")
        self.refused(["measure", "review-standin", "screening", "--dir", "review"], "scratch-")
        self.assertFalse((self.root / "rehearsal").exists())

    def test_the_refusal_speaks_of_the_owners_place_not_of_gates(self):
        """Final review R-0471: review-standin was refused with a sentence about gates approved by a script."""
        os.environ["AUDITPAPERS_HOME"] = str(self.root / "rehearsal")
        done = self.runner.invoke(main, ["measure", "review-standin", "screening", "--dir", "review"])
        self.assertNotEqual(done.exit_code, 0)
        self.assertIn("the owner's place is taken by a script only in a scratch home", done.output)
        self.assertNotIn("gates are approved", done.output)

    def test_a_scratch_home_with_another_database_is_refused(self):
        os.environ["AUDITPAPERS_HOME"] = str(self.root / "scratch-a")
        os.environ["AUDITPAPERS_DB_URL"] = f"sqlite:///{(self.root / 'elsewhere.sqlite').as_posix()}"
        self.refused(["measure", "review-standin", "screening", "--dir", "review"], "AUDITPAPERS_DB_URL")
        self.assertFalse((self.root / "elsewhere.sqlite").exists())



class StatusSaysWhichHome(Base):
    def test_status_names_the_home_and_the_database_it_read(self):
        home = self.root / "somewhere"
        os.environ["AUDITPAPERS_HOME"] = str(home)
        done = self.runner.invoke(main, ["status"])
        self.assertEqual(done.exit_code, 0, done.output)
        self.assertIn(f"home: {home}", done.output)
        self.assertIn(f"database: sqlite:///{(home / 'auditpapers.sqlite').as_posix()}", done.output)


if __name__ == "__main__":
    unittest.main()
