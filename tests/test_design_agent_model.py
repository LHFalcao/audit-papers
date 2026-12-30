"""A model written by an agent in a study's design (ADR-058): what the contract takes and the checks refuse.

The protocol names a file inside the study's folder and its sha256; the owner signs with that hash
in it. Here only the design is checked: nothing is run.
"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import _study
from _util import memory_db
from click.testing import CliRunner

from auditpapers import agentrun, design, gridrun, studycheck
from auditpapers.cli import main
from auditpapers.contracts import errors_for
from auditpapers.hashing import sha256_file

CODE = "def make_model(lookback, horizon, channels, seed):\n    raise NotImplementedError\n"
# A model that opens the network, starts a process and reads the environment: what a model has no reason to do.
REACHES_OUT = '''import socket
import subprocess
import os


def make_model(lookback, horizon, channels, seed):
    os.environ.get("SECRET")
    socket.create_connection(("example.org", 80))
    subprocess.run(["true"])
    raise NotImplementedError
'''


def entry(**more) -> dict:
    return {"name": "Written", "role": "baseline",
            "origin": {"kind": "agent", "file": "models/written.py", "sha256": "a" * 64},
            "tuning": {"budget_runs": 0}, **more}


def body(**more) -> dict:
    found = _study.body()
    found["models"].append(entry(**more))
    return found


def said(found: dict) -> str:
    return " ".join(design.problems(found))


class TheContract(unittest.TestCase):
    def test_a_model_written_by_an_agent_meets_the_contract_and_the_checks(self):
        self.assertEqual(errors_for("study_protocol", body()), [])
        self.assertEqual(design.problems(body()), [])

    def test_who_wrote_it_and_the_request_it_passed_may_be_recorded(self):
        found = body()
        found["models"][-1]["origin"] |= {"written_by": "agent:programmer", "approval": "apr_01example"}
        self.assertEqual(errors_for("study_protocol", found), [])
        self.assertEqual(design.problems(found), [])

    def test_the_writer_is_an_agent_and_the_hash_is_a_sha256(self):
        for change in ({"written_by": "human:owner"}, {"sha256": "abc"}, {"sha256": "G" * 64}):
            found = body()
            found["models"][-1]["origin"] |= change
            self.assertTrue(errors_for("study_protocol", found), change)

    def test_the_other_origins_are_what_they_were(self):
        self.assertEqual(errors_for("study_protocol", _study.body()), [])
        self.assertEqual(design.problems(_study.body()), [])


class TheChecks(unittest.TestCase):
    def test_the_file_and_its_hash_are_both_needed(self):
        for missing in ("file", "sha256"):
            found = body()
            del found["models"][-1]["origin"][missing]
            self.assertIn(f"models.Written: a model written by an agent names its {missing}", said(found))

    def test_the_file_is_a_python_file_inside_the_folder_of_the_study(self):
        for path in ("/tmp/written.py", "../written.py", "models/../../written.py", "models/written.txt",
                     "models\\written.py"):
            found = body()
            found["models"][-1]["origin"]["file"] = path
            self.assertIn("models.Written: the file of a model written by an agent is a .py file inside the "
                          "study's folder", said(found), path)

    def test_it_has_no_tuning_and_no_configuration(self):
        found = body(tuning={"budget_runs": 2, "per": "study", "selection": "validation",
                             "space": {"learning_rate": [0.01, 0.001]}})
        self.assertIn("models.Written: a model written by an agent has no tuning", said(found))
        found = body(configuration={"learning_rate": 0.01})
        self.assertIn("models.Written: a model written by an agent takes no configuration", said(found))

    def test_it_runs_here_and_is_not_the_reference(self):
        self.assertIn("models.Written: a model written by an agent runs on the local executor",
                      said(body(executor="kaggle")))
        self.assertIn("models.Written: the reference needs no training and is not written by an agent",
                      said(body(role="reference")))

    def test_the_fields_of_an_agent_model_on_another_origin_are_refused(self):
        found = _study.body()
        found["models"][0]["origin"]["sha256"] = "a" * 64
        self.assertIn("names a file or a hash only when it was written by an agent", said(found))

    def test_which_models_were_written_by_an_agent(self):
        self.assertEqual(design.agent_models(body()), ["Written"])
        self.assertEqual(design.agent_models(_study.body()), [])


class TheFile(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="auditpapers-test-")
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(self._tmp.name) / "study"

    def written(self, code=CODE, pinned=None):
        found = body()
        _study.write(self.directory, found)
        path = self.directory / "models" / "written.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        if code is not None:
            path.write_text(code, encoding="utf-8")
        found["models"][-1]["origin"]["sha256"] = pinned or (sha256_file(path) if code is not None else "a" * 64)
        _study.write(self.directory, found)
        return found

    def test_the_file_that_was_pinned_has_no_problem(self):
        self.assertEqual(studycheck.file_problems(self.written(), self.directory), [])

    def test_a_file_that_is_not_there(self):
        found = self.written(code=None)
        self.assertIn("models.Written: models/written.py is not in the study's folder",
                      " ".join(studycheck.file_problems(found, self.directory)))

    def test_a_file_that_is_not_the_one_pinned(self):
        found = self.written(pinned="b" * 64)
        problems = " ".join(studycheck.file_problems(found, self.directory))
        self.assertIn("models.Written: models/written.py is not the file the protocol pins", problems)
        self.assertIn("b" * 12, problems)

    def test_a_file_that_reaches_outside_what_a_model_may_touch(self):
        # executors-G2: the static check of generated code (threat model: "static check before the gate and
        # a sandbox") is applied to the pinned file, as the agents' flow applies it before gate 2.
        found = self.written(code=REACHES_OUT)
        problems = studycheck.file_problems(found, self.directory)
        said = "(the static check of code written by an agent)"
        # The check is the one of a model file (`static_checks.check_code`, model mode): what a model may
        # import is a short list, and `os` is not on it.
        self.assertEqual([item.split(";")[0] for item in problems], [
            f"models.Written: models/written.py, line 1: import of 'socket' is not allowed {said}",
            f"models.Written: models/written.py, line 2: import of 'subprocess' is not allowed {said}",
            ("models.Written: models/written.py, line 3: a model may import __future__, abc, collections, copy, "
             "dataclasses, enum, functools, itertools, math, numbers, numpy, random, torch, typing, warnings and "
             "its own helper files"),
            f"models.Written: models/written.py, line 7: reading os.environ is not allowed {said}"])
        self.assertIn(f"'os' is not among them {said}", problems[2])
        self.assertEqual(design.problems(found), [])        # the design itself has nothing wrong
        self.assertEqual(problems, [item for item in studycheck.preflight(found, self.directory) if "static" in item])

    def test_a_file_that_does_not_parse(self):
        found = self.written(code="def make_model(lookback, horizon, channels, seed)\n    return None\n")
        self.assertIn("models.Written: models/written.py, line 1: code does not parse",
                      " ".join(studycheck.file_problems(found, self.directory)))

    def test_the_grid_does_not_run_such_a_file(self):
        self.written(code=REACHES_OUT)
        db, home = memory_db(), Path(self._tmp.name) / "home"
        with self.assertRaisesRegex(gridrun.GridError, "line 1: import of 'socket' is not allowed"):
            gridrun.run(db, home, self.directory, runner=agentrun.in_process)
        self.assertEqual((db.one("SELECT COUNT(*) AS n FROM run")["n"], db.one("SELECT COUNT(*) AS n FROM audit_log")["n"]),
                         (0, 0))

    def test_study_check_and_sign_refuse_such_a_file_and_sign_writes_nothing(self):
        self.written(code=REACHES_OUT)
        out = CliRunner().invoke(main, ["study", "check", str(self.directory)])
        self.assertNotEqual(out.exit_code, 0)
        self.assertIn("problem: models.Written: models/written.py, line 1: import of 'socket' is not allowed",
                      out.output)
        home = Path(self._tmp.name) / "home"
        with mock.patch.dict(os.environ, {"AUDITPAPERS_HOME": str(home)}):
            os.environ.pop("AUDITPAPERS_DB_URL", None)
            out = CliRunner().invoke(main, ["study", "sign", str(self.directory), "--yes"])
        self.assertNotEqual(out.exit_code, 0)
        self.assertIn("line 7: reading os.environ is not allowed", out.output)
        self.assertFalse((self.directory / "protocol.lock.json").exists())

    def test_a_file_that_reaches_the_project_s_own_code_or_the_process_is_refused_in_a_study_too(self):
        # docs-truth-P2, executors-P6 and H1 of the harness review: the study path applies the same check of
        # a model file as gate 2 of the agents' flow: at `study check`, `study sign` and `study run`.
        from test_harness_stream import UNHOOKED

        ALIASED = "import os as o\n\n\ndef make_model(lookback, horizon, channels, seed):\n    o.system('id')\n"
        cases = {
            "the project's models": ("from auditpapers.models.dlinear import DLinear\n" + CODE,
                                     "line 1: 'auditpapers.models.dlinear' is the project's own code"),
            "os under another name": (ALIASED, "line 5: call to 'os.system' is not allowed"),
            "the job's finder taken away": (UNHOOKED, "line 5: 'meta_path' reaches into the process"),
        }
        for name, (code, expected) in cases.items():
            with self.subTest(name):
                found = self.written(code=code)
                self.assertIn(expected, " ".join(studycheck.file_problems(found, self.directory)))
                out = CliRunner().invoke(main, ["study", "check", str(self.directory)])
                self.assertNotEqual(out.exit_code, 0)
                self.assertIn(expected, out.output)
                db, home = memory_db(), Path(self._tmp.name) / "home"
                with self.assertRaisesRegex(gridrun.GridError, "the static check of code written by an agent"):
                    gridrun.run(db, home, self.directory, runner=agentrun.in_process)
                self.assertEqual(db.one("SELECT COUNT(*) AS n FROM run")["n"], 0)

    def test_study_check_says_it_and_fails(self):
        self.written(pinned="b" * 64)
        out = CliRunner().invoke(main, ["study", "check", str(self.directory)])
        self.assertNotEqual(out.exit_code, 0)
        self.assertIn("problem: models.Written: models/written.py is not the file the protocol pins", out.output)

    def test_study_check_passes_the_pinned_file(self):
        self.written()
        out = CliRunner().invoke(main, ["study", "check", str(self.directory)])
        self.assertEqual(out.exit_code, 0, out.output)
        self.assertIn("Written: 4 final run(s), 0 tuning run(s)", out.output)

    def test_study_sign_refuses_a_file_that_is_not_the_one_pinned_and_writes_nothing(self):
        self.written(pinned="b" * 64)
        home = Path(self._tmp.name) / "home"
        with mock.patch.dict(os.environ, {"AUDITPAPERS_HOME": str(home)}):
            os.environ.pop("AUDITPAPERS_DB_URL", None)
            out = CliRunner().invoke(main, ["study", "sign", str(self.directory), "--yes"])
        self.assertNotEqual(out.exit_code, 0)
        self.assertIn("the design cannot be signed", out.output)
        self.assertIn("is not the file the protocol pins", out.output)
        self.assertFalse((self.directory / "protocol.lock.json").exists())
        self.assertFalse((home / "auditpapers.sqlite").exists())
