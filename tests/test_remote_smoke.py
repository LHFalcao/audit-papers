"""The smoke job: its answer is known, so a return that differs is a broken path."""

import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from _util import temp_home
from click.testing import CliRunner

from auditpapers import remote_smoke
from auditpapers.cli import main
from auditpapers.executors import kaggle
from auditpapers.executors.base import ExecutorError


class Smoke(unittest.TestCase):
    def setUp(self):
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.spec = remote_smoke.smoke_package(self.root / "package")

    def run_as_kaggle_would(self):
        staged = kaggle.stage(self.spec, "smoke-key", "some-user", self.root / "work")
        inputs, out = self.root / "input" / "ap-in", self.root / "working"
        inputs.mkdir(parents=True)
        out.mkdir()
        for name in ("code.zip", "data.zip"):
            shutil.copyfile(staged["dataset_dir"] / name, inputs / name)
        environment = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT", "PYTHONPATH") if k in os.environ}
        environment.update(AP_INPUT_DIR=str(inputs.parent), AP_OUT_DIR=str(out), AP_JOB_DIR=str(self.root / "job"))
        done = subprocess.run([sys.executable, str(staged["kernel_dir"] / "run.py")], env=environment,
                              capture_output=True, text=True, check=False)
        self.assertEqual(done.returncode, 0, done.stderr)
        return self.root / "work" / kaggle.slug("smoke-key"), out

    def test_the_package_holds_one_script_the_windows_and_the_horizon(self):
        self.assertEqual(sorted(p.name for p in (self.root / "package" / "code").iterdir()), ["smoke.py"])
        self.assertEqual(sorted(p.name for p in (self.root / "package" / "data").iterdir()),
                         ["job.json", "x_test.npy"])
        self.assertEqual((self.spec.entrypoint, self.spec.expected_outputs, self.spec.gpu),
                         ("smoke.py", ("predictions.npy", "environment.json"), False))
        self.assertTrue(remote_smoke.smoke_package(self.root / "gpu", gpu=True).gpu)
        self.assertNotIn("auditpapers", remote_smoke.SMOKE.replace("audit.papers", ""))

    def test_the_whole_path_staged_run_returned_checked(self):
        staged_dir, out = self.run_as_kaggle_would()
        collected = kaggle.validate_return(staged_dir, out)
        self.assertEqual(sorted(item.name for item in collected), ["environment.json", "predictions.npy"])
        found = remote_smoke.smoke_check(out)
        self.assertTrue(found["identical"])
        self.assertGreater(found["windows"], 100)
        self.assertGreater(found["mse"], 0.0)
        self.assertEqual(found["machine"]["numpy"], np.__version__)

    def test_predictions_that_differ_by_one_value_are_refused(self):
        _, out = self.run_as_kaggle_would()
        values = np.load(out / "predictions.npy")
        values[0, 0, 0] += 1e-9
        np.save(out / "predictions.npy", values)
        with self.assertRaisesRegex(ExecutorError, "differ from the local ones"):
            remote_smoke.smoke_check(out)
        np.save(out / "predictions.npy", values[:, :-1, :])
        with self.assertRaisesRegex(ExecutorError, "shape"):
            remote_smoke.smoke_check(out)

    def test_outputs_that_cannot_be_read_are_refused(self):
        _, out = self.run_as_kaggle_would()
        (out / "environment.json").write_text("not json", encoding="utf-8")
        with self.assertRaises(ExecutorError):
            remote_smoke.smoke_check(out)


class CommandLine(unittest.TestCase):
    def setUp(self):
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        self.home = Path(self._tmp.name) / "var"
        self.env = {"AUDITPAPERS_HOME": str(self.home), "AUDITPAPERS_DB_URL": None}
        self.calls = []

    def program(self, args):
        """Stands for the `kaggle` program: remembers the call; `output` leaves what a job would."""
        self.calls.append(args)
        if args[:2] == ["kernels", "status"]:
            return 0, 'some-user/x has status "KernelWorkerStatus.COMPLETE"'
        if args[:2] == ["kernels", "output"]:
            staged = self.home / "remote" / args[2].split("/", 1)[1]
            inputs = Path(self._tmp.name) / "input" / "in"
            inputs.mkdir(parents=True)
            for name in ("code.zip", "data.zip"):
                shutil.copyfile(staged / "dataset" / name, inputs / name)
            environment = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT", "PYTHONPATH") if k in os.environ}
            environment.update(AP_INPUT_DIR=str(inputs.parent), AP_OUT_DIR=args[args.index("-p") + 1],
                               AP_JOB_DIR=str(Path(self._tmp.name) / "job"))
            subprocess.run([sys.executable, str(staged / "kernel" / "run.py")], env=environment, check=True)
        return 0, "ok"

    def run_cli(self, *args):
        with mock.patch.object(kaggle.KaggleExecutor, "_program", staticmethod(self.program)):
            return CliRunner().invoke(main, ["remote", "try-kaggle", *args, "--user", "some-user"], env=self.env)

    def test_submit_then_status_then_collect(self):
        early = self.run_cli("status")
        self.assertNotEqual(early.exit_code, 0)
        self.assertIn("run submit first", early.output)
        sent = self.run_cli("submit")
        self.assertEqual(sent.exit_code, 0, sent.output)
        self.assertIn("submitted some-user/ap-", sent.output)
        again = self.run_cli("submit")      # Final review R-0449: it said "submitted" though nothing was sent
        self.assertEqual(again.exit_code, 0, again.output)
        self.assertIn("nothing was sent now", again.output)
        self.assertNotIn("submitted", again.output)
        self.assertEqual([call[:2] for call in self.calls], [["datasets", "create"], ["kernels", "push"]])
        self.assertIn(": completed", self.run_cli("status").output)
        got = self.run_cli("collect")
        self.assertEqual(got.exit_code, 0, got.output)
        self.assertIn("predictions equal to the local ones", got.output)
        self.assertIn("metrics computed here", got.output)
        other = self.run_cli("submit", "--gpu", "--attempt", "2")
        self.assertEqual(other.exit_code, 0, other.output)
        self.assertEqual(self.calls[-1][-2:], ["--accelerator", "NvidiaTeslaT4"])

    def test_a_push_that_does_not_answer_is_a_message_and_status_then_finds_the_job(self):
        def kaggle_program(args, **kwargs):
            """Stands for the `kaggle` program as `subprocess.run` starts it: the push never answers."""
            if args[1:3] == ["kernels", "push"]:
                raise subprocess.TimeoutExpired(args, 900)
            if args[1:3] == ["kernels", "status"]:
                return subprocess.CompletedProcess(args, 0, f'{args[3]} has status "KernelWorkerStatus.RUNNING"', "")
            return subprocess.CompletedProcess(args, 0, "ok", "")

        def run_cli(step):
            return CliRunner().invoke(main, ["remote", "try-kaggle", step, "--user", "some-user"], env=self.env)
        with mock.patch("shutil.which", return_value="kaggle"), mock.patch("subprocess.run", side_effect=kaggle_program):
            sent = run_cli("submit")
            self.assertIsInstance(sent.exception, SystemExit, sent.output)
            self.assertIn("did not answer within 900 s", sent.output)
            asked = run_cli("status")
        self.assertEqual(asked.exit_code, 0, asked.output)
        self.assertIn(": running", asked.output)

    def test_a_bad_username_is_an_error_message_not_a_traceback(self):
        with mock.patch.object(kaggle.KaggleExecutor, "_program", staticmethod(self.program)):
            out = CliRunner().invoke(main, ["remote", "try-kaggle", "submit", "--user", "Not A User"], env=self.env)
        self.assertNotEqual(out.exit_code, 0)
        self.assertIn("username", out.output)



if __name__ == "__main__":
    unittest.main()
