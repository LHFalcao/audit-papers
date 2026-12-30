"""What a job prints, read by the host without holding all of it or choking on its bytes (executors-P5).

A job's standard output and error are the model's to fill: a line per training step for an hour,
or bytes that are not UTF-8. Here real local processes stand in for `docker run`: the commands
are replaced, the reading of their output is not.
"""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from test_agentjob import REPEAT, WithJob

from auditpapers import agentrun, pdf_reading
from auditpapers.executors import local_docker
from auditpapers.executors.base import JobSpec

# A Windows code page decodes neither of these bytes; UTF-8 does not decode the first.
ODD_BYTES = "import sys\nsys.stderr.buffer.write(b'started \\xff\\xfe \\xc3 done\\n')\nsys.stderr.flush()\n"


def local(script: str) -> list[str]:
    return [sys.executable, "-c", script]


def docker_faked(real=subprocess.run):
    """`subprocess.run` for the job's own command; a quiet success for every `docker ...` call."""
    def run(argv, **options):
        if argv[0] == "docker":
            return subprocess.CompletedProcess(argv, 0, b"", b"")
        return real(argv, **options)
    return run


class TheExecutor(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        (self.base / "code").mkdir()

    def submit(self, script, key):
        spec = JobSpec(run_id="run_1", code_dir=str(self.base / "code"), entrypoint="train.py",
                       code_sha256="c" * 64)
        self.calls = []

        def run(argv, **options):
            self.calls.append((argv, options))
            return docker_faked()(argv, **options)

        with mock.patch("shutil.which", return_value="docker"), \
                mock.patch.object(local_docker, "build_command", return_value=local(script)), \
                mock.patch("subprocess.run", side_effect=run):
            executor = local_docker.LocalDockerExecutor(self.base / "work")
            job = executor.submit(spec, key)
            return executor.status(job).state, (executor._dir(job) / "stderr.txt").read_text(encoding="utf-8")

    def test_a_job_that_ends_well_and_prints_odd_bytes_is_completed(self):
        state, said = self.submit(ODD_BYTES, "odd-bytes")
        self.assertEqual(state, "completed")
        self.assertIn("started", said)
        self.assertIn("\ufffd", said)

    def test_what_a_job_prints_on_its_standard_output_is_not_held_by_the_host(self):
        state, said = self.submit("print('x' * 100000)\nimport sys\nprint('the end', file=sys.stderr)\n", "quiet")
        self.assertEqual(state, "completed")
        self.assertEqual(said.strip(), "the end")
        (_, options), = [call for call in self.calls if call[0][0] != "docker"]
        self.assertIs(options.get("stdout"), subprocess.DEVNULL)       # read by nobody, kept nowhere


class TheReader(unittest.TestCase):
    def test_a_reader_that_fails_with_odd_bytes_says_why(self):
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(pdf_reading, "command", return_value=local(ODD_BYTES + "sys.exit(3)\n")):
            said = pdf_reading.docker_reader(deadline_s=60)(Path(folder), Path(folder))
        self.assertIn("started", said)
        self.assertIn("\ufffd", said)


class TheJob(WithJob):
    """The job of an agent-written model, in a process of its own: its standard error is read as
    it comes and only its end is kept."""

    def test_a_job_that_answers_well_and_prints_odd_bytes_and_much_of_them_ends_well(self):
        self.model(REPEAT.replace(
            '        return {"epochs": 0,',
            "        import sys\n        for _ in range(2000):\n"
            "            sys.stderr.buffer.write(b'step \\xff\\xfe ' + b'.' * 1000 + b'\\n')\n"
            '        return {"epochs": 0,'))
        self.assertTrue(self.run_job(agentrun.process_runner(timeout_s=120)))
        np.testing.assert_array_equal(self.feed.predicted, self.repeated())

    def test_a_job_that_fails_after_printing_much_says_only_the_end_of_it(self):
        self.model(REPEAT.replace(
            '        return {"epochs": 0,',
            "        import os, sys\n        sys.stderr.write('x' * 500000 + ' the last words')\n"
            "        sys.stderr.flush()\n        os._exit(3)\n"
            '        return {"epochs": 0,'))
        self.assertFalse(self.run_job(agentrun.process_runner(timeout_s=120)))
        said = self.error()["message"]
        self.assertTrue(said.endswith("the last words"), said[-80:])
        self.assertLessEqual(len(said), 1000)
        # The reason the flow records keeps the cause and the job's last words, in 400 characters.
        # The process ended by itself after the harness said it was loading the model's file: the model's
        # code ended it (study P5-model-exit-taken-for-container), and the flow sends it back.
        self.assertEqual((self.note()["where"], self.note()["cause"]), ("container", "exit"))
        failure = agentrun.job_failure(self.out, self.feed)
        self.assertIsInstance(failure, agentrun.ModelFailed)
        reason = str(failure)
        self.assertTrue(reason.startswith("EndedEarly at model: the model's code ended the job's process before "
                                          "its last word: exit code 3"), reason[:120])
        self.assertTrue(reason.endswith("the last words"), reason[-60:])
        self.assertLessEqual(len(reason), 400)


if __name__ == "__main__":
    unittest.main()
