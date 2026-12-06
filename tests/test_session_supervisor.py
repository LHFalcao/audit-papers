"""The supervisor, with small scripted child processes standing in for a session."""

import os
import subprocess
import sys
import time
import unittest
from pathlib import Path

from _util import temp_home

from auditpapers.session import supervisor
from auditpapers.session.supervisor import Budget

ROOMY = Budget(wall_s=60, silence_s=60)


def python(code: str, *arguments: str) -> list[str]:
    return [sys.executable, "-c", code, *arguments]


class Supervised(unittest.TestCase):
    def setUp(self):
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        self.folder = Path(self._tmp.name)

    def run_session(self, code, *arguments, budget=ROOMY, **options):
        began = time.monotonic()
        outcome = supervisor.run(python(code, *arguments), budget=budget, cwd=str(self.folder),
                                 **options)
        return outcome, time.monotonic() - began


class Ending(Supervised):
    def test_a_session_that_finishes_is_reported_with_what_it_wrote(self):
        code = ("import sys\n"
                "print(sys.stdin.read().upper())\n"
                "print('note', file=sys.stderr)\n")
        outcome, _ = self.run_session(code, stdin_text="hello session")
        self.assertEqual((outcome.status, outcome.returncode, outcome.killed, outcome.ok),
                         ("completed", 0, False, True))
        self.assertEqual(outcome.stdout.strip(), "HELLO SESSION")
        self.assertEqual(outcome.stderr.strip(), "note")
        self.assertFalse(outcome.truncated)

    def test_a_session_that_exits_with_an_error_has_failed(self):
        outcome, _ = self.run_session("import sys; print('partial'); sys.exit(3)")
        self.assertEqual((outcome.status, outcome.returncode, outcome.killed, outcome.ok),
                         ("failed", 3, False, False))
        self.assertIn("3", outcome.detail)
        self.assertEqual(outcome.stdout.strip(), "partial")

    def test_a_program_that_cannot_be_started_is_an_outcome_not_an_exception(self):
        outcome = supervisor.run([str(self.folder / "no-such-program")], budget=ROOMY)
        self.assertEqual((outcome.status, outcome.returncode, outcome.killed),
                         ("not_started", None, False))
        self.assertIn("no-such-program", outcome.detail)

    def test_large_input_and_large_output_do_not_block_each_other(self):
        code = ("import sys; data = sys.stdin.buffer.read(); "
                "sys.stdout.buffer.write(data); sys.stderr.buffer.write(data[:100000])")
        text = "0123456789abcdef" * 80_000                      # 1.28 MB each way
        outcome, _ = self.run_session(code, stdin_text=text)
        self.assertEqual(outcome.status, "completed", outcome.detail)
        self.assertEqual(len(outcome.stdout), len(text))
        self.assertEqual(len(outcome.stderr), 100_000)

    def test_output_beyond_the_limit_is_cut_and_the_cut_is_reported(self):
        outcome, _ = self.run_session(
            "import sys; sys.stdout.write('x' * 500000)",
            budget=Budget(wall_s=60, silence_s=60, max_output_bytes=1000))
        self.assertEqual((outcome.status, len(outcome.stdout), outcome.truncated),
                         ("completed", 1000, True))


class Limits(Supervised):
    def test_a_session_that_runs_too_long_is_ended(self):
        code = ("import sys, time\n"
                "while True:\n"
                "    print('still working', flush=True); time.sleep(0.2)\n")
        outcome, took = self.run_session(code, budget=Budget(wall_s=1.5, silence_s=60))
        self.assertEqual((outcome.status, outcome.killed, outcome.ok), ("timeout", True, False))
        self.assertIn("still working", outcome.stdout)
        self.assertLess(took, 20)

    def test_a_silent_session_is_ended_as_stalled_long_before_the_time_limit(self):
        outcome, took = self.run_session("import time; time.sleep(120)",
                                         budget=Budget(wall_s=120, silence_s=1.5))
        self.assertEqual((outcome.status, outcome.killed), ("stalled", True))
        self.assertLess(took, 20)

    def test_a_session_that_keeps_writing_is_not_stalled(self):
        code = ("import time\n"
                "for step in range(8):\n"
                "    print(step, flush=True); time.sleep(0.4)\n")
        outcome, _ = self.run_session(code, budget=Budget(wall_s=60, silence_s=1.5))
        self.assertEqual((outcome.status, outcome.killed), ("completed", False))

    def test_recorded_tool_calls_count_as_life_and_have_their_own_limit(self):
        began = time.monotonic()

        def calls():                                  # one more recorded call every 0.3 s
            return int((time.monotonic() - began) / 0.3)

        quiet = "import time; time.sleep(4)"
        alive, _ = self.run_session(quiet, budget=Budget(wall_s=60, silence_s=1.5), calls=calls)
        self.assertEqual(alive.status, "completed")
        self.assertGreaterEqual(alive.calls, 5)
        began = time.monotonic()
        greedy, took = self.run_session("import time; time.sleep(120)", calls=calls,
                                        budget=Budget(wall_s=120, silence_s=60, max_calls=3))
        self.assertEqual((greedy.status, greedy.killed), ("over_calls", True))
        self.assertGreater(greedy.calls, 3)
        self.assertLess(took, 20)

    def test_a_counter_that_fails_does_not_end_the_supervision(self):
        def broken():
            raise RuntimeError("database is locked")

        outcome, _ = self.run_session("print('done')", calls=broken)
        self.assertEqual((outcome.status, outcome.calls), ("completed", 0))

    def test_a_budget_needs_limits_that_mean_something(self):
        for arguments in ({"wall_s": 0, "silence_s": 5}, {"wall_s": 5, "silence_s": 0},
                          {"wall_s": -1, "silence_s": 5},
                          {"wall_s": 5, "silence_s": 5, "max_calls": -1}):
            with self.assertRaises(ValueError):
                Budget(**arguments)


class WholeGroup(Supervised):
    CHILD = ("import subprocess, sys, time\n"
             "later = 'import time, pathlib, sys; time.sleep(3); '"
             " 'pathlib.Path(sys.argv[1]).write_text(\"survived\")'\n"
             "subprocess.Popen([sys.executable, '-c', later, sys.argv[1]])\n"
             "print('started', flush=True)\n"
             "time.sleep(float(sys.argv[2]))\n")

    def test_ending_a_session_ends_what_it_started(self):
        marker = self.folder / "marker.txt"
        outcome, _ = self.run_session(self.CHILD, str(marker), "120",
                                      budget=Budget(wall_s=1, silence_s=60))
        self.assertEqual((outcome.status, outcome.killed), ("timeout", True))
        self.assertIn("started", outcome.stdout)
        time.sleep(4)
        self.assertFalse(marker.exists(), "a process started by the session outlived it")

    def test_a_session_that_finishes_does_not_leave_processes_behind(self):
        # On Windows this holds through the job object the session is put in.
        marker = self.folder / "marker.txt"
        outcome, _ = self.run_session(self.CHILD, str(marker), "0.2")
        self.assertEqual(outcome.status, "completed")
        time.sleep(4)
        self.assertFalse(marker.exists(), "a process started by the session outlived it")

    @unittest.skipIf(supervisor.WINDOWS, "signals are a POSIX matter")
    def test_a_session_that_ignores_the_request_to_stop_is_killed(self):
        code = ("import signal, time\n"
                "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
                "print('deaf', flush=True)\n"
                "time.sleep(120)\n")
        grace, supervisor.GRACE_S = supervisor.GRACE_S, 1.0
        try:
            outcome, took = self.run_session(code, budget=Budget(wall_s=1, silence_s=60))
        finally:
            supervisor.GRACE_S = grace
        self.assertEqual((outcome.status, outcome.killed), ("timeout", True))
        self.assertLess(took, 30)
        self.assertNotEqual(outcome.returncode, 0)

    @unittest.skipIf(supervisor.WINDOWS, "signals are a POSIX matter")
    def test_a_session_asked_to_stop_may_close_itself_properly(self):
        done = self.folder / "closed.txt"
        code = ("import signal, sys, time, pathlib\n"
                "def close(*_):\n"
                "    pathlib.Path(sys.argv[1]).write_text('closed'); sys.exit(143)\n"
                "signal.signal(signal.SIGTERM, close)\n"
                "print('working', flush=True)\n"
                "time.sleep(120)\n")
        outcome, _ = self.run_session(code, str(done), budget=Budget(wall_s=1, silence_s=60))
        self.assertEqual((outcome.status, outcome.returncode), ("timeout", 143))
        self.assertEqual(done.read_text(encoding="utf-8"), "closed")


class WindowsJob(Supervised):
    @unittest.skipUnless(supervisor.WINDOWS, "job objects are a Windows matter")
    def test_a_session_on_windows_runs_inside_a_job_that_empties_when_ended(self):
        child = subprocess.Popen(python("import time; time.sleep(60)"))
        job = supervisor._job_for(child)
        try:
            self.assertIsNotNone(job, "no job object could be made for the process")
            self.assertEqual(job.active(), 1)
            supervisor.end_group(child, job=job)
            self.assertEqual(job.active(), 0)
            self.assertIsNotNone(child.poll())
        finally:
            child.kill()
            child.wait()
            if job is not None:
                job.close()

    def test_elsewhere_there_is_no_job_and_the_process_group_is_used(self):
        if supervisor.WINDOWS:
            self.skipTest("on Windows a job is used")
        self.assertIsNone(supervisor._job_for(None))


class Environment(Supervised):
    def test_the_session_gets_the_directory_and_the_environment_it_is_given(self):
        env = {**os.environ, "AUDITPAPERS_PROBE": "seen"}
        outcome, _ = self.run_session(
            "import os; print(os.getcwd()); print(os.environ['AUDITPAPERS_PROBE'])", env=env)
        where, probe = outcome.stdout.split()
        self.assertEqual(Path(where).resolve(), self.folder.resolve())
        self.assertEqual(probe, "seen")


if __name__ == "__main__":
    unittest.main()
