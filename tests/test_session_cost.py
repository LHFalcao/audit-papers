"""The measurement of what the hook costs per call. The numbers are not asserted: they
belong to the machine. What is checked is that the hook is really started and decides."""

import os
import subprocess
import sys
import unittest
from unittest import mock

from _util import ROOT
from click.testing import CliRunner

from auditpapers.cli import main
from auditpapers.session import cost


class HookCost(unittest.TestCase):
    def setUp(self):
        self.env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
        self.env.pop("AUDITPAPERS_DB_URL", None)

    def test_each_kind_of_call_is_timed_and_the_hook_decides_as_expected(self):
        rows = {row["kind"]: row for row in cost.measure(runs=3, env=self.env)}
        self.assertEqual(set(rows), set(cost.KINDS))
        self.assertEqual(rows["project tool"]["exit_codes"], [0])
        self.assertEqual(rows["allowed call"]["exit_codes"], [0])
        self.assertEqual(rows["refused call"]["exit_codes"], [2])
        for row in rows.values():
            self.assertTrue(row["as_expected"])
            self.assertEqual(row["runs"], 3)
            self.assertGreater(row["min_ms"], 0)
            self.assertLessEqual(row["min_ms"], row["median_ms"])
            self.assertLessEqual(row["median_ms"], row["p95_ms"])
            self.assertLessEqual(row["p95_ms"], row["max_ms"])

    def test_with_no_environment_given_the_hook_runs_under_the_session_s_allow_list(self):
        """Sweep S-126: a database address exported in the shell sent the hook to another database."""
        import subprocess
        from unittest import mock
        given = []

        def ran(argv, **kwargs):
            given.append(kwargs["env"])
            return subprocess.CompletedProcess(argv, 0, b"", b"")

        with mock.patch.dict(os.environ, {"AUDITPAPERS_DB_URL": "sqlite:///elsewhere.sqlite"}), \
                mock.patch.object(cost.subprocess, "run", ran):
            cost.measure(runs=1)
        self.assertTrue(given)
        self.assertTrue(all(env is not None and "AUDITPAPERS_DB_URL" not in env for env in given))

    def test_a_hook_that_does_not_run_is_reported_and_not_timed_as_if_it_had(self):
        # tests-suite-P8: a hook that fails on purpose, whether the package is installed or not.
        broken = {"hooks": {"PreToolUse": [{"hooks": [{"command": sys.executable,
                                                       "args": ["-c", "raise SystemExit(3)"]}]}]}}
        with mock.patch.object(cost.files, "settings", return_value=broken):
            rows = cost.measure(runs=1, env=self.env)
            done = CliRunner().invoke(main, ["session", "hook-cost", "--runs", "1"])
        self.assertFalse(any(row["as_expected"] for row in rows))
        self.assertNotEqual(done.exit_code, 0)
        self.assertIn("did not run properly", done.output)

    def test_the_hook_does_not_load_the_data_stack(self):
        # Measured on 2026-12-05: with pandas on its import path the hook took about 1.9 s
        # per tool call; without, a few tenths. This keeps it that way.
        code = ("import sys\n"
                "import auditpapers.session.hook, auditpapers.tool_log\n"
                "heavy = sorted(m for m in ('pandas', 'numpy', 'jsonschema', 'yaml', 'pyarrow')"
                " if m in sys.modules)\n"
                "print(','.join(heavy))\n")
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, env=self.env,
                              text=True, check=False)
        self.assertEqual((done.returncode, done.stdout.strip()), (0, ""), done.stderr)

    def test_a_measurement_needs_at_least_one_run(self):
        with self.assertRaises(ValueError):
            cost.measure(runs=0)

    def test_the_owner_can_run_it_from_the_command_line(self):
        saved = os.environ.get("PYTHONPATH")
        os.environ["PYTHONPATH"] = str(ROOT / "src")
        try:
            done = CliRunner().invoke(main, ["session", "hook-cost", "--runs", "1"])
        finally:
            if saved is None:
                os.environ.pop("PYTHONPATH", None)
            else:
                os.environ["PYTHONPATH"] = saved
        self.assertEqual(done.exit_code, 0, done.output)
        for kind in cost.KINDS:
            self.assertIn(kind, done.output)
        self.assertIn("median", done.output.splitlines()[0])


if __name__ == "__main__":
    unittest.main()
