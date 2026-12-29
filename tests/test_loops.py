"""Loop contracts: the end decided by code, boundaries that hold, a cap, and the count."""

import unittest
from pathlib import Path

from _util import temp_home, world

from auditpapers import audit, loops
from auditpapers.loops import LoopContract, Verdict


class WithLoop(unittest.TestCase):
    def setUp(self):
        self.db, self.project, _ = world()
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        (self.root / "protocols").mkdir()
        (self.root / "tests").mkdir()
        (self.root / "work").mkdir()
        (self.root / "protocols" / "protocol.yaml").write_text("tolerance: 4%\n", encoding="utf-8")
        (self.root / "tests" / "test_x.py").write_text("assert True\n", encoding="utf-8")
        self.contract = LoopContract(
            name="fix-code", done="the reviewer checklist finds nothing critical",
            boundaries=("protocols", "tests", "data.csv"), max_attempts=3)

    def run_loop(self, step, judge, contract=None):
        return loops.run(contract or self.contract, db=self.db, project_id=self.project,
                         root=self.root, step=step, judge=judge)

    def log(self):
        return [entry for entry in reversed(audit.tail(self.db, 50))
                if entry["action"].startswith("loop:")]


class Ending(WithLoop):
    def test_the_loop_ends_when_the_judge_says_done_and_reports_how_many_attempts(self):
        seen = []

        def step(attempt, cycle):
            seen.append((attempt, cycle))
            return attempt

        result = self.run_loop(step, lambda value: Verdict(value == 3, f"value {value}"))
        self.assertEqual((result.status, result.attempts, result.ok), ("done", 3, True))
        self.assertEqual([attempt for attempt, _ in seen], [1, 2, 3])
        self.assertEqual({cycle for _, cycle in seen}, {result.cycle})
        self.assertEqual(result.results, (1, 2, 3))
        first = self.run_loop(lambda attempt, cycle: "ok", lambda value: Verdict(True))
        self.assertEqual((first.status, first.attempts), ("done", 1))
        self.assertNotEqual(first.cycle, result.cycle)

    def test_reaching_the_cap_is_an_escalation_not_a_quiet_failure(self):
        calls = []
        result = self.run_loop(lambda attempt, cycle: calls.append(attempt) or attempt,
                               lambda value: Verdict(False, "two critical findings"))
        self.assertEqual((result.status, result.attempts, result.ok), ("escalated", 3, False))
        self.assertEqual(calls, [1, 2, 3])
        self.assertIn("two critical findings", result.reason)

    def test_the_judge_sees_one_result_and_nothing_of_the_past(self):
        given = []

        def judge(*arguments, **named):
            given.append((arguments, named))
            return Verdict(False)

        self.run_loop(lambda attempt, cycle: {"attempt": attempt}, judge)
        self.assertEqual(given, [(({"attempt": n},), {}) for n in (1, 2, 3)])

    def test_an_attempt_or_a_judge_that_breaks_ends_the_loop_on_record(self):
        def broken(attempt, cycle):
            raise RuntimeError("the sandbox died")

        failed = self.run_loop(broken, lambda value: Verdict(True))
        self.assertEqual((failed.status, failed.attempts), ("failed", 1))
        self.assertIn("the sandbox died", failed.reason)

        def bad_judge(value):
            raise ValueError("no verdict")

        judged = self.run_loop(lambda attempt, cycle: 1, bad_judge)
        self.assertEqual((judged.status, judged.attempts), ("failed", 1))
        self.assertIn("judge", judged.reason)


class Boundaries(WithLoop):
    def test_changing_what_must_not_change_ends_the_loop_before_the_judge_is_asked(self):
        asked = []

        def step(attempt, cycle):
            if attempt == 2:        # the "fix" that widens the tolerance
                (self.root / "protocols" / "protocol.yaml").write_text("tolerance: 40%\n",
                                                                       encoding="utf-8")
            return attempt

        def judge(value):
            asked.append(value)
            return Verdict(False)

        result = self.run_loop(step, judge)
        self.assertEqual((result.status, result.attempts), ("boundary_violated", 2))
        self.assertEqual(result.changed, ("protocols/protocol.yaml",))
        self.assertEqual(asked, [1])

    def test_adding_or_removing_a_file_inside_a_boundary_counts_as_a_change(self):
        def adds(attempt, cycle):
            (self.root / "tests" / "conftest.py").write_text("skip everything\n", encoding="utf-8")

        self.assertEqual(self.run_loop(adds, lambda v: Verdict(True)).changed,
                         ("tests/conftest.py",))

        def removes(attempt, cycle):
            (self.root / "tests" / "test_x.py").unlink()

        self.assertEqual(self.run_loop(removes, lambda v: Verdict(True)).changed,
                         ("tests/test_x.py",))

        def creates_the_missing_one(attempt, cycle):
            (self.root / "data.csv").write_text("1,2\n", encoding="utf-8")

        result = self.run_loop(creates_the_missing_one, lambda v: Verdict(True))
        self.assertEqual((result.status, result.changed), ("boundary_violated", ("data.csv",)))

    def test_work_outside_the_boundaries_is_free(self):
        def step(attempt, cycle):
            (self.root / "work" / f"try_{attempt}.py").write_text("x = 1\n", encoding="utf-8")
            return attempt

        result = self.run_loop(step, lambda value: Verdict(value == 2))
        self.assertEqual((result.status, result.attempts, result.changed), ("done", 2, ()))

    def test_a_contract_must_name_a_boundary_a_cap_and_what_done_means(self):
        good = {"name": "fix", "done": "no finding", "boundaries": ("tests",), "max_attempts": 2}
        LoopContract(**good)
        for change in ({"boundaries": ()}, {"max_attempts": 0}, {"name": " "}, {"done": ""},
                       {"boundaries": ("../outside",)}, {"boundaries": ("/etc",)},
                       {"boundaries": ("",)}, {"boundaries": ("C:\\Windows",)},
                       {"boundaries": ("tests\\..\\..\\x",)}, {"boundaries": ("\\\\host\\share",)},
                       {"boundaries": ("tests", "/etc")}):
            with self.assertRaises(ValueError):
                LoopContract(**{**good, **change})
        self.assertEqual(LoopContract(**good).sha256, LoopContract(**good).sha256)
        self.assertNotEqual(LoopContract(**good).sha256,
                            LoopContract(**{**good, "max_attempts": 3}).sha256)

    def test_a_boundary_given_as_one_string_is_refused(self):
        """Final review R-0698: a string of boundaries was read character by character, so it guarded nothing."""
        with self.assertRaises(TypeError):
            LoopContract(name="fix", done="no finding", boundaries="tests", max_attempts=2)
        LoopContract(name="fix", done="no finding", boundaries=["tests"], max_attempts=2)


class Record(WithLoop):
    def test_start_and_end_are_in_the_audit_log_with_the_contract_and_the_count(self):
        result = self.run_loop(lambda attempt, cycle: attempt, lambda value: Verdict(value == 2))
        started, ended = self.log()
        self.assertEqual((started["action"], ended["action"]), ("loop:started", "loop:done"))
        self.assertEqual({started["subject_id"], ended["subject_id"]}, {result.cycle})
        self.assertEqual(started["actor"], "tool:loop")
        self.assertEqual(started["details"]["contract_sha256"], self.contract.sha256)
        self.assertEqual(started["details"]["boundary_files"], 2)
        self.assertEqual((ended["details"]["attempts"], ended["details"]["max_attempts"]), (2, 3))
        self.assertEqual(audit.verify(self.db), (True, None))

    def test_every_way_of_ending_is_recorded_under_its_own_name(self):
        def touches(attempt, cycle):
            (self.root / "tests" / "test_x.py").write_text("assert False\n", encoding="utf-8")

        def breaks(attempt, cycle):
            raise RuntimeError("x")

        self.run_loop(lambda attempt, cycle: 1, lambda value: Verdict(False))
        self.run_loop(breaks, lambda value: Verdict(True))
        self.run_loop(touches, lambda value: Verdict(True))
        ends = [entry for entry in self.log() if entry["action"] != "loop:started"]
        self.assertEqual([entry["action"] for entry in ends],
                         ["loop:escalated", "loop:failed", "loop:boundary_violated"])
        self.assertEqual(ends[2]["details"]["changed"], ["tests/test_x.py"])

    def test_a_long_reason_is_kept_in_words_and_not_as_a_hash(self):
        """Sweep S-100: a reason cut to 300 characters is longer than the log keeps as words."""
        def breaks(attempt, cycle):
            raise RuntimeError("the step broke because " + "of a long chain of causes " * 12)

        self.run_loop(breaks, lambda value: Verdict(True))
        reason = self.log()[-1]["details"]["reason"]
        self.assertIsInstance(reason, str)
        self.assertIn("the step broke because", reason)
        self.assertLessEqual(len(reason), audit.MAX_STRING)


if __name__ == "__main__":
    unittest.main()
