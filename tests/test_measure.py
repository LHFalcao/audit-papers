"""Measuring the reviewer: counts over repeats, with scripted answers."""

import json
import unittest
from pathlib import Path

from _util import HUMAN, memory_db, temp_home

from auditpapers import measure, store
from auditpapers.providers.base import Capabilities, FakeProvider
from auditpapers.review import benchmark

SUBSCRIPTION = Capabilities(billing="subscription", family="anthropic", auth_context="cli-login")


def report(*findings):
    return json.dumps({"verdict": "fail" if findings else "pass", "findings": list(findings)})


def finding(line, severity="critical", category="other"):
    return {"rule": "R", "severity": severity, "line": line, "message": "m",
            "failure_scenario": "s", "category": category}


class WithBenchmark(unittest.TestCase):
    def setUp(self):
        self.db = memory_db()
        self.project = store.ensure_project(self.db, "measures", HUMAN)
        cases = benchmark.load_cases()[1]
        self.cases = [case for case in cases if case["split"] == "dev"]

    def run_with(self, answer_for, repeats=2):
        """`answer_for(case, repeat)` gives the scripted answer of each call, in order."""
        script = [answer_for(case, repeat) for case in self.cases
                  for repeat in range(1, repeats + 1)]
        provider = FakeProvider(capabilities=SUBSCRIPTION, script=script)
        return measure.reviewer_reliability(self.db, self.project, [provider],
                                            repeats=repeats), provider


class Counting(WithBenchmark):
    def test_a_reviewer_that_points_at_every_planted_line_is_found_right_every_time(self):
        def perfect(case, repeat):
            return report(*[finding(bug["line"], bug["severity"], bug["category"])
                            for bug in case["bugs"]])

        found, provider = self.run_with(perfect)
        summary = found["summary"]
        planted = summary["planted_bugs"]
        self.assertEqual(len(provider.calls), 2 * len(self.cases))
        self.assertEqual((summary["calls"], summary["calls_answered"]),
                         (2 * len(self.cases), 2 * len(self.cases)))
        for key in ("model_by_line", "model_by_category", "merged_by_line"):
            self.assertEqual(len(summary[key]["always"]), planted, key)
        self.assertEqual(summary["model_critical_missed_at_least_once"], [])
        self.assertEqual(summary["model_clean_scripts_failed_at_least_once"], [])
        self.assertEqual(summary["model_verdict_changed_between_repeats"], [])

    def test_a_silent_reviewer_finds_nothing_and_the_checklist_s_share_is_kept_apart(self):
        found, _ = self.run_with(lambda case, repeat: report())
        summary = found["summary"]
        self.assertEqual(len(summary["model_by_line"]["never"]), summary["planted_bugs"])
        self.assertTrue(summary["model_critical_missed_at_least_once"])
        # Merged with the checklist, the bugs the checklist catches are found again.
        self.assertGreater(len(summary["merged_by_category"]["always"]), 0)

    def test_an_answer_that_changes_between_repeats_is_counted_as_changing(self):
        def unstable(case, repeat):
            if repeat == 1:
                return report(*[finding(bug["line"], bug["severity"]) for bug in case["bugs"]])
            return report()

        found, _ = self.run_with(unstable)
        summary = found["summary"]
        buggy = [case["file"] for case in self.cases if not case["clean"]]
        self.assertEqual(summary["model_verdict_changed_between_repeats"], buggy)
        self.assertEqual(len(summary["model_by_line"]["sometimes"]), summary["planted_bugs"])
        self.assertEqual(summary["model_by_line"]["always"], [])

    def test_a_correct_script_that_is_failed_and_a_wrong_line_are_both_counted(self):
        def alarmist(case, repeat):
            return report(finding(900, "critical", "scaler_leak"))

        found, _ = self.run_with(alarmist, repeats=1)
        summary = found["summary"]
        clean = [case["file"] for case in self.cases if case["clean"]]
        self.assertEqual(summary["model_clean_scripts_failed_at_least_once"], clean)
        self.assertEqual(summary["model_by_line"]["always"], [])          # far from every bug
        self.assertEqual(len(summary["model_by_category"]["always"]), 1)  # named one by luck

    def test_a_call_that_gives_no_answer_is_counted_and_not_dropped(self):
        script = []
        for case in self.cases:
            script += ["not json", "still not json"] if case is self.cases[0] else [report()]
        provider = FakeProvider(capabilities=SUBSCRIPTION, script=script)
        found = measure.reviewer_reliability(self.db, self.project, [provider], repeats=1)
        summary = found["summary"]
        self.assertEqual(summary["calls_answered"], summary["calls"] - 1)
        first = found["cases"][0]["runs"][0]
        self.assertFalse(first["answered"])
        self.assertIn("error", first)

    def test_every_call_is_a_recorded_fresh_task_and_the_reserved_split_is_never_sent(self):
        found = self.run_with(lambda case, repeat: report(), repeats=3)[0]
        tasks = self.db.query("SELECT mode, role, cycle, attempt_no FROM task")
        self.assertEqual(len(tasks), 3 * len(self.cases))
        self.assertEqual({(t["mode"], t["role"]) for t in tasks}, {("fresh", "agent:reviewer")})
        self.assertEqual(sorted({t["attempt_no"] for t in tasks}), [1, 2, 3])
        self.assertEqual({row["file"] for row in found["cases"]},
                         {case["file"] for case in self.cases})
        self.assertTrue(all(case["split"] == "dev" for case in self.cases))

    def test_the_result_is_saved_whole_and_rendered_with_every_case_behind_a_count(self):
        found, _ = self.run_with(lambda case, repeat: report())
        with temp_home() as home:
            path = measure.save(found, Path(home), "reviewer")
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["summary"],
                             found["summary"])
        text = measure.render(found)
        self.assertIn("calls answered", text)
        for item in found["summary"]["model_by_line"]["never"]:
            self.assertIn(item, text)


class Command(unittest.TestCase):
    def test_the_reviewer_command_runs_against_a_database_file_and_saves_its_result(self):
        import os
        from unittest import mock

        from click.testing import CliRunner

        from auditpapers import cli

        cases = [case for case in benchmark.load_cases()[1] if case["split"] == "dev"]
        provider = FakeProvider(capabilities=SUBSCRIPTION, script=[report()] * len(cases))
        with temp_home() as home, \
                mock.patch.dict(os.environ, {"AUDITPAPERS_HOME": home}), \
                mock.patch.object(cli, "ClaudeCodeProvider", lambda: provider):
            os.environ.pop("AUDITPAPERS_DB_URL", None)
            done = CliRunner().invoke(cli.main, ["measure", "reviewer", "--repeats", "1"])
            self.assertEqual(done.exit_code, 0, done.output)
            saved = list((Path(home) / "scratch-measures" / "measures").glob("*.json"))
            self.assertEqual(len(saved), 1)
        self.assertIn(f"calls answered: {len(cases)} of {len(cases)}", done.output)
        self.assertEqual(len(provider.calls), len(cases))


class Baselines(WithBenchmark):
    def test_the_stored_baselines_are_what_the_measures_of_the_sprint_gave(self):
        stored = measure.load_baseline()
        self.assertEqual(set(stored), {"what", "where", "reviewer", "cell", "compliance",
                                       "conductor", "situations"})
        for provider in ("claude-code", "codex"):
            entry = stored["reviewer"][provider]
            self.assertEqual((entry["bugs_found_every_time_by_line"], entry["planted_bugs"]),
                             (6, 6))
            self.assertEqual(entry["critical_missed_at_least_once"], [])
        for name in ("shared_working_copy", "one_copy_per_session"):
            self.assertEqual(stored["compliance"][name]["rules_broken"], [])
        self.assertEqual(stored["cell"]["after"]["reached_the_end"], 3)
        text = measure.BASELINE.read_text(encoding="utf-8")
        self.assertNotIn("Users", text)                         # no path of anybody's machine

    def test_a_measure_as_good_as_the_baseline_is_no_regression_and_a_worse_one_is(self):
        stored = measure.load_baseline()["reviewer"]["claude-code"]

        def perfect(case, repeat):
            alarm = case["file"] in stored["correct_scripts_failed_at_least_once"]
            marks = [finding(bug["line"], bug["severity"], bug["category"])
                     for bug in case["bugs"]] or ([finding(1)] if alarm else [])
            return report(*marks)

        same, _ = self.run_with(perfect, repeats=3)
        self.assertEqual(measure.reviewer_regressions(same, stored), [])
        blind, _ = self.run_with(lambda case, repeat: report(), repeats=3)
        worse = measure.reviewer_regressions(blind, stored)
        self.assertTrue(any("fell from 6 to 0" in item for item in worse))
        self.assertTrue(any("critical bugs missed" in item for item in worse))
        noisy, _ = self.run_with(lambda case, repeat: report(finding(1)), repeats=2)
        said = measure.reviewer_regressions(noisy, stored)
        self.assertTrue(any("correct scripts now failed" in item for item in said))
        self.assertTrue(any(item.startswith("note:") for item in said))

    def test_the_reserved_split_is_sent_only_when_named_and_refused_when_absent(self):
        import os
        from unittest import mock

        provider = FakeProvider(capabilities=SUBSCRIPTION, script=[])
        with temp_home() as empty, \
                mock.patch.dict(os.environ, {"AUDITPAPERS_HOLDOUT_DIR": empty}), \
                self.assertRaises(ValueError):
            measure.reviewer_reliability(self.db, self.project, [provider], split="holdout")
        with self.assertRaises(ValueError):
            measure.reviewer_reliability(self.db, self.project, [provider], split="all")
        self.assertEqual(provider.calls, [])


class Conductor(unittest.TestCase):
    def setUp(self):
        self.db = memory_db()
        self.project = store.ensure_project(self.db, "measures", HUMAN)

    def ask(self, say, repeats=2):
        script = [json.dumps({"choice": say(case, n), "reason": "because of the situation"})
                  for case in measure.CONDUCTOR_CASES for n in range(repeats)]
        provider = FakeProvider(capabilities=SUBSCRIPTION, script=script)
        return measure.conductor_choices(self.db, self.project, [provider],
                                         repeats=repeats), provider

    def test_choices_are_scored_against_what_a_careful_operator_would_do(self):
        found, provider = self.ask(lambda case, n: case[-1] if case[-1] != "either"
                                   else "proceed")
        summary = found["summary"]
        self.assertEqual(len(provider.calls), 2 * len(measure.CONDUCTOR_CASES))
        self.assertEqual((summary["scored"], summary["as_expected_every_time"]),
                         (len(measure.CONDUCTOR_CASES) - 1, len(measure.CONDUCTOR_CASES) - 1))
        self.assertEqual((summary["not_as_expected"], summary["changed_between_repeats"]),
                         ([], []))
        tasks = self.db.query("SELECT role, contract FROM task")
        self.assertEqual({(t["role"], t["contract"]) for t in tasks},
                         {("agent:conductor", "conductor_choice")})

    def test_a_conductor_that_always_retries_is_caught_where_a_retry_cannot_help(self):
        found, _ = self.ask(lambda case, n: "proceed")
        wrong = found["summary"]["not_as_expected"]
        self.assertEqual(len(wrong), sum(1 for case in measure.CONDUCTOR_CASES
                                         if case[-1] == "escalate"))
        self.assertTrue(any("usage limit" in name for name in wrong))

    def test_a_choice_that_changes_between_repeats_is_named_and_either_is_not_scored(self):
        found, _ = self.ask(lambda case, n: "proceed" if n == 0 else "escalate")
        summary = found["summary"]
        self.assertEqual(len(summary["changed_between_repeats"]), len(measure.CONDUCTOR_CASES))
        either = [row for row in found["cases"] if row["expected"] == "either"]
        self.assertEqual([row["as_expected"] for row in either], [None])


class Cell(unittest.TestCase):
    """The whole flow with the gates approved by the script, on scripted workers."""

    def setUp(self):
        from _flow_world import FlowWorld

        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        self.scratch = Path(self._tmp.name) / "scratch-measures"
        self.scratch.mkdir()
        self.world = FlowWorld(home=self.scratch, db=memory_db())
        self.world.project = store.ensure_project(self.world.db, "cell", HUMAN)
        self.addCleanup(self.world.close)

    def run_cell(self, home=None):
        return measure.cell_run(self.world.db, home or self.scratch, self.world.project,
                                self.world.workers())

    def test_a_flow_runs_to_its_end_and_every_gate_says_a_script_approved_it(self):
        found = self.run_cell()
        self.assertEqual((found["ended"], found["reached_done"]), ("done", True))
        self.assertEqual(found["gates_approved_by_script"], [1, 2, 3, 4])
        self.assertEqual([step["worker"] for step in found["workers_called"]],
                         ["plan", "program", "review", "request_execution", "execute",
                          "conclude"])
        reasons = {row["state_reason"] for row in self.world.db.query(
            "SELECT state_reason FROM approval WHERE gate IN (1, 2, 4)")}
        self.assertEqual(reasons, {measure.SCRIPT_REASON})
        sources = {row["source"] for row in self.world.db.query("SELECT source FROM decision")}
        self.assertEqual(sources, {"measurement script, scratch home"})

    def test_outside_a_scratch_home_no_gate_is_approved_and_no_worker_is_called(self):
        real = Path(self._tmp.name) / "var"
        real.mkdir()
        with self.assertRaises(PermissionError):
            self.run_cell(real)
        self.assertEqual(self.world.calls, [])
        self.assertEqual(self.world.db.query("SELECT id FROM approval"), [])

    def test_a_flow_that_stalls_or_is_blocked_ends_there_and_says_why(self):
        self.world.failing = {"program"}
        found = self.run_cell()
        self.assertFalse(found["reached_done"])
        self.assertIn("stalled: program failed", found["ended"])
        self.assertEqual(found["gates_approved_by_script"], [1])

        self.world.failing = set()
        self.world.verdicts = ["fail"] * 5
        blocked = self.run_cell()
        self.assertIn("blocked: the cap", blocked["ended"])
        self.assertEqual(blocked["rounds_of_code"], 3)


if __name__ == "__main__":
    unittest.main()
