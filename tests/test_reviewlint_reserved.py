"""The reserved split of the reviewer benchmark stays unseen by whoever tunes the rules (P-15, ADR-049).

Every test here plants a FAKE reserved split in a temporary folder and points the benchmark at it;
the real reserved split is never read. What is checked: the benchmark and its regression gate run the
development split only; the owner's summary of the reserved split holds counts and shares, never a
file, a line or a category; a measure of the development split sends no reserved case; a measure of
the reserved split is printed as counts only.
"""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml
from _util import HUMAN, memory_db

from auditpapers import measure, store
from auditpapers.providers.base import Capabilities, FakeProvider
from auditpapers.review import benchmark

FAKE_BUGGY = "r01_fake_stacked_scaler.py"
FAKE_CLEAN = "r02_fake_clean.py"
FAKE_SNIPPET = "StandardScaler().fit(np.vstack([train_raw, test_raw]))"
FAKE_SCRIPT = f"""import numpy as np
from sklearn.preprocessing import StandardScaler

np.random.seed(3)
raw = np.load("series.npy")
train_raw, test_raw = raw[:800], raw[800:]

scaler = {FAKE_SNIPPET}
"""
SUBSCRIPTION = Capabilities(billing="subscription", family="anthropic", auth_context="cli-login")


def silent(code, spec):
    """A reviewer that finds nothing: every planted bug is missed."""
    return []


def sharp(code, spec):
    """A reviewer that finds the fake planted bug where it is, and nothing else."""
    return [{"rule": "X", "category": "scaler_leak", "severity": "critical", "line": number, "message": "m"}
            for number, line in enumerate(code.splitlines(), 1) if "vstack" in line]


def answer(*findings):
    return json.dumps({"verdict": "fail" if findings else "pass", "findings": list(findings)})


class FakeReserved(unittest.TestCase):
    """A reserved split of two made-up scripts, and its stored checklist result, in a temporary folder."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory(prefix="auditpapers-fake-reserved-")
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        (self.folder / "cases").mkdir()
        (self.folder / "cases" / FAKE_BUGGY).write_text(FAKE_SCRIPT, encoding="utf-8")
        (self.folder / "cases" / FAKE_CLEAN).write_text("x = 1\n", encoding="utf-8")
        labels = {"cases": [
            {"file": FAKE_BUGGY, "clean": False, "bugs": [
                {"category": "scaler_leak", "severity": "critical", "line": 8, "snippet": FAKE_SNIPPET}]},
            {"file": FAKE_CLEAN, "clean": True, "bugs": []}]}
        (self.folder / "labels.yaml").write_text(yaml.safe_dump(labels), encoding="utf-8")
        stored = {"cases": [
            {"file": FAKE_BUGGY, "split": "holdout", "clean": False,
             "findings": [{"rule": "X", "category": "scaler_leak", "severity": "critical", "line": 8}],
             "bugs": [{"category": "scaler_leak", "severity": "critical", "line": 8, "detected": True,
                       "localized": True}]},
            {"file": FAKE_CLEAN, "split": "holdout", "clean": True, "findings": [], "bugs": []}]}
        (self.folder / "baseline_checklist.json").write_text(json.dumps(stored), encoding="utf-8")
        patch = mock.patch.dict(os.environ, {"AUDITPAPERS_HOLDOUT_DIR": str(self.folder)})
        patch.start()
        self.addCleanup(patch.stop)
        self.assertTrue(benchmark.holdout_available())

    def assertNothingOfTheReservedCases(self, text: str):
        for revealing in (FAKE_BUGGY, FAKE_CLEAN, "r01_", "r02_", "vstack", "scaler_leak"):
            self.assertNotIn(revealing, text)


class TheFolder(unittest.TestCase):
    def test_an_empty_variable_keeps_the_default_folder_and_not_the_working_one(self):
        """Final review R-0856: an empty AUDITPAPERS_HOLDOUT_DIR made the working folder the
        reserved split."""
        with mock.patch.dict(os.environ):
            os.environ.pop("AUDITPAPERS_HOLDOUT_DIR", None)
            default = benchmark.holdout_dir()
            for empty in ("", "  "):
                with self.subTest(value=repr(empty)):
                    os.environ["AUDITPAPERS_HOLDOUT_DIR"] = empty
                    self.assertEqual(benchmark.holdout_dir(), default)
        self.assertEqual(default.name, "reviewer_holdout")


class TheBenchmark(FakeReserved):
    def test_cases_of_the_reserved_split_are_read_only_when_asked_for(self):
        _, cases = benchmark.load_cases()
        self.assertEqual({case["split"] for case in cases}, {"dev"})
        _, everything = benchmark.load_cases(reserved=True)
        self.assertEqual({case["file"] for case in everything if case["split"] == "holdout"},
                         {FAKE_BUGGY, FAKE_CLEAN})

    def test_the_benchmark_runs_the_development_split_only_and_prints_nothing_of_the_reserved_one(self):
        report = benchmark.evaluate(silent)
        self.assertEqual({case["split"] for case in report["cases"]}, {"dev"})
        self.assertEqual(set(report), {"dev", "cases"})
        text = benchmark.render(report)
        self.assertIn("critical miss: b01_scaler_full_sklearn.py:13 (scaler_leak)", text)   # public: listed
        self.assertNothingOfTheReservedCases(text.replace("b01_scaler_full_sklearn.py:13 (scaler_leak)", ""))
        self.assertIn("reserved split not present", text)

    def test_the_regression_gate_compares_the_development_split_only(self):
        baseline = benchmark.load_baseline()
        self.assertEqual({case["file"] for case in baseline["cases"]} & {FAKE_BUGGY, FAKE_CLEAN}, set())
        said = benchmark.compare_with_baseline(benchmark.evaluate(silent), baseline)
        self.assertTrue(said)                                  # the public bugs are missed: regressions
        self.assertNothingOfTheReservedCases(" ".join(said).replace("(scaler_leak)", ""))


class TheOwnersSummary(FakeReserved):
    def test_it_holds_counts_and_shares_and_no_file_line_or_category(self):
        summary = benchmark.reserved_summary(silent)
        self.assertEqual((summary["scripts"], summary["clean_scripts"], summary["planted_bugs"]), (2, 1, 1))
        self.assertEqual((summary["detected"], summary["recall"], summary["critical_miss_count"]), (0, 0.0, 1))
        self.assertEqual(summary["verdict"], "fail: critical leak missed")
        self.assertEqual(summary["detected_before_and_missed_now"], 1)
        text = benchmark.render_reserved(summary)
        self.assertIn("critical misses=1", text)
        self.assertNothingOfTheReservedCases(json.dumps(summary, sort_keys=True))
        self.assertNothingOfTheReservedCases(text)

    def test_a_reviewer_that_finds_the_reserved_bug_shows_in_the_counts(self):
        summary = benchmark.reserved_summary(sharp)
        self.assertEqual((summary["detected"], summary["recall"], summary["critical_miss_count"]), (1, 1.0, 0))
        self.assertEqual((summary["verdict"], summary["detected_before_and_missed_now"]), ("pass", 0))
        self.assertEqual(summary["false_positives_on_clean"], 0)

    def test_without_the_reserved_split_there_is_nothing_to_summarize(self):
        with tempfile.TemporaryDirectory() as empty, mock.patch.dict(os.environ, {"AUDITPAPERS_HOLDOUT_DIR": empty}), \
                self.assertRaises(ValueError):
            benchmark.reserved_summary(silent)


class TheMeasure(FakeReserved):
    def setUp(self):
        super().setUp()
        self.db = memory_db()
        self.addCleanup(self.db.close)
        self.project = store.ensure_project(self.db, "measures", HUMAN)

    def test_a_measure_of_the_development_split_sends_no_reserved_case(self):
        dev = [case for case in benchmark.load_cases()[1] if case["split"] == "dev"]
        provider = FakeProvider(capabilities=SUBSCRIPTION, script=[answer()] * len(dev))
        found = measure.reviewer_reliability(self.db, self.project, [provider], repeats=1)
        self.assertEqual(len(provider.calls), len(dev))
        self.assertFalse(any("vstack" in prompt for prompt in provider.calls))
        self.assertEqual({row["file"] for row in found["cases"]}, {case["file"] for case in dev})

    def test_a_measure_of_the_reserved_split_is_printed_as_counts_only(self):
        provider = FakeProvider(capabilities=SUBSCRIPTION, script=[answer()] * 2)
        found = measure.reviewer_reliability(self.db, self.project, [provider], repeats=1, split="holdout")
        self.assertEqual({row["file"] for row in found["cases"]}, {FAKE_BUGGY, FAKE_CLEAN})   # saved whole
        text = measure.render(found)
        self.assertIn("critical bug missed: 1", text)
        self.assertNothingOfTheReservedCases(text)


if __name__ == "__main__":
    unittest.main()
