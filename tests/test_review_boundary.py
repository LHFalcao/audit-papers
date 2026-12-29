"""The checklist on the boundary between training and test, and the failure scenario of a finding.

The boundary rule is narrow on purpose: a target shifted forward and a positional cut that
gives training everything before a position and test everything from it. It reads no
hand-written windowing and no cut made by date; what it misses is listed in the tests.
"""

import unittest

from _util import ROOT

from auditpapers import contracts
from auditpapers.agents import reviewer
from auditpapers.review import benchmark, checklist

CASES = ROOT / "benchmarks" / "reviewer_v0" / "cases"
SPEC = {"lookback": 336, "horizon": 96}
TABULAR = '''import pandas as pd
df = pd.read_csv("ETTh1.csv")
df["lag_1"] = df["OT"].shift(1)
df["target"] = df["OT"].shift(-96)
df = df.dropna()
cut = int(len(df) * 0.7)
train, test = df.iloc[:cut], df.iloc[cut:]
'''


def case(name: str) -> str:
    return (CASES / name).read_text(encoding="utf-8")


def found(code: str) -> list[tuple[str, int]]:
    return [(f.rule, f.line) for f in checklist.review(code, SPEC)]


class Boundary(unittest.TestCase):
    def test_the_case_without_the_gap_is_found_on_its_line(self):
        findings = checklist.review(case("b31_target_shift_no_gap.py"), SPEC)
        self.assertEqual([(f.rule, f.category, f.severity, f.line) for f in findings],
                         [("TS012", "boundary_leak", "critical", 14)])

    def test_the_cases_with_the_gap_are_not(self):
        self.assertEqual(found(case("c03_clean_target_shift.py")), [])
        self.assertEqual(found(case("b05_negative_shift_feature.py")), [("TS003", 9)])

    def test_a_target_shifted_by_a_number_and_cut_at_one_position(self):
        self.assertEqual(found(TABULAR), [("TS012", 7)])
        self.assertEqual(found(TABULAR.replace("df.iloc[:cut]", "df.iloc[:cut - 96]")), [])

    def test_a_target_named_y(self):
        code = TABULAR.replace('df["target"] = ', "y = ").replace(
            "train, test = df.iloc[:cut], df.iloc[cut:]", "y_train, y_test = y[:cut], y[cut:]")
        self.assertEqual(found(code), [("TS012", 7)])

    def test_a_column_whose_name_only_starts_with_y_is_not_the_target(self):
        """Final review R-0865: any column whose name began with 'y' was read as the target, so
        `df['year_ahead']` filled with a future value was no future feature (TS003)."""
        for column in ("year_ahead", "yield"):
            with self.subTest(column=column):
                code = TABULAR.replace('df["target"] = df["OT"].shift(-96)', f'df["{column}"] = df["OT"].shift(-1)')
                self.assertEqual(found(code), [("TS003", 4)])
        for column in ("y", "y+1", "y_next", "y1"):
            with self.subTest(column=column):
                self.assertEqual(found(TABULAR.replace('df["target"]', f'df["{column}"]')), [("TS012", 7)])

    def test_two_statements_and_a_horizon_by_name(self):
        code = TABULAR.replace("shift(-96)", "shift(-horizon)").replace(
            "train, test = df.iloc[:cut], df.iloc[cut:]", "train = df.iloc[:cut]\ntest = df.iloc[cut:]")
        self.assertEqual(found(code), [("TS012", 7)])

    def test_no_target_shifted_forward_no_finding(self):
        self.assertEqual(found(TABULAR.replace('df["target"] = df["OT"].shift(-96)\n', "")), [])
        self.assertEqual(found(TABULAR.replace("shift(-96)", "shift(96)")), [])

    def test_an_input_shifted_forward_is_the_other_rule(self):
        code = TABULAR.replace('df["target"] = df["OT"].shift(-96)', 'df["ahead"] = df["OT"].shift(-96)')
        self.assertEqual(found(code), [("TS003", 4)])

    def test_what_the_rule_does_not_see(self):
        # Two names for one position, and a cut that is not a pair of slices: no finding.
        other_name = TABULAR.replace("df.iloc[cut:]", "df.iloc[start:]").replace(
            "cut = int(len(df) * 0.7)", "cut = start = int(len(df) * 0.7)")
        self.assertEqual(found(other_name), [])
        by_date = TABULAR.replace("train, test = df.iloc[:cut], df.iloc[cut:]",
                                  'train, test = df[df["date"] < "2017-06-26"], df[df["date"] >= "2017-06-26"]')
        self.assertEqual(found(by_date), [])

    def test_the_public_cases_have_no_critical_miss_and_no_false_alarm(self):
        dev = benchmark.evaluate(benchmark.checklist_reviewer)["dev"]
        self.assertEqual(dev["critical_misses"], [])
        self.assertEqual(dev["false_positives_on_clean"], 0)


class FailureScenario(unittest.TestCase):
    """ADR-044, item 1: a finding says in which situation the defect gives a wrong result."""

    def test_every_finding_of_the_checklist_on_the_public_cases_has_one(self):
        count = 0
        for path in sorted(CASES.glob("*.py")):
            for finding in checklist.review(path.read_text(encoding="utf-8"), SPEC):
                count += 1
                self.assertGreater(len(finding.failure_scenario), 20, f"{path.name}: {finding.rule}")
                self.assertNotEqual(finding.failure_scenario, finding.message)
        self.assertGreaterEqual(count, 10)

    def test_every_rule_of_the_checklist_has_one(self):
        for rule in ("TS000", "TS001", "TS002", "TS003", "TS004", "TS005", "TS006", "TS007", "TS008",
                     "TS009", "TS010", "TS011", "TS012"):
            self.assertGreater(len(checklist.SCENARIOS[rule]), 20, rule)

    def test_the_boundary_scenario_names_the_horizon_of_the_specification(self):
        finding = checklist.review(TABULAR, SPEC)[0]
        self.assertIn("96", finding.failure_scenario)

    def test_the_contract_refuses_a_finding_without_one(self):
        bare = {"rule": "R", "severity": "critical", "line": 3, "message": "m"}
        self.assertTrue(contracts.errors_for("review_report", {"verdict": "fail", "findings": [bare]}))
        empty = {**bare, "failure_scenario": ""}
        self.assertTrue(contracts.errors_for("review_report", {"verdict": "fail", "findings": [empty]}))
        whole = {**bare, "failure_scenario": "with a cut at 70% the scaler sees the test rows"}
        self.assertEqual(contracts.errors_for("review_report", {"verdict": "fail", "findings": [whole]}), [])

    def test_the_report_of_the_reviewer_holds_to_the_contract(self):
        code = TABULAR + "import subprocess\n"
        report = reviewer.review(SPEC, code, task=SPEC)["report"]
        self.assertEqual(contracts.errors_for("review_report", report), [])
        self.assertEqual({f["rule"] for f in report["findings"]}, {"TS012", "SEC001"})
        self.assertTrue(all(f["failure_scenario"] for f in report["findings"]))

    def test_the_role_names_the_category_and_asks_for_the_scenario(self):
        text = (ROOT / "src" / "auditpapers" / "roles" / "reviewer.yaml").read_text(encoding="utf-8")
        self.assertIn("boundary_leak", text)
        self.assertIn("failure_scenario", text)


if __name__ == "__main__":
    unittest.main()
