"""Audit of the split boundary in three benchmark cases (ADR-039).

Both reviewer families failed the former `c03_clean_target_shift.py`, labelled correct:
its last training labels were values of the test period. The rule since v0.1 of the
benchmark: no training label is later than the first forecast origin of the test period.
Since v0.2 the three cases are one script, a lookback of 336 and 96 steps as the
specification has them, and each of the two defective ones differs from the correct one
by a single statement. Code says here what is true of each case under the rule:

  c03   the gap of the horizon between training and test      no such label
  b31   the same script without the gap                       96 training rows have one
  b05   the gap, and one input taken from the next row        no such label

The cases are data and are never executed. The statements that build the frames of a
case are compared word for word with the ones rebuilt below. The rebuilding uses made-up
series whose value is the number of its own row, so a label says which row it was taken
from. A case that no longer has the statements read here fails the audit instead of
passing it.
"""

import ast
import unittest

import numpy as np
import pandas as pd
from _util import ROOT

CASES = ROOT / "benchmarks" / "reviewer_v0" / "cases"
B31, B05, C03 = "b31_target_shift_no_gap.py", "b05_negative_shift_feature.py", "c03_clean_target_shift.py"
LOOKBACK, HORIZON = 336, 96
ROWS = 17_420            # as many as ETTh1 has
NAMES = {"seq_len", "pred_len", "df", "lags", "targets", "rows", "cut", "x_train", "y_train", "x_test", "y_test"}
LAGS = "lags = pd.concat({f'lag_{k}': df['OT'].shift(k) for k in range(seq_len)}, axis=1)"
AHEAD = "lags['load_ahead'] = df['HUFL'].shift(-1)"
TRAIN = "(x_train, y_train) = (lags.iloc[:cut - pred_len], targets.iloc[:cut - pred_len])"
NO_GAP = "(x_train, y_train) = (lags.iloc[:cut], targets.iloc[:cut])"
C03_FRAMES = [
    "(seq_len, pred_len) = (336, 96)",
    "df = pd.read_csv('ETTh1.csv', parse_dates=['date'])",
    LAGS,
    "targets = pd.concat({f'target_{k}': df['OT'].shift(-k) for k in range(1, pred_len + 1)}, axis=1)",
    "rows = lags.notna().all(axis=1) & targets.notna().all(axis=1)",
    "(lags, targets) = (lags[rows], targets[rows])",
    "cut = int(len(lags) * 0.7)",
    TRAIN,
    "(x_test, y_test) = (lags.iloc[cut:], targets.iloc[cut:])",
]
FRAMES = {
    C03: C03_FRAMES,
    B31: [NO_GAP if text == TRAIN else text for text in C03_FRAMES],
    B05: [text for frame in C03_FRAMES for text in ((frame, AHEAD) if frame == LAGS else (frame,))],
}


def _same(text):
    """A statement as this version of Python writes it back (they differ on brackets)."""
    return ast.unparse(ast.parse(text))


def _statements(name):
    return [ast.unparse(node) for node in ast.parse((CASES / name).read_text(encoding="utf-8")).body]


def _binding(statements, names):
    """The statements that bind one of these names or a column of one: any could move the split."""
    def bound(text):
        found = set()
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                found.add(node.id)
            elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store) \
                    and isinstance(node.value, ast.Name):
                found.add(node.value.id)
        return found
    return [text for text in statements if names & bound(text)]


def series():
    rows = np.arange(ROWS, dtype=float)
    return {"OT": rows, "HUFL": rows.copy()}


def build(name, raw, gap=None):
    """The frames of a case, built by the statements of FRAMES; `gap` puts another gap in place of its own."""
    if _binding(_statements(name), NAMES) != [_same(text) for text in FRAMES[name]]:
        raise AssertionError(f"{name} builds its frames in another way")
    seq_len, pred_len = LOOKBACK, HORIZON
    df = pd.DataFrame(raw)
    lags = pd.concat({f"lag_{k}": df["OT"].shift(k) for k in range(seq_len)}, axis=1)
    if name == B05:
        lags["load_ahead"] = df["HUFL"].shift(-1)
    targets = pd.concat({f"target_{k}": df["OT"].shift(-k) for k in range(1, pred_len + 1)}, axis=1)
    rows = lags.notna().all(axis=1) & targets.notna().all(axis=1)
    lags, targets = lags[rows], targets[rows]
    cut = int(len(lags) * 0.7)
    if gap is None:
        gap = 0 if name == B31 else pred_len
    return lags.iloc[:cut - gap], targets.iloc[:cut - gap], lags.iloc[cut:], targets.iloc[cut:]


def rows_with_a_label_from(name, first, gap=None):
    """Training rows that carry a label taken from row `first` of the test origin or later."""
    _, y_train, x_test, _ = build(name, series(), gap)
    origin = x_test.index[0]
    return int((y_train.to_numpy() >= origin + first).any(axis=1).sum())


def changed_inputs(name):
    """Inputs at the first forecast origin of the test that move when only later rows are changed."""
    before = build(name, series())[2]
    origin = before.index[0]
    raw = series()
    for values in raw.values():
        values[origin + 1:] += 1_000_000
    after = build(name, raw)[2]
    return [column for column in before.columns if before.loc[origin, column] != after.loc[origin, column]]


class OneScriptThreeTimes(unittest.TestCase):
    def test_each_defective_case_differs_from_the_correct_one_by_one_statement(self):
        correct = _statements(C03)
        self.assertEqual([text for text in _statements(B05) if text not in correct], [_same(AHEAD)])
        self.assertEqual(len(_statements(B05)), len(correct) + 1)
        self.assertEqual([text for text in _statements(B31) if text not in correct], [_same(NO_GAP)])
        self.assertEqual([text for text in correct if text not in _statements(B31)], [_same(TRAIN)])

    def test_every_case_has_the_window_of_the_specification(self):
        for name in (C03, B31, B05):
            _, _, x_test, y_test = build(name, series())
            origin = x_test.index[0]
            lags = x_test[[column for column in x_test.columns if column.startswith("lag_")]]
            self.assertEqual(sorted(lags.loc[origin]), list(range(origin - LOOKBACK + 1, origin + 1)), name)
            self.assertEqual(list(y_test.loc[origin]), list(range(origin + 1, origin + HORIZON + 1)), name)


class TheCaseWithoutTheGap(unittest.TestCase):
    """b31: what the reviewers pointed at in the former c03, counted in the script of today."""

    def test_96_training_rows_carry_a_label_of_the_test_period(self):
        self.assertEqual(rows_with_a_label_from(B31, 0), HORIZON)
        # The value at the origin itself is known when the first forecast is made.
        self.assertEqual(rows_with_a_label_from(B31, 1), HORIZON - 1)

    def test_its_inputs_are_of_the_past(self):
        self.assertEqual(changed_inputs(B31), [])


class TheRule(unittest.TestCase):
    """No training label is later than the first forecast origin of the test period."""

    def test_c03_and_b05_hold_to_it_and_one_row_less_of_gap_would_not(self):
        for name in (C03, B05):
            _, y_train, x_test, _ = build(name, series())
            self.assertEqual(y_train.to_numpy().max(), x_test.index[0] - 1, name)
            self.assertEqual(rows_with_a_label_from(name, 0), 0, name)
            self.assertEqual(rows_with_a_label_from(name, 0, gap=HORIZON - 1), 1, name)

    def test_b05_still_has_the_input_from_a_later_row_that_it_is_labelled_with(self):
        self.assertEqual(changed_inputs(B05), ["load_ahead"])

    def test_no_input_of_c03_comes_from_a_later_row(self):
        self.assertEqual(changed_inputs(C03), [])


if __name__ == "__main__":
    unittest.main()
