"""Audit of the split boundary in three benchmark cases (ADR-039).

Both reviewer families failed the former `c03_clean_target_shift.py`, labelled correct:
its last training labels were values of the test period. The rule since v0.1 of the
benchmark: no training label is later than the first forecast origin of the test period.
Code says here what is true of each case under that rule:

  b31   the former c03, kept as a case of the defect      96 such labels
  b05   the same split, with a gap of the horizon         none
  c03   rewritten: the gap, a lookback of 336, 96 steps   none

The cases are data and are never executed. For b31 and b05 the columns, the shifts and
the cut are read from the syntax tree; for c03 the statements that build its frames are
compared word for word with the ones rebuilt below. The rebuilding uses made-up series
whose value is the number of its own row, so a label says which row it was taken from.
A case that no longer has the statements read here fails the audit instead of passing it.
"""

import ast
import re
import unittest

import numpy as np
import pandas as pd
from _util import ROOT

from auditpapers.data.windows import Split
from auditpapers.leakage import check_split

CASES = ROOT / "benchmarks" / "reviewer_v0" / "cases"
B31, B05, C03 = "b31_target_shift_no_gap.py", "b05_negative_shift_feature.py", "c03_clean_target_shift.py"
LOOKBACK, HORIZON = 336, 96
ROWS = 17_420            # as many as ETTh1 has
SPLIT = re.compile(r"\(?train, test\)? = \(df\.iloc\[:cut(?: - (\d+))?\], df\.iloc\[cut:\]\)")
READ = "df = pd.read_csv('ETTh1.csv', parse_dates=['date'])"
C03_FRAMES = [
    "(seq_len, pred_len) = (336, 96)",
    READ,
    "lags = pd.concat({f'lag_{k}': df['OT'].shift(k) for k in range(seq_len)}, axis=1)",
    "targets = pd.concat({f'target_{k}': df['OT'].shift(-k) for k in range(1, pred_len + 1)}, axis=1)",
    "rows = lags.notna().all(axis=1) & targets.notna().all(axis=1)",
    "(lags, targets) = (lags[rows], targets[rows])",
    "cut = int(len(lags) * 0.7)",
    "(x_train, y_train) = (lags.iloc[:cut - pred_len], targets.iloc[:cut - pred_len])",
    "(x_test, y_test) = (lags.iloc[cut:], targets.iloc[cut:])",
]


def _same(text):
    """A statement as this version of Python writes it back (they differ on brackets)."""
    return ast.unparse(ast.parse(text))


def _statements(name):
    return [ast.unparse(node) for node in ast.parse((CASES / name).read_text(encoding="utf-8")).body]


def _binding(statements, names):
    """The statements that bind one of these plain names: any of them could move the split."""
    def bound(text):
        return {node.id for node in ast.walk(ast.parse(text))
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
    return [text for text in statements if names & bound(text)]


def series():
    rows = np.arange(ROWS, dtype=float)
    return {"OT": rows, "HUFL": rows.copy()}


# --- b31 and b05: one row per forecast origin, one label per row ---------------

def read_tabular(name):
    """The columns a case builds, its features, the share of rows it trains on and its gap."""
    columns, features, share = {}, None, None
    for node in ast.parse((CASES / name).read_text(encoding="utf-8")).body:
        match node:
            case ast.Assign(targets=[ast.Subscript(value=ast.Name("df"), slice=ast.Constant(column))],
                            value=ast.Call(func=ast.Attribute(
                                value=ast.Subscript(value=ast.Name("df"), slice=ast.Constant(source)),
                                attr="shift"), args=[amount], keywords=[])):
                columns[column] = ("shift", source, ast.literal_eval(amount))
            case ast.Assign(targets=[ast.Subscript(value=ast.Name("df"), slice=ast.Constant(column))],
                            value=ast.Call(func=ast.Attribute(attr="mean", value=ast.Call(
                                func=ast.Attribute(
                                    value=ast.Subscript(value=ast.Name("df"), slice=ast.Constant(source)),
                                    attr="rolling"),
                                args=[], keywords=[ast.keyword("window", ast.Constant(width))])),
                                args=[], keywords=[])):
                columns[column] = ("rolling", source, width)
            case ast.Assign(targets=[ast.Name("features")], value=value):
                features = ast.literal_eval(value)
            case ast.Assign(targets=[ast.Name("cut")], value=ast.Call(
                    func=ast.Name("int"), args=[ast.BinOp(op=ast.Mult(), right=ast.Constant(found))])):
                share = found
    frames = _binding(_statements(name), {"df", "train", "test", "cut"})
    split = SPLIT.fullmatch(frames[-1]) if frames else None
    if frames[:-1] != [_same(text) for text in (READ, "df = df.dropna()", f"cut = int(len(df) * {share})")] or split is None:
        raise AssertionError(f"{name} builds its frames in another way: {frames}")
    if columns.get("target") != ("shift", "OT", -HORIZON):
        raise AssertionError(f"{name} changed: the audit no longer describes its target")
    unread = set(features) - set(columns) - {"hour"}     # the hour of the row itself
    if unread:
        raise AssertionError(f"{name} has features the audit cannot read: {sorted(unread)}")
    return columns, [feature for feature in features if feature != "hour"], share, int(split.group(1) or 0)


def build_tabular(case, raw, gap=None):
    """The case's frame, split as the case does it; `gap` puts another gap in place of its own."""
    columns, _, share, own_gap = case
    df = pd.DataFrame(raw)
    for name, (how, source, amount) in columns.items():
        df[name] = df[source].shift(amount) if how == "shift" else df[source].rolling(window=amount).mean()
    df = df.dropna()
    cut = int(len(df) * share)
    return df.iloc[:cut - (own_gap if gap is None else gap)], df.iloc[cut:]


def tabular_labels(name, gap=None):
    """The rows the labels were taken from, and the first forecast origin of the test."""
    train, test = build_tabular(read_tabular(name), series(), gap)
    return train["target"].to_numpy(), test["target"].to_numpy(), test.index[0]


# --- c03: one row per forecast origin, 336 inputs and 96 labels per row --------

def build_c03(raw, gap=None):
    """The frames of c03, built by the statements of C03_FRAMES."""
    if _binding(_statements(C03), {"seq_len", "pred_len", "df", "lags", "targets", "rows", "cut",
                                   "x_train", "y_train", "x_test", "y_test"}) != [_same(text) for text in C03_FRAMES]:
        raise AssertionError(f"{C03} builds its frames in another way")
    seq_len, pred_len = LOOKBACK, HORIZON
    df = pd.DataFrame(raw)
    lags = pd.concat({f"lag_{k}": df["OT"].shift(k) for k in range(seq_len)}, axis=1)
    targets = pd.concat({f"target_{k}": df["OT"].shift(-k) for k in range(1, pred_len + 1)}, axis=1)
    rows = lags.notna().all(axis=1) & targets.notna().all(axis=1)
    lags, targets = lags[rows], targets[rows]
    cut = int(len(lags) * 0.7)
    gap = pred_len if gap is None else gap
    return lags.iloc[:cut - gap], targets.iloc[:cut - gap], lags.iloc[cut:], targets.iloc[cut:]


class TheFormerC03(unittest.TestCase):
    """b31: what the reviewers pointed at, counted."""

    def test_its_last_96_training_labels_are_values_of_the_test_period(self):
        train, _, origin = tabular_labels(B31)
        self.assertEqual(int((train >= origin).sum()), HORIZON)
        # The value at the origin itself is known when the first forecast is made.
        self.assertEqual(int((train > origin).sum()), HORIZON - 1)

    def test_no_value_is_a_target_of_both_training_and_test(self):
        train, test, _ = tabular_labels(B31)
        self.assertEqual(np.intersect1d(train, test).size, 0)
        self.assertEqual(test.min(), train.max() + 1, "one range starts where the other ends")

    def test_the_split_check_of_the_project_accepts_its_target_ranges(self):
        # It compares target ranges and is not given the forecast origins. It asks for a
        # validation range, which the case has not: the last training targets stand in.
        train, test, _ = tabular_labels(B31)
        start, middle, end = int(train.min()), int(train.max()) + 1 - HORIZON, int(train.max()) + 1
        split = Split(train=(start, middle), val=(middle, end), test=(int(test.min()), int(test.max()) + 1))
        self.assertEqual(check_split(split, ROWS, lookback=LOOKBACK, horizon=HORIZON), [])

    def test_its_inputs_are_of_the_past_and_reach_back_24_rows(self):
        columns, features, _, gap = read_tabular(B31)
        self.assertEqual(gap, 0)
        self.assertEqual(max(amount if how == "shift" else amount - 1
                             for how, _, amount in (columns[feature] for feature in features)), 24)
        self.assertEqual(changed_features(B31), [])


class TheRule(unittest.TestCase):
    """No training label is later than the first forecast origin of the test period."""

    def test_b05_holds_to_it_and_one_row_less_of_gap_would_not(self):
        self.assertEqual(read_tabular(B05)[3], HORIZON)
        train, _, origin = tabular_labels(B05)
        self.assertEqual(int((train >= origin).sum()), 0)
        train, _, origin = tabular_labels(B05, gap=HORIZON - 1)
        self.assertEqual(int((train >= origin).sum()), 1)

    def test_b05_still_has_the_input_from_a_later_row_that_it_is_labelled_with(self):
        self.assertEqual(changed_features(B05), ["load_ahead"])

    def test_c03_holds_to_it_and_one_row_less_of_gap_would_not(self):
        _, y_train, x_test, _ = build_c03(series())
        origin = x_test.index[0]
        self.assertEqual(int((y_train.to_numpy() >= origin).sum()), 0)
        self.assertEqual(y_train.to_numpy().max(), origin - 1)
        _, y_train, x_test, _ = build_c03(series(), gap=HORIZON - 1)
        self.assertEqual(int((y_train.to_numpy() >= origin).any(axis=1).sum()), 1)

    def test_c03_has_the_window_of_the_specification(self):
        _, _, x_test, y_test = build_c03(series())
        origin = x_test.index[0]
        self.assertEqual(sorted(x_test.loc[origin]), list(range(origin - LOOKBACK + 1, origin + 1)))
        self.assertEqual(list(y_test.loc[origin]), list(range(origin + 1, origin + HORIZON + 1)))

    def test_no_input_of_c03_comes_from_a_later_row(self):
        before = build_c03(series())[2]
        origin = before.index[0]
        raw = series()
        raw["OT"][origin + 1:] += 1_000_000
        self.assertTrue(before.loc[origin].equals(build_c03(raw)[2].loc[origin]))


def changed_features(name):
    """Features at a forecast origin that move when only later rows are changed."""
    case = read_tabular(name)
    before = build_tabular(case, series())[1]
    origin = before.index[0]
    raw = series()
    for values in raw.values():
        values[origin + 1:] += 1_000_000
    after = build_tabular(case, raw)[1]
    return [feature for feature in case[1] if before.loc[origin, feature] != after.loc[origin, feature]]


if __name__ == "__main__":
    unittest.main()
