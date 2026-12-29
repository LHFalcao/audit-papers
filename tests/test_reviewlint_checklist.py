"""The checklist on spellings it misread: false alarms on correct model code, and the same defect
written in other syntax.

P5: interpolation reads the next observation whatever its `limit_direction`; carrying the
last value forward does not. P2: correct model code written to the harness interface (ADR-028)
was failed for names, not for what it does. P6: keyword arguments, tuple and annotated
assignments, and a fit on stacked training and test rows. Each script here is data, parsed and
never run; the false-alarm variants live here and not in the benchmark, so the counts of its
development split do not move (O1 is the place for a second table).
"""

import unittest

from _util import ROOT

from auditpapers.agents import reviewer
from auditpapers.review import benchmark, checklist

CASES = ROOT / "benchmarks" / "reviewer_v0" / "cases"
SPEC = {"lookback": 336, "horizon": 96}


def case(name: str) -> str:
    return (CASES / name).read_text(encoding="utf-8")


def found(code: str, spec=None) -> list[tuple[str, int]]:
    return [(f.rule, f.line) for f in checklist.review(code, SPEC if spec is None else spec)]


def rules(code: str) -> set[str]:
    return {rule for rule, _ in found(code)}


B07 = case("b07_bfill.py")                       # line 8: df = df.bfill()


class Interpolation(unittest.TestCase):
    """P5: `limit_direction` says which gaps are filled, not from which side."""

    def interpolated(self, arguments: str) -> list[tuple[str, int]]:
        return found(B07.replace("df = df.bfill()", f"df = df.interpolate({arguments})"))

    def test_interpolation_that_reads_the_next_observation_is_found_whatever_its_direction(self):
        for arguments in ("", "limit_direction='forward'", "method='linear', limit_direction='forward'",
                          "method='time', limit_direction='forward'", "limit_direction='backward'",
                          "limit_direction='both'", "limit_area='inside'", "method='nearest'",
                          "limit_area='outside', limit_direction='both'", "method=chosen"):
            with self.subTest(arguments=arguments):
                self.assertEqual(self.interpolated(arguments), [("TS003", 8)])

    def test_carrying_the_last_value_forward_is_not_a_future_feature(self):
        for arguments in ("method='pad'", "method='ffill'", "limit_area='outside'",
                          "limit_area='outside', limit_direction='forward'"):
            with self.subTest(arguments=arguments):
                self.assertEqual(self.interpolated(arguments), [])


AGENT_LOOP = '''import numpy as np


class LinearModel:
    def __init__(self, lookback, horizon, seed):
        np.random.seed(seed)
        self.horizon = horizon

    def fit(self, x, y, x_val, y_val):
        self.w = np.zeros((x.shape[1], self.horizon))
        history = []
        for epoch in range(10):
            order = np.random.permutation(len(x))
            losses = []
            for start in range(0, len(x), 32):
                idx = order[start:start + 32]
                error = x[idx, :, 0] @ self.w - y[idx, :, 0]
                self.w -= 0.001 * x[idx, :, 0].T @ error / len(idx)
                losses.append(float((error ** 2).mean()))
            avg_loss = np.mean(losses)
            history.append(avg_loss)
        return {"epochs": 10, "last_loss": history[-1]}

    def predict(self, x):
        return (x[:, :, 0] @ self.w)[:, :, None].repeat(x.shape[2], axis=2)


def make_model(lookback, horizon, channels, seed):
    return LinearModel(lookback, horizon, seed)
'''

PER_WINDOW = '''import numpy as np


class WindowLinear:
    """Each window normalized by its own mean and spread (instance normalization)."""

    def __init__(self, horizon):
        self.horizon = horizon

    def fit(self, x, y, x_val, y_val):
        self.mean = x.mean(axis=(0, 1))
        return {"epochs": 0}

    def predict(self, x):
        mu = x.mean(axis=1, keepdims=True)
        sigma = x.std(axis=1, keepdims=True) + 1e-5
        z = (x - mu) / sigma
        return np.repeat(z[:, -1:, :], self.horizon, axis=1) * sigma + mu


def make_model(lookback, horizon, channels, seed):
    return WindowLinear(horizon)
'''

REVIN_TORCH = '''import torch
from torch import nn

torch.manual_seed(0)


class Model(nn.Module):
    def __init__(self, lookback, horizon):
        super().__init__()
        self.linear = nn.Linear(lookback, horizon)

    def forward(self, x):
        means = x.mean(1, keepdim=True)
        x = x - means
        stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + 1e-5)
        x = (x - x.mean(dim=1, keepdim=True)) / x.std(dim=1, keepdim=True)
        return self.linear(x.transpose(1, 2)).transpose(1, 2) * stdev + means
'''

DECOMPOSED = '''import numpy as np
import pandas as pd


class Decomposed:
    """The trend of each input window by a centered moving average over that window."""

    def __init__(self, horizon, kernel=25):
        self.horizon, self.kernel = horizon, kernel

    def _trend(self, window):
        return pd.DataFrame(window).rolling(self.kernel, center=True, min_periods=1).mean().to_numpy()

    def fit(self, x, y, x_val, y_val):
        return {"epochs": 0}

    def predict(self, x):
        trend = np.stack([self._trend(w) for w in x])
        return np.repeat(trend[:, -1:, :], self.horizon, axis=1)


def make_model(lookback, horizon, channels, seed):
    return Decomposed(horizon)
'''

C21 = case("c21_clean_torch_dropout.py")


class ModelCode(unittest.TestCase):
    """P2: correct code written to the harness interface, failed for its names."""

    def test_a_loss_averaged_and_batches_shuffled_each_epoch_are_not_leaks(self):
        self.assertEqual(found(AGENT_LOOP), [])
        self.assertEqual(reviewer.review({}, AGENT_LOOP)["report"]["verdict"], "pass")

    def test_a_statistic_of_each_window_is_not_a_scaling_leak(self):
        self.assertEqual(found(PER_WINDOW), [])
        self.assertEqual(found(REVIN_TORCH), [])

    def test_a_centered_window_inside_each_input_window_is_not_a_future_feature(self):
        self.assertEqual(found(DECOMPOSED), [])

    def test_an_error_reported_on_the_test_rows_is_not_a_scaling_statistic(self):
        code = case("c01_clean_sklearn.py").replace(
            'print("mse", np.mean((model.predict(x_test) - y_test) ** 2))',
            'mean_error = np.mean(np.abs(model.predict(x_test) - y_test))\nprint("mae", mean_error)')
        self.assertIn("mean_error", code)
        self.assertEqual(found(code), [])

    def test_the_evaluation_switch_and_the_gradients_cleared_in_other_words(self):
        self.assertEqual(found(C21.replace("    model.eval()\n", "    model.train(mode=False)\n")), [])
        by_hand = C21.replace("        optim.zero_grad()\n", "        for p in model.parameters():\n"
                                                             "            if p.grad is not None:\n"
                                                             "                p.grad.zero_()\n")
        self.assertNotEqual(by_hand, C21)
        self.assertEqual(found(by_hand), [])

    def test_the_training_windows_handed_to_fit_hold_no_test_row(self):
        once = AGENT_LOOP.replace("        for epoch in range(10):\n            order = np.random.permutation(len(x))\n",
                                  "        order = np.random.permutation(len(x))\n        for epoch in range(10):\n")
        self.assertNotEqual(once, AGENT_LOOP)
        self.assertEqual(found(once), [])                            # drawn once, still the training windows
        self.assertNotIn("TS001", rules(PER_WINDOW))                 # self.mean over the training windows
        scaled = PER_WINDOW.replace("self.mean = x.mean(axis=(0, 1))",
                                    "self.scaler = StandardScaler().fit(x.reshape(-1, x.shape[2]))")
        self.assertNotEqual(scaled, PER_WINDOW)
        self.assertEqual(found(scaled), [])

    def test_what_stays_a_leak(self):
        across = PER_WINDOW.replace("mu = x.mean(axis=1, keepdims=True)", "mu = x.mean(axis=0)")
        self.assertIn(("TS001", 15), found(across))                  # statistics over the test windows
        for over_all in ("mu = x.mean()", "mu = x.mean(axis=(0, 1))", "mu = np.mean(x, axis=0)"):
            self.assertIn(("TS001", 15), found(PER_WINDOW.replace("mu = x.mean(axis=1, keepdims=True)", over_all)))
        self.assertIn("TS001", rules(REVIN_TORCH.replace("x.mean(1, keepdim=True)", "x.mean(0, keepdim=True)")))
        refitted = PER_WINDOW.replace("mu = x.mean(axis=1, keepdims=True)",
                                      "mu = StandardScaler().fit(x.reshape(-1, x.shape[2])).mean_")
        self.assertIn(("TS001", 15), found(refitted))               # a scaler fitted on the test windows
        in_fit = PER_WINDOW.replace("self.mean = x.mean(axis=(0, 1))", "self.mean = x_test.mean(axis=(0, 1))")
        self.assertIn(("TS001", 11), found(in_fit))                  # a test array named inside fit
        shuffled = ("import numpy as np\n\nnp.random.seed(0)\nxs, ys = np.load('x.npy'), np.load('y.npy')\n"
                    "idx = np.random.permutation(len(xs))\nn = int(0.8 * len(xs))\n"
                    "x_train, x_test, y_train, y_test = xs[idx[:n]], xs[idx[n:]], ys[idx[:n]], ys[idx[n:]]\n")
        self.assertEqual(found(shuffled), [("TS002", 5)])           # drawn once, then split
        series = DECOMPOSED.replace("class Decomposed:", 'df = pd.read_csv("ETTh1.csv")\n'
                                    'df["smooth"] = df["OT"].rolling(25, center=True).mean()\n\n\nclass Decomposed:')
        self.assertIn("TS003", rules(series))                        # on the series, outside the model
        self.assertIn("TS003", rules(case("b05_negative_shift_feature.py")))
        self.assertEqual(found(case("b01_scaler_full_sklearn.py")), [("TS001", 13)])


SCRIPT_WITH_A_FACTORY = '''import numpy as np
import pandas as pd
import torch

torch.manual_seed(0)
np.random.seed(0)


def make_model(n_features):
    return torch.nn.Sequential(torch.nn.Linear(n_features, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))


def main():
    df = pd.read_csv("ETTh1.csv")
    df["OT_smooth"] = df["OT"].rolling(24, center=True).mean()
    df["HUFL_next"] = df["HUFL"].shift(-1)
    df = df.interpolate().bfill()
    cut = int(len(df) * 0.8)
    train, test = df[:cut], df[cut:]
    model = make_model(df.shape[1])


if __name__ == "__main__":
    main()
'''

PREPARE_HELPER = '''import numpy as np
import pandas as pd


def prepare(df):
    df["next"] = df["load"].shift(-1)
    df["smooth"] = df["load"].rolling(5, center=True).mean()
    df = df.bfill()
    return df


def make_model(lookback, horizon, channels, seed):
    return None
'''


class TheModelReadingIsScoped(unittest.TestCase):
    """RL-1: the readings for a model written to the harness interface cover the model only.

    `make_model` is also a common name for a factory in an ordinary training script. The readings
    apply to `make_model` itself and to the methods of the classes the file defines, and only in a
    file that reads no data: a model written to the harness gets windows, never a path.
    """

    def test_a_training_script_with_a_model_factory_is_judged_like_any_script(self):
        renamed = found(SCRIPT_WITH_A_FACTORY.replace("make_model", "build_model"))
        self.assertTrue({("TS003", 15), ("TS003", 16), ("TS003", 17)} <= set(renamed))
        self.assertEqual(found(SCRIPT_WITH_A_FACTORY), renamed)

    def test_a_helper_outside_the_model_is_judged_like_any_function(self):
        self.assertEqual(found(PREPARE_HELPER), [("TS003", 6), ("TS003", 7), ("TS003", 8)])
        inside_main = PREPARE_HELPER.replace("def prepare(df):", "def main(df):\n    class Rows:\n        pass")
        self.assertIn(("TS003", 8), found(inside_main))

    def test_a_file_that_reads_data_is_not_a_model_written_to_the_harness(self):
        reads = DECOMPOSED.replace("    def fit(self, x, y, x_val, y_val):\n",
                                   "    def fit(self, x, y, x_val, y_val):\n"
                                   "        self.raw = pd.read_csv(\"ETTh1.csv\")\n")
        self.assertNotEqual(reads, DECOMPOSED)
        self.assertIn("TS003", rules(reads))
        loaded = AGENT_LOOP.replace("        self.w = np.zeros", "        raw = np.load(\"series.npy\")\n"
                                    "        self.mean = raw.mean(axis=0)\n        self.w = np.zeros")
        self.assertNotEqual(loaded, AGENT_LOOP)
        self.assertIn("TS001", rules(loaded))

    def test_the_model_itself_keeps_its_readings(self):
        self.assertEqual(found(AGENT_LOOP), [])
        self.assertEqual(found(DECOMPOSED), [])
        self.assertEqual(found(PER_WINDOW), [])


KERNEL = DECOMPOSED.replace("self.horizon, self.kernel = horizon, kernel",
                            "self.horizon, self.kernel = horizon, kernel\n        self.window_size = 25")
# A file the model imports: the moving average lives here, and no `make_model` does.
LAYERS = '''import numpy as np

window_size = 25


class MovingAverage:
    def __init__(self):
        self.window_size = 25

    def forward(self, x):
        return x.mean(axis=1, keepdims=True)
'''

# A correct model whose moving average is a function beside the class, its kernel a local.
SMOOTHED = '''import numpy as np


def moving_average(x):
    window_size = 25
    pad = window_size // 2
    padded = np.concatenate([np.repeat(x[:, :1, :], pad, axis=1), x, np.repeat(x[:, -1:, :], pad, axis=1)], axis=1)
    return np.stack([padded[:, i:i + x.shape[1], :] for i in range(window_size)]).mean(axis=0)


class Smoothed:
    def __init__(self, horizon, seed):
        self.horizon, self.seed = horizon, seed

    def fit(self, x_train, y_train, x_val, y_val):
        return None

    def predict(self, x):
        return np.repeat(moving_average(x)[:, -1:, :], self.horizon, axis=1)


def make_model(lookback, horizon, channels, seed):
    return Smoothed(horizon, seed)
'''
# The same function alone in a file the model imports.
SMOOTHING = SMOOTHED.split("class Smoothed")[0]


class TheWindowOfAModel(unittest.TestCase):
    """TS006 in a model written to the harness: the harness hands it the lookback.

    DLinear's moving average of 25 steps is often named `window_size`. In a script that name is
    read as the lookback; in a file the harness runs it is the kernel, in whichever function of
    the file it is set, and a correct model must not be sent back for it (the flow gives the
    checklist the cell's lookback: orchestration/workers.py).
    """

    def ts006(self, code, **told):
        return [f.message for f in checklist.review(code, SPEC, **told) if f.rule == "TS006"]

    def test_a_kernel_named_like_a_window_is_not_the_lookback_of_a_model(self):
        self.assertNotEqual(KERNEL, DECOMPOSED)
        at_the_top = DECOMPOSED.replace("class Decomposed:", "window_size = 25\n\n\nclass Decomposed:")
        in_the_factory = DECOMPOSED.replace("    return Decomposed(horizon)",
                                            "    window_size = 25\n    return Decomposed(horizon, window_size)")
        for name, code in (("method", KERNEL), ("top", at_the_top), ("factory", in_the_factory)):
            with self.subTest(where=name):
                self.assertNotEqual(code, DECOMPOSED)
                self.assertEqual(self.ts006(code), [])

    def test_a_model_built_for_another_window_is_still_found(self):
        for line, said in (("self.seq_len = 96", "self.seq_len = 96, but the specification sets lookback = 336"),
                           ("self.lookback = 96", "self.lookback = 96, but the specification sets lookback = 336"),
                           ("self.pred_len = 48", "self.pred_len = 48, but the specification sets horizon = 96")):
            with self.subTest(line=line):
                code = KERNEL.replace("self.window_size = 25", line)
                self.assertEqual(self.ts006(code), [said])

    def test_in_a_script_the_name_is_still_read_as_the_lookback(self):
        said = ["window_size = 25, but the specification sets lookback = 336"]
        self.assertEqual(self.ts006("window_size = 25\n"), said)
        self.assertEqual(self.ts006(SCRIPT_WITH_A_FACTORY.replace("    cut = int(", "    window_size = 25\n    cut = int(")),
                         said)
        # So is a function of a file the caller knows the harness does not run, model-like or not.
        self.assertEqual(self.ts006(SMOOTHED, model_file=False), said)

    def test_a_kernel_in_a_function_beside_the_model_is_not_its_lookback(self):
        # The moving average is as often a function beside the class as a method of it. No
        # function of a file the harness runs sets the lookback: the harness does.
        nested = SMOOTHED.replace("    window_size = 25\n    pad = window_size // 2\n",
                                  "    def width():\n        window_size = 25\n        return window_size\n\n"
                                  "    pad = width() // 2\n")
        self.assertNotEqual(nested, SMOOTHED)
        for name, code in (("function", SMOOTHED), ("nested", nested)):
            with self.subTest(where=name):
                self.assertEqual(found(code), [])
        # In a file the model imports, which the caller says the harness runs.
        self.assertEqual(self.ts006(SMOOTHING), ["window_size = 25, but the specification sets lookback = 336"])
        self.assertEqual(self.ts006(SMOOTHING, model_file=True), [])

    def test_a_function_beside_the_model_keeps_every_other_reading_of_a_script(self):
        # RL-1 stands: a helper at the top of a model file is judged like any function for what
        # can leak, and a name that only means the lookback is compared there too.
        helper = PREPARE_HELPER.replace("    df = df.bfill()", "    window_size = 25\n    df = df.bfill()")
        self.assertEqual(self.ts006(helper), [])
        self.assertEqual(found(helper), [("TS003", 6), ("TS003", 7), ("TS003", 9)])
        fixed = PREPARE_HELPER.replace("    df = df.bfill()", "    seq_len = 96\n    df = df.bfill()")
        self.assertEqual(self.ts006(fixed), ["seq_len = 96, but the specification sets lookback = 336"])

    def test_a_file_the_caller_knows_the_harness_runs_needs_no_make_model(self):
        # The flow knows which files the job runs: the model's folder (RL-1's firmest scope).
        self.assertEqual(len(self.ts006(LAYERS)), 2)                   # guessed: a script
        self.assertEqual(self.ts006(LAYERS, model_file=True), [])
        self.assertEqual(self.ts006(KERNEL, model_file=True), [])

    def test_a_file_the_caller_knows_the_harness_does_not_run_is_a_script_whatever_it_defines(self):
        self.assertEqual(self.ts006(KERNEL, model_file=False),
                         ["self.window_size = 25, but the specification sets lookback = 336"])
        centered = [f.rule for f in checklist.review(DECOMPOSED, SPEC, model_file=False)]
        self.assertIn("TS003", centered)                               # no window reading either
        self.assertEqual(found(DECOMPOSED), [])                        # guessed, as before

    def test_a_file_that_reads_data_is_no_model_even_when_the_caller_says_the_harness_runs_it(self):
        reads = DECOMPOSED.replace("    def fit(self, x, y, x_val, y_val):\n",
                                   "    def fit(self, x, y, x_val, y_val):\n"
                                   "        self.raw = pd.read_csv(\"ETTh1.csv\")\n")
        self.assertNotEqual(reads, DECOMPOSED)
        self.assertIn("TS003", [f.rule for f in checklist.review(reads, SPEC, model_file=True)])


class OtherSyntax(unittest.TestCase):
    """P6: the same call or assignment, written with a keyword, a tuple or an annotation."""

    def test_a_shift_given_by_keyword(self):
        b05 = case("b05_negative_shift_feature.py")
        self.assertEqual(found(b05.replace("shift(-1)", "shift(periods=-1)")), [("TS003", 9)])
        b31 = case("b31_target_shift_no_gap.py")
        self.assertIn('shift(-k)', b31)
        self.assertEqual(found(b31.replace("shift(-k)", "shift(periods=-k)")), [("TS012", 14)])

    def test_a_window_set_in_a_tuple_or_with_an_annotation(self):
        c01 = case("c01_clean_sklearn.py")
        self.assertIn("seq_len, pred_len = 336, 96", c01)
        self.assertEqual(found(c01), [])
        self.assertEqual([rule for rule, _ in found(c01.replace("seq_len, pred_len = 336, 96",
                                                                "seq_len, pred_len = 336, 48"))], ["TS006"])
        self.assertEqual([rule for rule, _ in found(c01.replace("seq_len, pred_len = 336, 96",
                                                                "seq_len: int = 336\npred_len: int = 48"))], ["TS006"])
        self.assertEqual(found(c01.replace("seq_len, pred_len = 336, 96", "seq_len: int = 336\npred_len: int = 96")),
                         [])

    def test_statistics_of_every_row_in_one_tuple(self):
        c05 = case("c05_clean_torch.py")
        stacked = c05.replace("train_mean, train_std = train_raw.mean(axis=0), train_raw.std(axis=0)",
                              "mean, std = raw.mean(axis=0), raw.std(axis=0)").replace(
            "[(block - train_mean) / train_std for", "[(block - mean) / std for")
        self.assertNotEqual(stacked, c05)
        self.assertIn(("TS001", 10), found(stacked))
        self.assertEqual(found(c05), [])

    def test_a_shuffle_drawn_from_a_generator(self):
        code = ("import numpy as np\n\nrng = np.random.default_rng(0)\nxs = np.load('x.npy')\n"
                "idx = rng.permutation(len(xs))\nn = int(0.8 * len(xs))\nx_train, x_test = xs[idx[:n]], xs[idx[n:]]\n")
        self.assertEqual(found(code), [("TS002", 5)])
        inline = code.replace("rng.permutation(len(xs))", "np.random.default_rng(0).permutation(len(xs))")
        self.assertNotEqual(inline, code)
        self.assertEqual(found(inline), [("TS002", 5)])
        in_epochs = AGENT_LOOP.replace("np.random.seed(seed)", "self.rng = np.random.default_rng(seed)").replace(
            "np.random.permutation(len(x))", "self.rng.permutation(len(x))")
        self.assertEqual(found(in_epochs), [])

    def test_a_shuffle_inside_a_while_loop_over_epochs_orders_the_batches(self):
        """Final review R-0861: only a `for` loop was read as a loop over epochs, so the same
        shuffle inside `while epoch < 10:` was a random split (TS002)."""
        code = ("import numpy as np\n\nnp.random.seed(0)\nx = np.load('x.npy')\nepoch = 0\n"
                "while epoch < 10:\n    order = np.random.permutation(len(x))\n    epoch += 1\n")
        self.assertEqual(found(code), [])
        self.assertEqual(found(code.replace("while epoch < 10:", "for epoch in range(10):")), [])
        other_loop = code.replace("epoch", "step")
        self.assertEqual(found(other_loop), [("TS002", 7)])       # a loop that is not over epochs

    def test_a_scaler_fitted_on_training_and_test_rows_stacked(self):
        c01 = case("c01_clean_sklearn.py")
        self.assertIn("StandardScaler().fit(train_raw)", c01)
        stacked = c01.replace("StandardScaler().fit(train_raw)", "StandardScaler().fit(np.vstack([train_raw, test_raw]))")
        self.assertEqual([rule for rule, _ in found(stacked)], ["TS001"])

    def test_a_scaler_fitted_by_keyword(self):
        """Final review R-0864: a fit with its data given as `X=` was never read, so a scaler fitted
        on every row, or on training and test rows stacked, gave no TS001."""
        head = "import numpy as np\nfrom sklearn.preprocessing import StandardScaler\nscaler = StandardScaler()\n"
        stacked = checklist.review(head + "z = scaler.fit_transform(X=np.vstack([train, test]))\n", None)
        self.assertEqual([(f.rule, f.line) for f in stacked], [("TS001", 4)])
        self.assertIn("holds test rows", stacked[0].message)
        self.assertEqual(found(head + "scaler.fit(X=values)\n", {}), [("TS001", 4)])
        self.assertEqual(found(head + "scaler.fit(X=train_values)\n", {}), [])


class WhatAFitArgumentHolds(unittest.TestCase):
    """RL-2 and RL-6: a test name used as a bound is not test rows; a score is data, not a loss."""

    def fitted(self, argument: str) -> list[tuple[str, int, str]]:
        code = f"from sklearn.preprocessing import StandardScaler\nscaler = StandardScaler()\nscaler.fit({argument})\n"
        return [(f.rule, f.line, f.message) for f in checklist.review(code, None)]

    def test_test_rows_cut_off_by_a_bound_are_not_held(self):
        self.assertEqual(self.fitted("train_data[:-n_test]"), [])
        self.assertEqual(self.fitted("train_raw[:len(train_raw) - test_len]"), [])
        masked = self.fitted("df[df.index < test_start]")
        self.assertEqual([(rule, line) for rule, line, _ in masked], [("TS001", 3)])
        self.assertNotIn("holds test rows", masked[0][2])
        self.assertIn("not restricted to the training rows", masked[0][2])

    def test_test_rows_given_as_values_are_held(self):
        for argument in ("np.vstack([train_raw, test_raw])", "pd.concat([train_df, test_df])", "test_raw",
                         "np.concatenate((x_train, x_test))", "self.test_x"):
            with self.subTest(argument=argument):
                self.assertEqual([(rule, line) for rule, line, _ in self.fitted(argument)], [("TS001", 3)])
                self.assertIn("holds test rows", self.fitted(argument)[0][2])

    def test_test_rows_behind_a_method_call_are_held(self):
        """Final review R-0860: the object a method is called on was not read as a value, so
        test rows behind `.to_numpy()` or `.reshape()` gave no finding."""
        stacked = self.fitted("np.vstack([train_raw, test_raw.to_numpy()])")
        self.assertEqual([(rule, line) for rule, line, _ in stacked], [("TS001", 3)])
        self.assertIn("holds test rows", stacked[0][2])
        for in_fit in ("self.scaler = StandardScaler().fit(x_test.reshape(-1, 3))",
                       "self.mean = np.mean(x_test.reshape(-1, 3), axis=0)"):
            with self.subTest(in_fit=in_fit):
                code = PER_WINDOW.replace("self.mean = x.mean(axis=(0, 1))", in_fit)
                self.assertNotEqual(code, PER_WINDOW)
                self.assertIn(("TS001", 11), found(code))       # a test array named inside fit

    def test_a_statistic_of_data_named_with_score_or_metric_is_still_a_scaling_statistic(self):
        for receiver in ("scores_df", "metric_values", "score"):
            code = f"import numpy as np\nmean = {receiver}.mean(axis=0)\nx = {receiver} - mean\n"
            with self.subTest(receiver=receiver):
                self.assertEqual(found(code, {}), [("TS001", 2)])
        for code in ("import numpy as np\nmean = np.mean(losses)\n", "import numpy as np\navg_loss = np.mean(losses)\n",
                     "import numpy as np\nmean_err = np.mean(errors)\n", "import numpy as np\nmean_score = np.mean(scores)\n"):
            with self.subTest(code=code):
                self.assertEqual(found(code, {}), [])


class WhatAStatisticIsTakenOver(unittest.TestCase):
    """A statistic assigned to a name: the rows it is taken over, read before the names."""

    def stat(self, line: str) -> list[tuple[str, int, str]]:
        return [(f.rule, f.line, f.message) for f in checklist.review(f"import numpy as np\n{line}\n", None)]

    def test_a_statistic_of_training_and_test_rows_stacked_is_a_leak(self):
        """Final review R-0862: the text of the stacked rows holds 'train', so the training-name
        exemption let a statistic over training and test rows pass with no TS001."""
        for line in ("mean = np.concatenate([train, test]).mean(axis=0)",
                     "mu = np.mean(np.vstack([train_x, test_x]))",
                     "train_mean = np.concatenate([train, test]).mean()"):
            with self.subTest(line=line):
                findings = self.stat(line)
                self.assertEqual([(rule, number) for rule, number, _ in findings], [("TS001", 2)])
                self.assertIn("holds test rows", findings[0][2])
        self.assertEqual(self.stat("mean = train_data[:-n_test].mean()"), [])
        self.assertEqual(self.stat("mean_error = np.mean(np.abs(model.predict(x_test) - y_test))"), [])

    def test_a_variance_is_a_scaling_statistic_like_a_spread(self):
        """Final review R-0862: the methods read were a list of their own without `var`, so a
        variance over every row gave no TS001."""
        self.assertEqual([(rule, number) for rule, number, _ in self.stat("sigma = values.var()")], [("TS001", 2)])
        self.assertEqual(self.stat("sigma = train_values.var()"), [])


class WordsOfANameNotItsLetters(unittest.TestCase):
    """A name is read by its words: `latest` holds no word "test", `multiplier` no word "mu"."""

    def rules_of(self, code: str) -> list[tuple[str, int]]:
        return [(f.rule, f.line) for f in checklist.review(code, None)]

    def test_a_name_that_only_contains_test_does_not_select_on_the_test_set(self):
        """Final review R-0198: "test" was looked for as letters, so `latest_loss < best_loss` and
        `monitor='latest'` gave TS005, a test-set selection that is not there."""
        compare = "if {} < best_loss:\n    best_loss = 0\n"
        self.assertEqual(self.rules_of(compare.format("latest_loss")), [])
        for name in ("test_loss", "x_test", "testloss"):
            with self.subTest(name=name):
                self.assertEqual(self.rules_of(compare.format(name)), [("TS005", 1)])
        monitored = "stop = EarlyStopping(monitor={!r})\n"
        self.assertEqual(self.rules_of(monitored.format("latest")), [])
        self.assertEqual(self.rules_of(monitored.format("test_loss")), [("TS005", 1)])

    def test_a_name_that_only_contains_mu_is_not_a_scaling_statistic(self):
        """Final review R-0198: a statistic's name was looked for as letters, so `multiplier`,
        `simulated` and `cumulative` were read as a mean `mu` and gave TS001 (critical)."""
        for line in ("multiplier = values.max()", "simulated = values.mean()", "cumulative = values.max()"):
            with self.subTest(line=line):
                self.assertEqual(self.rules_of(f"import numpy as np\n{line}\n"), [])
        for line in ("means = x.mean(0)", "stdev = values.std()", "mu = values.mean()", "x_scale = values.max()"):
            with self.subTest(line=line):
                self.assertEqual(self.rules_of(f"import numpy as np\n{line}\n"), [("TS001", 2)])


class InlineStandardization(unittest.TestCase):
    """`(x - m) / s` written on one line: the rows its statistics are taken over decide."""

    def rules_of(self, line: str) -> list[tuple[str, int]]:
        return [(f.rule, f.line) for f in checklist.review(f"import numpy as np\n{line}\n", None)]

    def test_training_rows_standardized_with_statistics_of_every_row_are_a_leak(self):
        """Final review R-0868: the standardized name alone exempted the line, so training rows
        scaled with the mean and spread of the whole series gave no TS001."""
        findings = checklist.review("import numpy as np\ntrain_x = (train_x - values.mean()) / values.std()\n", None)
        self.assertEqual([(f.rule, f.line) for f in findings], [("TS001", 2)])
        self.assertIn("values.mean()", findings[0].message)
        self.assertIn("not restricted to the training rows", findings[0].message)
        self.assertEqual(self.rules_of("z = (values - values.mean()) / values.std()"), [("TS001", 2)])
        for line in ("train_x = (train_x - train_x.mean()) / train_x.std()",
                     "z = (test - train.mean()) / train.std()",
                     "z = (x - stats.mean(train)) / stats.std(train)"):
            with self.subTest(line=line):
                self.assertEqual(self.rules_of(line), [])


class TheBenchmarkStillHolds(unittest.TestCase):
    def test_the_development_split_is_found_whole_with_no_false_alarm_and_no_regression(self):
        report = benchmark.evaluate(benchmark.checklist_reviewer)
        dev = report["dev"]
        self.assertEqual((dev["recall"], dev["critical_misses"], dev["false_positives_on_clean"]), (1.0, [], 0))
        self.assertEqual(benchmark.compare_with_baseline(report, benchmark.load_baseline()), [])


if __name__ == "__main__":
    unittest.main()
