"""ADR-041: the training job runs in PyTorch's deterministic mode and says so; the three
measurements (the same executor twice, several seeds, two executors) are read from checked returns.

PyTorch is not installed here: the job's calls are checked on a stand-in, never on a training.
"""
import inspect
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from _training_world import HORIZON, TrainingWorld
from click.testing import CliRunner

from auditpapers import training
from auditpapers.cli import main
from auditpapers.executors import kaggle
from auditpapers.executors.base import ExecutorError
from auditpapers.jobs import train_patchtst


def stand_in(enabled=True):
    calls = []
    torch = SimpleNamespace(
        calls=calls,
        use_deterministic_algorithms=lambda mode, **more: calls.append((mode, more)),
        are_deterministic_algorithms_enabled=lambda: enabled,
        backends=SimpleNamespace(cudnn=SimpleNamespace(deterministic=False, benchmark=True)))
    return torch


class TheMode(unittest.TestCase):
    def test_the_mode_is_turned_on_without_the_option_that_only_warns(self):
        torch = stand_in()
        with mock.patch.dict(os.environ, {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}):
            said = train_patchtst.deterministic(torch)
        self.assertEqual(torch.calls, [(True, {})])
        self.assertEqual((torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark), (True, False))
        self.assertEqual(said, {"use_deterministic_algorithms": True, "warn_only": False,
                                "cudnn_deterministic": True, "cudnn_benchmark": False,
                                "cublas_workspace_config": ":4096:8"})

    def test_a_job_whose_mode_did_not_turn_on_stops(self):
        with self.assertRaisesRegex(SystemExit, "deterministic mode"):
            train_patchtst.deterministic(stand_in(enabled=False))

    def test_the_workspace_of_cublas_is_fixed_before_torch_is_imported_and_a_value_already_set_is_kept(self):
        with mock.patch.dict(os.environ):
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
            train_patchtst.before_torch()
            self.assertEqual(os.environ["CUBLAS_WORKSPACE_CONFIG"], ":4096:8")
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
            train_patchtst.before_torch()
            self.assertEqual(os.environ["CUBLAS_WORKSPACE_CONFIG"], ":16:8")
        source = inspect.getsource(train_patchtst.train)
        self.assertLess(source.index("before_torch()"), source.index("import torch"))
        self.assertLess(source.index("deterministic(torch)"), source.index("Model("))
        self.assertIn('"deterministic": mode', source)

    def test_the_script_still_stands_alone(self):
        self.assertNotIn("auditpapers", inspect.getsource(train_patchtst).replace("audit.papers", ""))


class TheCheckSaysTheMode(TrainingWorld, unittest.TestCase):
    def test_what_the_job_said_of_its_mode_is_kept_with_the_check(self):
        mode = {"use_deterministic_algorithms": True, "warn_only": False}
        self.assertEqual(self.check(self.returned(deterministic=mode))["deterministic"], mode)
        self.assertIsNone(self.check(self.returned())["deterministic"])


def checked(folder, label, seed, mse, mae, *, mode=True, torch="2.11", device="Tesla T4"):
    return {"label": label, "seed": seed, "mse": mse, "mae": mae, "folder": folder,
            "deterministic": {"use_deterministic_algorithms": True} if mode else None,
            "machine": {"torch": torch, "device": device}}


class RecordedRuns:
    """The returns of checked runs both classes below measure. It holds no test, so none runs twice."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="auditpapers-test-")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.base = np.random.default_rng(0).normal(size=(5, HORIZON, 2))

    def folder(self, name, shift=0.0):
        out = self.root / name
        out.mkdir()
        np.save(out / "predictions.npy", (self.base + shift).astype(np.float32), allow_pickle=False)
        return out

    def runs(self):
        rows = [checked(self.folder("k1"), "kaggle-gpu-1", 2021, 0.3770, 0.3990),
                checked(self.folder("k2"), "kaggle-gpu-2", 2021, 0.3770, 0.3990),
                checked(self.folder("c1", 0.25), "manual-gpu-1", 2021, 0.3772, 0.3991, torch="2.14")]
        for index, seed in enumerate((2022, 2023, 2024, 2025), start=1):
            rows.append(checked(self.folder(f"s{seed}", index), "kaggle-gpu-1", seed, 0.3770 + index / 1000,
                                0.3990 + index / 2000))
        return rows


class Measurements(RecordedRuns, unittest.TestCase):
    def test_the_same_executor_twice(self):
        found = training.measurements(self.runs())["same_executor_twice"]
        self.assertEqual(len(found), 1)
        self.assertEqual((found[0]["executor"], found[0]["seed"], found[0]["first"], found[0]["second"]),
                         ("kaggle-gpu", 2021, "kaggle-gpu-1", "kaggle-gpu-2"))
        self.assertEqual((found[0]["identical"], found[0]["max_abs_difference"]), (True, 0.0))

    def test_a_repeat_says_the_machine_of_each_run_and_whether_it_was_the_same_device(self):
        rows = self.runs()
        found = training.measurements(rows)["same_executor_twice"][0]
        self.assertEqual(found["machines"], [{"torch": "2.11", "device": "Tesla T4"}] * 2)
        self.assertTrue(found["same_device"])
        rows[1] = checked(self.folder("k2c"), "kaggle-gpu-2", 2021, 0.3770, 0.3990, device="Tesla P100")
        self.assertFalse(training.measurements(rows)["same_executor_twice"][0]["same_device"])
        rows[1] = checked(self.folder("k2d"), "kaggle-gpu-2", 2021, 0.3770, 0.3990, torch="2.14")
        self.assertFalse(training.measurements(rows)["same_executor_twice"][0]["same_device"])

    def test_a_repeat_whose_release_of_pytorch_was_not_recorded_is_not_said_to_be_on_the_same_device(self):
        """Final review R-1044: two returns that recorded no release of PyTorch compared as the same device and release."""
        rows = self.runs()
        for index in (0, 1):
            rows[index]["machine"] = {"device": "Tesla T4"}
        found = training.measurements(rows)
        self.assertFalse(found["same_executor_twice"][0]["same_device"])
        self.assertIn("kaggle-gpu was not run twice", found["agreement"][0]["reason"])

    def test_the_devices_of_the_seeds_are_named(self):
        rows = self.runs()
        rows[-1] = checked(self.folder("s2025b", 4), "kaggle-gpu-1", 2025, 0.3810, 0.4010, device="Tesla P100")
        self.assertEqual(training.measurements(rows)["across_seeds"][0]["devices"], ["Tesla P100", "Tesla T4"])

    def test_a_repeat_that_differs_is_said_with_its_distance(self):
        rows = self.runs()
        rows[1] = checked(self.folder("k2b", 0.5), "kaggle-gpu-2", 2021, 0.3771, 0.3990)
        found = training.measurements(rows)["same_executor_twice"][0]
        self.assertFalse(found["identical"])
        self.assertAlmostEqual(found["max_abs_difference"], 0.5, places=6)
        self.assertAlmostEqual(found["mse_difference"], 0.0001, places=12)

    def test_the_spread_across_seeds_on_one_executor(self):
        found = training.measurements(self.runs())["across_seeds"]
        self.assertEqual([row["executor"] for row in found], ["kaggle-gpu"])
        row = found[0]
        values = [0.3770, 0.3780, 0.3790, 0.3800, 0.3810]
        self.assertEqual((row["seeds"], row["n"]), ([2021, 2022, 2023, 2024, 2025], 5))
        self.assertAlmostEqual(row["mse"]["mean"], float(np.mean(values)), places=12)
        self.assertAlmostEqual(row["mse"]["std"], float(np.std(values, ddof=1)), places=12)
        self.assertAlmostEqual(row["mse"]["min"], 0.3770, places=12)
        self.assertAlmostEqual(row["mse"]["max"], 0.3810, places=12)
        self.assertAlmostEqual(row["mse"]["range"], 0.0040, places=12)
        self.assertAlmostEqual(row["mae"]["range"], 0.0020, places=12)
        self.assertIn("first attempt", row["note"])

    def test_two_executors_on_the_same_seed(self):
        found = training.measurements(self.runs())["between_executors"]
        self.assertEqual(len(found), 1)
        row = found[0]
        self.assertEqual((row["seed"], row["first"], row["second"]), (2021, "kaggle-gpu-1", "manual-gpu-1"))
        self.assertAlmostEqual(row["mse_difference"], 0.0002, places=12)
        self.assertAlmostEqual(row["mae_difference"], 0.0001, places=12)
        self.assertAlmostEqual(row["max_abs_difference"], 0.25, places=6)
        self.assertEqual(row["machines"], [{"torch": "2.11", "device": "Tesla T4"},
                                           {"torch": "2.14", "device": "Tesla T4"}])

    def test_a_run_that_was_not_in_the_mode_is_left_out_and_named(self):
        rows = [*self.runs(), checked(self.folder("old", 0.1), "kaggle-cpu-1", 2021, 0.3769, 0.3989, mode=False)]
        found = training.measurements(rows)
        self.assertEqual(found["left_out"], [{"label": "kaggle-cpu-1", "seed": 2021,
                                              "reason": "not run in the deterministic mode"}])
        self.assertEqual(len(found["between_executors"]), 1)

    def test_the_measurements_themselves_carry_no_judgement(self):
        found = training.measurements(self.runs())
        measured = {name: found[name] for name in ("same_executor_twice", "across_seeds", "between_executors")}
        for word in ("agree", "within", "verdict", "passed", "acceptable"):
            self.assertNotIn(word, json.dumps(measured))
        self.assertIn("ADR-057", found["note"])

    def test_with_nothing_to_measure_it_says_so(self):
        with self.assertRaisesRegex(ExecutorError, "no checked return"):
            training.measurements([])


class TheRule(RecordedRuns, unittest.TestCase):
    """ADR-057: two executors agree when, on one seed, every metric differs by less than its sample
    standard deviation across five seeds or more on one of them, and that one repeats itself."""

    def rule(self, rows):
        found = training.measurements(rows)["agreement"]
        self.assertEqual(len(found), 1)
        return found[0]

    def test_two_executors_that_differ_by_less_than_the_spread_agree(self):
        row = self.rule(self.runs())
        self.assertEqual((row["rule"], row["seed"], row["first"], row["second"], row["against"]),
                         ("ADR-057", 2021, "kaggle-gpu-1", "manual-gpu-1", "kaggle-gpu"))
        self.assertIs(row["agree"], True)
        self.assertEqual(sorted(row["metrics"]), ["mae", "mse"])
        mse = row["metrics"]["mse"]
        self.assertAlmostEqual(mse["difference"], 0.0002, places=12)
        self.assertAlmostEqual(mse["spread"], float(np.std([0.3770, 0.3780, 0.3790, 0.3800, 0.3810], ddof=1)),
                               places=12)
        self.assertIs(mse["smaller"], True)
        self.assertEqual(row["seeds"], 5)

    def test_one_metric_that_differs_by_more_is_enough_to_disagree(self):
        rows = self.runs()
        rows[2] = checked(self.folder("c1b", 0.25), "manual-gpu-1", 2021, 0.3772, 0.4010)
        row = self.rule(rows)
        self.assertIs(row["agree"], False)
        self.assertIs(row["metrics"]["mse"]["smaller"], True)
        self.assertIs(row["metrics"]["mae"]["smaller"], False)

    def test_a_difference_equal_to_the_spread_is_not_smaller(self):
        self.assertIs(training._smaller(0.5, 0.5), False)
        self.assertIs(training._smaller(0.25, 0.5), True)

    def test_with_fewer_than_five_seeds_nothing_is_said(self):
        row = self.rule(self.runs()[:-1])
        self.assertIsNone(row["agree"])
        self.assertIn("five seeds", row["reason"])

    def test_without_a_repeat_nothing_is_said(self):
        rows = self.runs()
        del rows[1]
        row = self.rule(rows)
        self.assertIsNone(row["agree"])
        self.assertIn("not run twice", row["reason"])

    def test_a_repeat_on_another_device_is_not_a_repeat(self):
        rows = self.runs()
        rows[1] = checked(self.folder("k2e"), "kaggle-gpu-2", 2021, 0.3770, 0.3990, device="Tesla P100")
        row = self.rule(rows)
        self.assertIsNone(row["agree"])
        self.assertIn("not run twice", row["reason"])

    def test_an_executor_that_does_not_repeat_itself_agrees_with_none(self):
        rows = self.runs()
        rows[1] = checked(self.folder("k2f", 0.5), "kaggle-gpu-2", 2021, 0.3771, 0.3990)
        row = self.rule(rows)
        self.assertIs(row["agree"], False)
        self.assertIn("did not repeat itself", row["reason"])

    def test_the_other_executor_may_be_the_one_with_the_seeds(self):
        rows = [checked(self.folder("a"), "apuana-gpu-1", 2021, 0.3772, 0.3991)]
        rows += [row for row in self.runs() if not row["label"].startswith("manual")]
        row = self.rule(rows)
        self.assertEqual((row["first"], row["second"], row["against"]), ("apuana-gpu-1", "kaggle-gpu-1", "kaggle-gpu"))
        self.assertIs(row["agree"], True)


class Command(unittest.TestCase):
    """`remote patchtst-measure` reads the returns that `collect` and `accept` checked."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="auditpapers-test-")
        self.addCleanup(self._tmp.cleanup)
        self.home = Path(self._tmp.name)
        self.work = self.home / "remote"
        self.base = np.random.default_rng(1).normal(size=(4, 3, 2))

    def kept(self, where, seed, attempt, mse, *, shift=0.0, mode=True, epochs=100, named=False,
             device="Tesla T4"):
        """A checked return as `collect` and `accept` leave it. ``named``: it says its key, as they do now."""
        middle = "" if where == "kaggle" else where + "-"
        key = f"patchtst-etth1-336-96-e{epochs}-s{seed}-{middle}gpu-{attempt}"
        folder = self.work / kaggle.slug(key)
        (folder / "returned").mkdir(parents=True)
        np.save(folder / "returned" / "predictions.npy", (self.base + shift).astype(np.float32), allow_pickle=False)
        (folder / "checked.json").write_text(json.dumps({
            "seed": seed, "mse": mse, "mae": mse + 0.02, "best_epoch": 3, "epochs_run": epochs,
            "machine": {"torch": "2.11", "device": device}, "returned_dir": f"{kaggle.slug(key)}/returned",
            "deterministic": {"use_deterministic_algorithms": True} if mode else None,
            **({"key": key} if named else {})}), encoding="utf-8")

    def call(self, *args):
        with mock.patch.dict(os.environ, {"AUDITPAPERS_HOME": str(self.home)}):
            return CliRunner().invoke(main, ["remote", "patchtst-measure", *args])

    def test_it_reads_the_three_measurements_and_keeps_them_in_a_file(self):
        self.kept("kaggle", 2021, 1, 0.3770)
        self.kept("kaggle", 2021, 2, 0.3770)
        self.kept("manual", 2021, 1, 0.3772, shift=0.25)
        for index, seed in enumerate((2022, 2023, 2024, 2025), start=1):
            self.kept("kaggle", seed, 1, 0.3770 + index / 1000, shift=index)
        self.kept("kaggle", 2021, 1, 0.5, epochs=5)                 # another number of epochs: not read
        out = self.call()
        self.assertEqual(out.exit_code, 0, out.output)
        self.assertIn("kaggle-gpu, seed 2021: kaggle-gpu-1 and kaggle-gpu-2 identical", out.output)
        self.assertIn("kaggle-gpu, 5 seeds (2021, 2022, 2023, 2024, 2025): MSE mean 0.379000", out.output)
        self.assertIn("seed 2021: kaggle-gpu-1 against manual-gpu-1: MSE differs by 2.000e-04", out.output)
        self.assertIn("4. the rule between executors (ADR-057)", out.output)
        self.assertIn("seed 2021: kaggle-gpu-1 and manual-gpu-1 agree  (against the seeds of kaggle-gpu: "
                      "MSE 2.000e-04 < 1.581e-03;  MAE 2.000e-04 < 1.581e-03)", out.output)
        self.assertIn("a reproduction is judged by the tolerance of its cell, not by this rule", out.output)
        kept = json.loads((self.work / "patchtst-measure-e100.json").read_text(encoding="utf-8"))
        self.assertEqual(len(kept["across_seeds"][0]["seeds"]), 5)

    def test_a_package_run_by_hand_is_read_under_the_place_it_was_made_for(self):
        self.kept("apuana", 2021, 1, 0.3770, named=True, device="A100")
        self.kept("apuana", 2021, 2, 0.3770, named=True, device="A100")
        self.kept("apuana", 2022, 1, 0.3790, named=True, shift=1.0, device="A100")
        self.kept("colab", 2021, 1, 0.3772, named=True, shift=0.25)
        out = self.call()
        self.assertEqual(out.exit_code, 0, out.output)
        self.assertIn("apuana-gpu, seed 2021: apuana-gpu-1 and apuana-gpu-2 identical  (A100 / A100", out.output)
        self.assertIn("apuana-gpu, 2 seeds (2021, 2022)", out.output)
        self.assertIn("devices: A100", out.output)
        self.assertIn("seed 2021: apuana-gpu-1 against colab-gpu-1: MSE differs by 2.000e-04", out.output)
        self.assertIn("(A100, torch 2.11 / Tesla T4, torch 2.11)", out.output)

    def test_a_repeat_on_another_device_is_said_not_to_be_the_same_executor(self):
        self.kept("apuana", 2021, 1, 0.3770, named=True, device="A100")
        self.kept("apuana", 2021, 2, 0.3771, named=True, shift=0.5, device="V100")
        out = self.call()
        self.assertIn("NOT the same device or release: this repeat does not test the mode", out.output)

    def test_with_no_return_in_the_mode_it_says_what_it_found(self):
        self.kept("kaggle", 2021, 1, 0.3770, mode=False)
        out = self.call()
        self.assertNotEqual(out.exit_code, 0)
        self.assertIn("kaggle-gpu-1, seed 2021: not run in the deterministic mode", out.output)

    def test_with_nothing_to_measure_it_prints_no_empty_sections(self):
        """Final review R-0461: with nothing to measure the command printed the four headings, empty, and
        its closing sentence before it said there was nothing to measure."""
        self.kept("kaggle", 2021, 1, 0.3770, mode=False)
        out = self.call()
        self.assertEqual(out.exit_code, 1, out.output)
        self.assertIn("nothing to measure yet", out.output)
        for heading in ("1. the same executor twice", "2. across seeds on one executor",
                        "3. two executors on the same seed", "4. the rule between executors",
                        "a reproduction is judged by the tolerance of its cell"):
            self.assertNotIn(heading, out.output)

    def test_a_kept_check_that_cannot_be_read_is_named_in_one_line(self):
        """Final review R-0454: a checked.json cut short, or holding no object, ended patchtst-measure and
        patchtst-compare in a traceback."""
        self.kept("kaggle", 2021, 1, 0.3770)
        checked = self.work / kaggle.slug("patchtst-etth1-336-96-e100-s2021-gpu-1") / "checked.json"
        for content in ("", '{"seed": 20', "[1, 2]"):
            checked.write_text(content, encoding="utf-8")
            for command in ("patchtst-measure", "patchtst-compare"):
                with self.subTest(content=content, command=command), \
                        mock.patch.dict(os.environ, {"AUDITPAPERS_HOME": str(self.home)}):
                    out = CliRunner().invoke(main, ["remote", command])
                    self.assertEqual(out.exit_code, 1, out.output)
                    self.assertIsInstance(out.exception, SystemExit, repr(out.exception))
                    self.assertIn(f"{checked}: cannot be read as what a check kept", out.output)


class ThePlace(unittest.TestCase):
    """A package run by hand says where it is meant to run: the place is part of its key."""

    def call(self, *args):
        with tempfile.TemporaryDirectory(prefix="auditpapers-test-") as home, \
                mock.patch.dict(os.environ, {"AUDITPAPERS_HOME": home}):
            out = CliRunner().invoke(main, ["remote", "patchtst-by-hand", "package", *args])
            return out, sorted(Path(home).rglob("*"))

    def test_a_place_is_a_short_plain_name_and_not_the_name_of_the_automated_executor(self):
        for place in ("kaggle", "Apuana", "my cluster", "a", "x" * 17, "apuana-2"):
            with self.subTest(place=place):
                out, written = self.call("--place", place)
                self.assertNotEqual(out.exit_code, 0)
                self.assertIn("--place", out.output)
                self.assertEqual(written, [])

    def test_the_readme_of_the_zip_says_how_to_run_it_on_a_cluster_and_that_it_is_never_sent_from_here(self):
        from auditpapers.executors import manual
        for said in ("#SBATCH --gres=gpu:1", "<partition>", "sbatch", "audit.papers never submits",
                     "keeps no checkpoint", "AP_INPUT_DIR=input AP_OUT_DIR=out AP_JOB_DIR=job python run.py"):
            self.assertIn(said, manual._README)


class NoTestRunsTwice(unittest.TestCase):
    def test_no_test_class_here_inherits_the_tests_of_another(self):
        # tests-suite-P12: TheRule derived from Measurements and ran its nine tests a second time.
        module = sys.modules[__name__]
        cases = [value for value in vars(module).values()
                 if isinstance(value, type) and issubclass(value, unittest.TestCase) and value.__module__ == __name__]
        inherited = sorted(f"{case.__name__}.{name}" for case in cases for base in case.__mro__[1:] if base in cases
                           for name in vars(base) if name.startswith("test"))
        self.assertEqual(inherited, [])

if __name__ == "__main__":
    unittest.main()
