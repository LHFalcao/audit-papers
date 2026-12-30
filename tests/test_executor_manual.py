"""A job run by hand: one zip out, one folder back, accepted only if it is this package's."""

import json
import os
import shutil
import subprocess
import sys
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
from _util import temp_home

from auditpapers import remote_smoke, training
from auditpapers.executors import kaggle, manual
from auditpapers.executors.base import ExecutorError
from auditpapers.hashing import sha256_file


class ByHand(unittest.TestCase):
    def setUp(self):
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.spec = remote_smoke.smoke_package(self.root / "package")
        self.built = manual.build_package(self.spec, "by-hand-key", self.root / "work")

    def run_there(self, built=None, name="there") -> Path:
        """Unpack the zip somewhere else and run it as its README says, with relative paths."""
        there = self.root / name
        with zipfile.ZipFile((built or self.built)["archive"]) as packed:
            packed.extractall(there)
        environment = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT", "PYTHONPATH") if k in os.environ}
        environment.update(AP_INPUT_DIR="input", AP_OUT_DIR="out", AP_JOB_DIR="job")
        done = subprocess.run([sys.executable, "run.py"], cwd=there, env=environment, capture_output=True,
                              text=True, check=False)
        self.assertEqual(done.returncode, 0, done.stderr)
        return there / "out"

    def test_the_zip_holds_the_inputs_the_script_and_the_note_and_nothing_else(self):
        with zipfile.ZipFile(self.built["archive"]) as packed:
            self.assertEqual(sorted(packed.namelist()),
                             ["README.txt", "input/code.zip", "input/data.zip", "run.py"])
            self.assertIn("AP_INPUT_DIR=input", packed.read("README.txt").decode("utf-8"))
        self.assertEqual(manual.find("by-hand-key", self.root / "work"), self.built["staged_dir"])
        self.assertIsNone(manual.find("another-key", self.root / "work"))

    def test_every_entry_of_the_zip_unpacks_readable_wherever_it_was_built(self):
        """Final review R-0168: the entries carried no permissions, so `unzip` gave run.py the mode 000."""
        with zipfile.ZipFile(self.built["archive"]) as packed:
            for info in packed.infolist():
                with self.subTest(info.filename):
                    self.assertEqual((info.create_system, info.external_attr >> 16), (3, 0o100644))

    def test_a_return_as_a_folder_or_as_a_zip_is_accepted_and_checked(self):
        out = self.run_there()
        collected, folder = manual.accept(self.built["staged_dir"], out)
        self.assertEqual(sorted(item.name for item in collected), ["environment.json", "predictions.npy"])
        self.assertTrue(remote_smoke.smoke_check(folder)["identical"])
        packed = shutil.make_archive(str(self.root / "returned"), "zip", root_dir=out.parent, base_dir="out")
        collected, folder = manual.accept(self.built["staged_dir"], packed)
        self.assertEqual(len(collected), 2)
        self.assertEqual(folder, self.built["staged_dir"] / "returned" / "out")
        self.assertTrue(remote_smoke.smoke_check(folder)["identical"])

    def test_a_file_changed_on_the_way_back_is_refused(self):
        out = self.run_there()
        predictions = np.load(out / "predictions.npy")
        np.save(out / "predictions.npy", predictions + 1e-9)
        with self.assertRaisesRegex(ExecutorError, "hash changed"):
            manual.accept(self.built["staged_dir"], out)

    def test_the_return_of_another_package_is_refused(self):
        other_spec = remote_smoke.smoke_package(self.root / "other-package", timeout_s=60)
        (Path(other_spec.data_dir) / "job.json").write_text(json.dumps({"horizon": 12, "lookback": 96}),
                                                            encoding="utf-8")
        other = manual.build_package(other_spec, "other-key", self.root / "work")
        out = self.run_there(other, "elsewhere")
        with self.assertRaisesRegex(ExecutorError, "another package"):
            manual.accept(self.built["staged_dir"], out)
        self.assertEqual(len(manual.accept(other["staged_dir"], out)[0]), 2)

    def test_a_refused_archive_leaves_the_return_accepted_before_as_it_was(self):
        out = self.run_there()
        packed = shutil.make_archive(str(self.root / "returned"), "zip", root_dir=out.parent, base_dir="out")
        collected, folder = manual.accept(self.built["staged_dir"], packed)
        self.assertEqual(folder, self.built["staged_dir"] / "returned" / "out")
        self.assertTrue(all(item.path.parent == folder and sha256_file(item.path) == item.sha256 for item in collected))
        accepted = {path.name: sha256_file(path) for path in folder.iterdir()}
        beside = sorted(path.name for path in self.built["staged_dir"].iterdir())
        other_spec = remote_smoke.smoke_package(self.root / "other-package", timeout_s=60)
        (Path(other_spec.data_dir) / "job.json").write_text(json.dumps({"horizon": 12, "lookback": 96}),
                                                            encoding="utf-8")
        other = manual.build_package(other_spec, "other-key", self.root / "work")
        elsewhere = self.run_there(other, "elsewhere")
        refused = shutil.make_archive(str(self.root / "refused"), "zip", root_dir=elsewhere.parent, base_dir="out")
        escaping = self.root / "escaping.zip"
        with zipfile.ZipFile(escaping, "w") as bad:
            bad.writestr("../../escaped.txt", "x")
        (self.root / "not.zip").write_text("not a zip", encoding="utf-8")
        for archive, said in ((refused, "another package"), (escaping, "outside itself"),
                              (self.root / "not.zip", "cannot be read")):
            with self.assertRaisesRegex(ExecutorError, said):
                manual.accept(self.built["staged_dir"], archive)
            self.assertEqual({path.name: sha256_file(path) for path in folder.iterdir()}, accepted, said)
            self.assertEqual(sorted(path.name for path in self.built["staged_dir"].iterdir()), beside, said)

    def test_a_return_the_check_of_its_content_refuses_leaves_the_return_accepted_before_as_it_was(self):
        out = self.run_there()
        packed = shutil.make_archive(str(self.root / "returned"), "zip", root_dir=out.parent, base_dir="out")
        seen = []
        _, folder = manual.accept(self.built["staged_dir"], packed,
                                  check=lambda candidate: seen.append(sha256_file(candidate / "predictions.npy")))
        self.assertEqual(seen, [sha256_file(out / "predictions.npy")])
        kept = {path.name: sha256_file(path) for path in folder.iterdir()}
        beside = sorted(path.name for path in self.built["staged_dir"].iterdir())
        diverged = self.root / "diverged" / "out"           # the same package, run again elsewhere: NaN
        shutil.copytree(out, diverged)
        values = np.load(diverged / "predictions.npy")
        values[0, 0, 0] = np.nan
        np.save(diverged / "predictions.npy", values)
        report = json.loads((diverged / kaggle.RETURN_FILE).read_text(encoding="utf-8"))
        report["outputs"]["predictions.npy"] = sha256_file(diverged / "predictions.npy")
        (diverged / kaggle.RETURN_FILE).write_text(json.dumps(report), encoding="utf-8")
        again = shutil.make_archive(str(self.root / "again"), "zip", root_dir=diverged.parent, base_dir="out")

        def finite(candidate: Path) -> None:
            if not np.isfinite(np.load(candidate / "predictions.npy")).all():
                raise ExecutorError("the returned predictions hold NaN or infinity")
        for returned in (again, diverged):
            with self.subTest(Path(returned).name):
                with self.assertRaisesRegex(ExecutorError, "NaN"):
                    manual.accept(self.built["staged_dir"], returned, check=finite)
                self.assertEqual({path.name: sha256_file(path) for path in folder.iterdir()}, kept)
                self.assertEqual(sorted(path.name for path in self.built["staged_dir"].iterdir()), beside)
        self.assertEqual(len(manual.accept(self.built["staged_dir"], again)[0]), 2)   # the hashes alone pass

    def test_an_accepted_folder_is_kept_beside_its_package_and_a_failed_copy_leaves_the_one_kept_before(self):
        """Final review R-0063: keeping a returned folder was done in the command, where no test of the
        executor reached it."""
        staged, out = self.built["staged_dir"], self.run_there()
        manual.refuse_folder(staged, out)
        collected, folder = manual.accept(staged, out)
        kept = manual.keep_folder(staged, out, folder)
        self.assertEqual(kept, (staged / "returned").resolve())
        self.assertEqual({item.name: sha256_file(kept / item.name) for item in collected},
                         {item.name: item.sha256 for item in collected})
        # The kept folder given again is not copied onto itself.
        manual.refuse_folder(staged, kept)
        self.assertEqual(manual.keep_folder(staged, kept, kept), kept)
        before = {path.name: sha256_file(path) for path in kept.iterdir()}
        beside = sorted(path.name for path in staged.iterdir())
        with mock.patch.object(manual.shutil, "copytree", side_effect=OSError("the disk is full")), \
                self.assertRaisesRegex(OSError, "disk is full"):
            manual.keep_folder(staged, out, folder)
        self.assertEqual({path.name: sha256_file(path) for path in kept.iterdir()}, before)
        self.assertEqual(sorted(path.name for path in staged.iterdir()), beside)
        # A zip is kept by `accept` itself: the folder it names comes back as it was given.
        packed = shutil.make_archive(str(self.root / "returned"), "zip", root_dir=out.parent, base_dir="out")
        manual.refuse_folder(staged, packed)
        _, unpacked = manual.accept(staged, packed)
        self.assertEqual(manual.keep_folder(staged, packed, unpacked), unpacked)

    def test_a_folder_that_holds_the_package_or_a_symbolic_link_is_refused(self):
        """Final review R-0063: the two refusals of a returned folder were run by no test."""
        staged = self.built["staged_dir"]
        for holding in (staged, staged.parent):
            with self.assertRaisesRegex(ExecutorError, "a folder that holds the package itself"):
                manual.refuse_folder(staged, holding)
        out = self.run_there()
        link = out / "linked"
        try:
            link.symlink_to(self.root / "package", target_is_directory=True)
        except (OSError, NotImplementedError) as error:
            self.skipTest(f"no symbolic links on this system: {error}")
        with self.assertRaisesRegex(ExecutorError, "holds a symbolic link: refused"):
            manual.refuse_folder(staged, out)
        self.assertFalse((staged / "returned").exists())

    def test_a_return_that_does_not_name_its_package_is_refused_when_brought_by_hand(self):
        out = self.run_there()
        report = json.loads((out / kaggle.RETURN_FILE).read_text(encoding="utf-8"))
        del report["staged_sha256"]
        (out / kaggle.RETURN_FILE).write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaisesRegex(ExecutorError, "another package"):
            manual.accept(self.built["staged_dir"], out)
        self.assertEqual(len(kaggle.validate_return(self.built["staged_dir"], out)), 2)

    def test_a_job_that_failed_or_a_return_without_its_report_is_refused(self):
        out = self.run_there()
        report = json.loads((out / kaggle.RETURN_FILE).read_text(encoding="utf-8"))
        (out / kaggle.RETURN_FILE).write_text(json.dumps({**report, "exit_code": 1}), encoding="utf-8")
        with self.assertRaisesRegex(ExecutorError, "failure"):
            manual.accept(self.built["staged_dir"], out)
        (out / kaggle.RETURN_FILE).unlink()
        with self.assertRaisesRegex(ExecutorError, "0 files named"):
            manual.accept(self.built["staged_dir"], out)

    def test_what_a_failing_job_said_comes_back_with_the_refusal(self):
        spec = remote_smoke.smoke_package(self.root / "failing-package")
        (Path(spec.code_dir) / remote_smoke.ENTRY).write_text(
            "raise SystemExit('the job asks for something this machine has not')\n", encoding="utf-8")
        built = manual.build_package(spec, "failing-key", self.root / "work")
        there = self.root / "failing"
        with zipfile.ZipFile(built["archive"]) as packed:
            packed.extractall(there)
        environment = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT", "PYTHONPATH") if k in os.environ}
        environment.update(AP_INPUT_DIR="input", AP_OUT_DIR="out", AP_JOB_DIR="job")
        done = subprocess.run([sys.executable, "run.py"], cwd=there, env=environment, capture_output=True,
                              text=True, check=False)
        self.assertEqual(done.returncode, 1)
        self.assertIn("this machine has not", done.stderr)
        with self.assertRaisesRegex(ExecutorError, "exit code 1, it said: the job asks for something"):
            manual.accept(built["staged_dir"], there / "out")

    def test_an_archive_that_writes_outside_itself_is_refused(self):
        bad = self.root / "bad.zip"
        with zipfile.ZipFile(bad, "w") as packed:
            packed.writestr("../../escaped.txt", "x")
        with self.assertRaisesRegex(ExecutorError, "outside itself"):
            manual.accept(self.built["staged_dir"], bad)
        self.assertFalse((self.root / "escaped.txt").exists())
        with self.assertRaisesRegex(ExecutorError, "cannot be read"):
            (self.root / "not.zip").write_text("not a zip", encoding="utf-8")
            manual.accept(self.built["staged_dir"], self.root / "not.zip")


class Compared(unittest.TestCase):
    def setUp(self):
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def returned(self, label: str, values: np.ndarray) -> Path:
        folder = self.root / label
        folder.mkdir()
        np.save(folder / "predictions.npy", values.astype(np.float32))
        return folder

    def test_the_distance_between_runs_is_measured_pair_by_pair(self):
        base = np.zeros((4, 3, 2))
        moved = base.copy()
        moved[0, 0, 0] = 0.5
        found = training.compare_returns({"a": self.returned("a", base), "b": self.returned("b", base),
                                          "c": self.returned("c", moved)})
        pairs = {(pair["first"], pair["second"]): pair for pair in found["pairs"]}
        self.assertEqual(sorted(pairs), [("a", "b"), ("a", "c"), ("b", "c")])
        self.assertTrue(pairs[("a", "b")]["identical"])
        self.assertFalse(pairs[("a", "c")]["identical"])
        self.assertAlmostEqual(pairs[("a", "c")]["max_abs_difference"], 0.5)
        self.assertAlmostEqual(pairs[("a", "c")]["mean_abs_difference"], 0.5 / 24)

    def test_one_run_or_two_shapes_cannot_be_compared(self):
        only = {"a": self.returned("a", np.zeros((2, 2, 2)))}
        with self.assertRaisesRegex(ExecutorError, "at least two"):
            training.compare_returns(only)
        with self.assertRaisesRegex(ExecutorError, "different shapes"):
            training.compare_returns({**only, "b": self.returned("b", np.zeros((3, 2, 2)))})
        with self.assertRaisesRegex(ExecutorError, "cannot be read"):
            training.compare_returns({**only, "missing": self.root / "nowhere"})


if __name__ == "__main__":
    unittest.main()
