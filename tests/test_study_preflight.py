"""One check before any run (study-run-P12, cli-P7): what a study cannot do, said before it is signed.

`studycheck.preflight` returns every problem of a study that can be known before any run and on any
machine: the design, the tests this code can make, the models it runs or packages and what each
takes, and, given the study's folder, its files. A draft is checked by it, and the grid runner
refuses what it finds before writing anything; the runner adds only what depends on the machine.
"""
import copy
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import _study
import yaml
from _util import ROOT, memory_db
from click.testing import CliRunner
from test_studydraft import parts, split

from auditpapers import gridrun, studycheck, studydraft, third_party
from auditpapers.cli import main

PATCHTST = {"name": "PatchTST", "role": "baseline", "executor": "kaggle",
            "origin": {"kind": "third_party", "manifest": str(ROOT / "third_party" / "patchtst" / "manifest.yaml")},
            "tuning": {"budget_runs": 0}}


class World(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="auditpapers-test-")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.directory = self.root / "study"

    def said(self, body=None, data=None, *, folder=True) -> str:
        self.body = body or _study.body()
        _study.write(self.directory, self.body, data)
        return " | ".join(studycheck.preflight(self.body, self.directory if folder else None))

    def refused_by_the_runner(self, said):
        db = memory_db()
        with self.assertRaisesRegex(gridrun.GridError, said):
            gridrun.run(db, self.root / "home", self.directory)
        self.assertEqual((db.one("SELECT COUNT(*) AS n FROM run")["n"],
                          db.one("SELECT COUNT(*) AS n FROM audit_log")["n"]), (0, 0))


class TheModels(World):
    def test_a_study_the_runner_runs_has_no_problem(self):
        self.assertEqual(self.said(), "")
        self.assertEqual(self.said(_study.body(tuned=True)), "")

    def test_a_trained_model_with_a_value_missing(self):
        body = _study.body()
        del body["models"][0]["configuration"]["max_epochs"]
        self.assertIn("models.DLinear: configuration lacks max_epochs", self.said(body))
        self.refused_by_the_runner("models.DLinear: configuration lacks max_epochs")

    def test_a_local_model_this_code_does_not_have(self):
        body = _study.body()
        body["models"][2]["name"] = "Naive"
        self.assertIn("models.Naive: 'Naive' is not a model that runs here", self.said(body))

    def test_a_value_the_model_does_not_take(self):
        body = _study.body()
        body["models"][0]["configuration"]["dropout"] = 0.1
        self.assertIn("models.DLinear: configuration has dropout, which DLinear does not take", self.said(body))

    def test_a_model_trained_elsewhere_is_checked_as_one_to_package(self):
        # `study run` leaves it unpackaged while the study is unsigned; once signed it would refuse it.
        body = _study.body()
        body["models"].append(copy.deepcopy(PATCHTST))
        found = self.said(body)
        self.assertIn("models.PatchTST: the pinned configuration is for a look-back of", found)
        self.assertIn("models.PatchTST: synth is generated here: a model trained elsewhere needs a dataset file",
                      found)
        self.assertEqual(gridrun.run(memory_db(), self.root / "home", self.directory, limit=1)["remote"], 4)

    def test_a_batch_size_that_is_not_a_whole_number_is_a_problem(self):
        """Final review R-0081: a batch size written as text ended the check in a TypeError instead of a problem line."""
        written = _study.body()
        written["models"][0]["configuration"]["batch_size"] = "32"
        mixed = _study.body(tuned=True)
        mixed["models"][0]["tuning"]["space"] = {"batch_size": [32, "64"]}
        for body in (written, mixed):
            for folder in (True, False):
                self.assertIn("models.DLinear: batch_size must be a whole number above 0",
                              self.said(copy.deepcopy(body), folder=folder))

    def test_a_space_that_does_not_list_its_batch_values_is_a_problem(self):
        """Final review R-0081: a space value that is not a list ended the check in a TypeError instead of a problem line."""
        for name, value in (("batch_size", 64), ("drop_last_train", True)):
            body = _study.body(tuned=True)
            body["models"][0]["tuning"]["space"] = {name: value}
            for folder in (True, False):
                self.assertIn(f"models.DLinear: tuning.space.{name} must list its values",
                              self.said(copy.deepcopy(body), folder=folder))


class TheTests(World):
    def test_a_statistic_this_code_does_not_have(self):
        body = _study.body()
        body["hypotheses"][0]["test"]["statistic"] = "wilcoxon_signed_rank"
        self.assertIn("H1 asks for wilcoxon_signed_rank: this code has diebold_mariano", self.said(body))


class TheFiles(World):
    def test_a_dataset_manifest_that_cannot_be_read(self):
        self.said()
        (self.directory / "dataset_manifest.yaml").unlink()
        self.assertIn("datasets.synth: its manifest cannot be read",
                      " | ".join(studycheck.preflight(self.body, self.directory)))
        self.refused_by_the_runner("datasets.synth: its manifest cannot be read")

    def test_a_range_of_the_split_that_holds_no_window(self):
        data = _study.manifest()
        data["split"] = {"scheme": "written for the test", "train": [0, 790], "val": [790, 800], "test": [800, 1000]}
        found = self.said(data=data)
        self.assertEqual(found, "synth-24-12: the val range holds no complete window")
        self.refused_by_the_runner("synth-24-12: the val range holds no complete window")

    def test_a_training_range_with_fewer_windows_than_one_batch(self):
        # DLinear.fit needs one training batch (the last short one is dropped) and one validation window.
        data = _study.manifest()
        data["split"] = {"scheme": "written for the test", "train": [0, 60], "val": [60, 800], "test": [800, 1000]}
        found = self.said(data=data)
        self.assertIn("synth-24-12: the train range holds 25 complete windows, fewer than one training batch of "
                      "models.DLinear (32)", found)
        self.refused_by_the_runner("fewer than one training batch of models.DLinear")
        body = _study.body()
        for item in body["models"][:2]:
            item["configuration"]["drop_last_train"] = False
        self.assertEqual(self.said(body, data), "")

    def test_the_batch_checked_is_the_smallest_of_the_points_the_budget_keeps(self):
        """Final review R-0172: the batch was read from the whole space, one name at a time, so a point the budget
        cuts off hid the batch of the points it keeps."""
        few = _study.manifest()  # 25 training windows for the cell synth-24-12
        few["split"] = {"scheme": "written for the test", "train": [0, 60], "val": [60, 800], "test": [800, 1000]}
        body = _study.body(tuned=True)
        for item in body["models"][:2]:
            item["tuning"]["space"] = {"drop_last_train": [True, False], "batch_size": [64, 128]}
        self.assertIn("synth-24-12: the train range holds 25 complete windows, fewer than one training batch of "
                      "models.DLinear (64)", self.said(body, few))
        some = _study.manifest()  # 65 training windows for the cell synth-24-12
        some["split"] = {"scheme": "written for the test", "train": [0, 100], "val": [100, 800], "test": [800, 1000]}
        body = _study.body(tuned=True)
        for item in body["models"][:2]:
            item["tuning"].update(budget_runs=1, space={"batch_size": [256, 32]})
        self.assertIn("synth-24-12: the train range holds 65 complete windows, fewer than one training batch of "
                      "models.DLinear (256)", self.said(body, some))

    def test_a_range_outside_the_rows_of_the_dataset(self):
        data = _study.manifest()
        data["split"] = {"scheme": "written for the test", "train": [0, 600], "val": [600, 800], "test": [800, 1200]}
        self.assertIn("datasets.synth: the test range [800, 1200] is outside its 1000 rows", self.said(data=data))

    def test_without_the_folder_only_what_the_protocol_says_is_checked(self):
        self.said()
        (self.directory / "dataset_manifest.yaml").unlink()
        self.assertEqual(studycheck.preflight(self.body), [])

    def test_the_file_of_an_agent_model_is_one_of_the_files(self):
        body = _study.body()
        body["models"].append({"name": "Written", "role": "baseline", "tuning": {"budget_runs": 0},
                               "origin": {"kind": "agent", "file": "models/written.py", "sha256": "a" * 64}})
        self.assertIn("models.Written: models/written.py is not in the study's folder", self.said(body))
        self.assertNotIn("Written", self.said(body, folder=False))


class TheCommands(World):
    """`study check` and `study sign` call `studycheck.preflight` with the study's folder, so they say
    what it says of a study in its folder."""

    def commands(self, body=None, data=None):
        self.said(body, data)
        home = self.root / "home"
        checked = CliRunner().invoke(main, ["study", "check", str(self.directory)])
        with mock.patch.dict(os.environ, {"AUDITPAPERS_HOME": str(home)}):
            os.environ.pop("AUDITPAPERS_DB_URL", None)
            signed = CliRunner().invoke(main, ["study", "sign", str(self.directory), "--yes"])
        return checked, signed

    def refused(self, said, body=None, data=None):
        checked, signed = self.commands(body, data)
        self.assertNotEqual(checked.exit_code, 0, checked.output)
        self.assertIn(f"problem: {said}", checked.output)
        self.assertNotEqual(signed.exit_code, 0, signed.output)
        self.assertIn(said, signed.output)
        self.assertFalse((self.directory / "protocol.lock.json").exists())

    def test_a_configuration_the_runner_would_refuse(self):
        body = _study.body()
        del body["models"][0]["configuration"]["max_epochs"]
        self.refused("models.DLinear: configuration lacks max_epochs", body)

    def test_a_test_the_conclusion_would_refuse(self):
        body = _study.body()
        body["hypotheses"][0]["test"]["statistic"] = "wilcoxon_signed_rank"
        self.refused("H1 asks for wilcoxon_signed_rank: this code has diebold_mariano", body)

    def test_a_split_with_a_range_that_holds_no_window(self):
        data = _study.manifest()
        data["split"] = {"scheme": "written for the test", "train": [0, 790], "val": [790, 800], "test": [800, 1000]}
        self.refused("synth-24-12: the val range holds no complete window", data=data)

    def test_a_study_with_no_problem_is_still_checked_and_signed(self):
        checked, signed = self.commands()
        self.assertEqual(checked.exit_code, 0, checked.output)
        self.assertIn("no problem found by the checks", checked.output)
        self.assertEqual(signed.exit_code, 0, signed.output)
        self.assertTrue((self.directory / "protocol.lock.json").exists())


class TheDraft(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="auditpapers-test-")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.request, self.proposal = parts()
        self.source = self.root / "asked"
        self.source.mkdir()
        (self.source / "dataset_manifest.yaml").write_text(yaml.safe_dump(_study.manifest(), sort_keys=False),
                                                         encoding="utf-8")

    def test_a_draft_is_written_with_the_dataset_manifest_found_beside_the_request(self):
        draft, problems = studydraft.assemble(self.request, self.proposal)
        self.assertEqual(problems, [])
        files = studydraft.write(self.root / "drafted", draft, request=self.request,
                                 reasons=self.proposal["reasons"], source=self.source)
        self.assertIn(self.root / "drafted" / "dataset_manifest.yaml", files)
        self.assertEqual(studycheck.preflight(draft, self.root / "drafted"), [])

    def outside(self):
        """The request names its dataset manifest outside its own folder, as the project's example does."""
        (self.root / "data").mkdir()
        (self.source / "dataset_manifest.yaml").rename(self.root / "data" / "dataset_manifest.yaml")
        self.request["datasets"][0]["manifest"] = "../data/dataset_manifest.yaml"
        draft, problems = studydraft.assemble(self.request, self.proposal)
        self.assertEqual(problems, [])
        return draft

    def test_a_manifest_outside_the_folder_of_the_request_is_reached_from_the_new_folder(self):
        """Seen with a real planner (2026-12-20): the words of the request, read from a folder at another depth,
        pointed nowhere, and the draft of the project's own example failed `study check`."""
        draft = self.outside()
        target = self.root / "deeper" / "drafted"
        files = studydraft.write(target, draft, request=self.request, reasons=self.proposal["reasons"],
                                 source=self.source)
        self.assertEqual(sorted(path.name for path in files), ["PLANNER.md", "protocol.yaml", "request.yaml"])
        written = yaml.safe_load((target / "protocol.yaml").read_text(encoding="utf-8"))
        self.assertEqual(written["datasets"][0]["manifest"], "../../data/dataset_manifest.yaml")
        self.assertEqual({**written, "datasets": draft["datasets"]}, draft)        # nothing else differs
        self.assertEqual(studycheck.preflight(written, target), [])
        # The owner's words stay as he wrote them, beside the draft.
        kept = yaml.safe_load((target / "request.yaml").read_text(encoding="utf-8"))
        self.assertEqual(kept["datasets"][0]["manifest"], "../data/dataset_manifest.yaml")
        checked = CliRunner().invoke(main, ["study", "check", str(target)])
        self.assertEqual(checked.exit_code, 0, checked.output)

    def test_what_changed_is_said_and_the_draft_given_is_left_as_it_was(self):
        draft = self.outside()
        before = copy.deepcopy(draft)
        body, changed = studydraft.relocated(draft, self.source, self.root / "deeper" / "drafted")
        self.assertEqual(changed, [("datasets.synth.manifest", "../data/dataset_manifest.yaml",
                                    "../../data/dataset_manifest.yaml")])
        self.assertEqual(body["datasets"][0]["manifest"], "../../data/dataset_manifest.yaml")
        self.assertEqual(draft, before)
        # At the depth of the request the same words reach the same file: nothing changes.
        self.assertEqual(studydraft.relocated(draft, self.source, self.root / "beside"), (draft, []))
        self.assertEqual(studydraft.relocated(draft, None, self.root / "deeper" / "drafted"), (draft, []))

    def test_a_manifest_that_is_not_found_from_the_request_stays_as_written_and_is_said_missing(self):
        draft = self.outside()
        (self.root / "data" / "dataset_manifest.yaml").unlink()
        target = self.root / "deeper" / "drafted"
        studydraft.write(target, draft, request=self.request, reasons=self.proposal["reasons"], source=self.source)
        written = yaml.safe_load((target / "protocol.yaml").read_text(encoding="utf-8"))
        self.assertEqual(written, draft)
        checked = CliRunner().invoke(main, ["study", "check", str(target)])
        self.assertNotEqual(checked.exit_code, 0, checked.output)
        self.assertIn("problem: datasets.synth: its manifest cannot be read", checked.output)

    def test_the_manifest_of_a_third_party_model_outside_the_folder_is_reached_with_its_lock(self):
        body = _study.body()
        body["task"].update(lookbacks=[336], horizons=[96])
        body["hypotheses"][0]["cells"] = {"horizons": [96]}
        named = os.path.relpath(ROOT / "third_party" / "patchtst" / "manifest.yaml", self.source).replace(os.sep, "/")
        body["models"].append({**copy.deepcopy(PATCHTST), "origin": {"kind": "third_party", "manifest": named}})
        request, proposal = split(body)
        draft, problems = studydraft.assemble(request, proposal)
        self.assertEqual(problems, [])
        target = self.root / "deeper" / "drafted"
        files = studydraft.write(target, draft, request=request, reasons=proposal["reasons"], source=self.source)
        self.assertNotIn(third_party.LOCK, [path.name for path in files])       # outside: reached, not copied
        written = yaml.safe_load((target / "protocol.yaml").read_text(encoding="utf-8"))
        reached = (target / written["models"][-1]["origin"]["manifest"]).resolve()
        self.assertEqual(reached, (ROOT / "third_party" / "patchtst" / "manifest.yaml").resolve())
        self.assertTrue(reached.with_name(third_party.LOCK).is_file())
        self.assertNotIn("manifest", " | ".join(studycheck.preflight(written, target)))

    def test_the_lock_beside_a_third_party_manifest_is_copied_with_it(self):
        # Without its lock, the draft's first packaging would fetch the archive again and pin it anew.
        pinned = self.source / "third_party" / "patchtst"
        pinned.mkdir(parents=True)
        for name in ("manifest.yaml", third_party.LOCK):
            shutil.copyfile(ROOT / "third_party" / "patchtst" / name, pinned / name)
        body = _study.body()
        body["task"].update(lookbacks=[336], horizons=[96])
        body["hypotheses"][0]["cells"] = {"horizons": [96]}
        body["models"].append({**copy.deepcopy(PATCHTST),
                               "origin": {"kind": "third_party", "manifest": "third_party/patchtst/manifest.yaml"}})
        request, proposal = split(body)
        draft, problems = studydraft.assemble(request, proposal)
        self.assertEqual(problems, [])
        files = studydraft.write(self.root / "drafted", draft, request=request, reasons=proposal["reasons"],
                                 source=self.source)
        copied = self.root / "drafted" / "third_party" / "patchtst"
        self.assertIn(copied / "manifest.yaml", files)
        self.assertIn(copied / third_party.LOCK, files)
        self.assertEqual((copied / third_party.LOCK).read_bytes(), (pinned / third_party.LOCK).read_bytes())


if __name__ == "__main__":
    unittest.main()
