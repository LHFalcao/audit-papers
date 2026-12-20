"""The judge of gate 4 and the runs of a study that were trained elsewhere (conclusions-P10).

A run trained elsewhere is recorded from what came back (`gridrun.record`, `deeprun.record`):
its configuration is the job it was sent, with the study and the kind of run in ``job.plan``
and the cell in ``job.cell``, and it carries the key of the planned run it answers. The tables
and the tests read such a run by its key; the judge reads it too, as the ablation or the
reference of its cell, and the self-containment check knows its horizon.

The first tests use the made-up numbers of `test_conclusions_study`; the last concludes a
study whose ablation is trained elsewhere, its returns written here as the job would leave them.
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import _study
import numpy as np
import yaml
from _training_world import github
from _util import ROOT, memory_db
from test_conclusions_selfcontained import Judged
from test_conclusions_study import GOOD, STUDY, A, B, World, cell, target

from auditpapers import conclude, conclusions, design, gridrun, invalidation, pilot, protocol
from auditpapers.data.ett import load_ett
from auditpapers.data.fetch import locate
from auditpapers.data.windows import Split, prepare
from auditpapers.executors import kaggle
from auditpapers.hashing import sha256_file
from auditpapers.jobs import train_patchtst
from auditpapers.provenance import Provenance

CORRECTOR = Provenance("tool:metrics", "tests", run_ref="rec_test")
ROLES = {"studied": "studied", "ablation": "ablation", "baseline": "baseline", "reference": "reference"}


def job(model, where, kind, seed, *, dataset=None):
    """The configuration of a run trained elsewhere, as `deeprun.record` keeps it: the job it was sent."""
    name, lookback, horizon = where.rsplit("-", 2)
    key = f"run-{model}-{where}-{seed}"
    return {"job": {"plan": {"study": "s", "key": key, "kind": kind, "tuning_point": None, "selection": None},
                    "cell": {"dataset": dataset or name, "lookback": int(lookback), "horizon": int(horizon)},
                    "lookback": int(lookback), "horizon": int(horizon), "seed": seed},
            "job_key": key}


class Elsewhere:
    """A world of `test_conclusions_study` whose models in ``elsewhere`` were trained elsewhere."""

    def __init__(self, elsewhere, runs, **more):
        self.elsewhere = elsewhere
        super().__init__(runs, **more)

    def _add(self, table, **row):
        said = row.get("config_json")
        if table == "run" and said.get("model") in self.elsewhere:
            where = f"{said['dataset']}-{said['lookback']}-{said['horizon']}"
            row["config_json"] = job(said["model"], where, said["kind"], row["seed"], dataset=self.named)
        return super()._add(table, **row)

    named = None    # the name the job gives the dataset, when it is not the study's


class Returned(Elsewhere, World):
    pass


class ReturnedJudged(Elsewhere, Judged):
    pass


class Planned(Returned):
    """The protocol is a study that plans the runs (`design.runs`), and every run carries the key of the
    planned run it answers. The jobs name the dataset by the file they were sent, not by the study's name."""

    named = "Series.csv"

    def __init__(self, elsewhere, runs, **more):
        self.body = {"id": "s", "datasets": [{"name": "Series", "manifest": "m.yaml"}],
                     "task": {"kind": "multivariate_forecasting", "lookbacks": [336], "horizons": [96, 720]},
                     "seeds": [1, 2, 3],
                     "models": [{"name": name, "role": ROLES[role], "tuning": {"budget_runs": 0}}
                                for name, role in STUDY["roles"].items()]}
        self.keys = {(run.cell.id, run.model, run.seed): run.key for run in design.runs(self.body)}
        super().__init__(elsewhere, runs, **more)

    def _add(self, table, **row):
        if table == "protocol":
            row["body_json"] = {**self.body, **row["body_json"]}
        if table == "run" and row["config_json"].get("kind") == "final":
            said = row["config_json"]
            where = f"{said['dataset']}-{said['lookback']}-{said['horizon']}"
            seed = None if STUDY["roles"][said["model"]] == "reference" else row["seed"]
            row["plan_key"] = self.keys[(where, said["model"], seed)]
        return super()._add(table, **row)


class TheJudge(unittest.TestCase):
    def test_an_ablation_trained_elsewhere_is_heard(self):
        world = Returned(("Ablated",), cell(A, ablated=GOOD))
        assessment, arguments = world.verdict(world.claim(A))
        self.assertEqual(assessment, "refuted")
        self.assertIn("the ablation Ablated reaches 0.3781 against 0.3781", arguments)
        self.assertNotIn("no ablation was recorded", arguments)

    def test_an_ablation_trained_elsewhere_is_heard_in_its_own_cell_only(self):
        world = Returned(("Ablated",), [*cell(A), *cell(B, ablated=GOOD)])
        self.assertEqual(world.verdict(world.claim(A)), ("supported", ""))
        self.assertEqual(world.verdict(world.claim(B))[0], "refuted")

    def test_a_tuning_run_trained_elsewhere_is_not_read(self):
        world = Returned(("Ablated",), [*cell(A), ("Ablated", A, "tuning", GOOD)])
        self.assertEqual(world.verdict(world.claim(A)), ("supported", ""))

    def test_a_reference_trained_elsewhere_that_misses_its_target_refutes_the_reproduction(self):
        world = Returned(("Naive",), cell(A), targets=[target("Studied", 0.378), target("Naive", 0.80)])
        assessment, arguments = world.verdict(world.claim(A, kind="reproduction"))
        self.assertEqual(assessment, "refuted")
        self.assertIn("Naive missed its registered tolerance on mse (1.2944 against 0.8", arguments)
        self.assertNotIn("no current value here", arguments)

    def test_a_reference_trained_elsewhere_is_the_naive_baseline_of_the_mechanism(self):
        world = Returned(("Naive",), cell(A, naive=(0.30,)))
        assessment, arguments = world.verdict(world.claim(A))
        self.assertEqual(assessment, "refuted")
        self.assertIn("does not beat the naive baseline (0.3781 against 0.3000)", arguments)

    def test_the_key_of_the_planned_run_places_a_run_the_job_names_otherwise(self):
        # The job names the dataset by its file: read from the job alone, the run would be of no cell here.
        world = Planned(("Ablated",), [*cell(A), *cell(B, ablated=GOOD)])
        self.assertEqual(world.verdict(world.claim(A)), ("supported", ""))
        assessment, arguments = world.verdict(world.claim(B))
        self.assertEqual(assessment, "refuted")
        self.assertIn("the ablation Ablated reaches 0.3781 against 0.3781", arguments)


class ARepeatedRun(unittest.TestCase):
    """A planned run answered twice: the tables, the tests and the claims read the first completed run of its
    key (`conclude._rows`, `hypotheses.predictions`); the judge reads the same one."""

    def test_the_judge_reads_only_the_run_that_answers_a_planned_run(self):
        world = Planned(("Ablated",), cell(A))
        # A second run of the ablation's first seed, made later under the same key: alone it would have the
        # ablation do better than the studied model.
        world._runs("Ablated", A, "final", (0.10,))
        self.assertEqual(world.verdict(world.claim(A)), ("supported", ""))

    def test_a_repeated_run_made_here_is_not_read_either(self):
        world = Planned((), cell(A))
        world._runs("Ablated", A, "final", (0.10,))
        self.assertEqual(world.verdict(world.claim(A)), ("supported", ""))

    def test_a_repeated_reference_is_not_read(self):
        world = Planned(("Naive",), cell(A), targets=[target("Studied", 0.378), target("Naive", 1.2944)])
        # Read with the first, the repeat would have the reference miss the target it meets.
        world._runs("Naive", A, "final", (0.30,))
        self.assertEqual(world.verdict(world.claim(A, kind="reproduction")), ("supported", ""))


class WhatTheEvidenceSays(unittest.TestCase):
    def test_the_horizon_of_evidence_trained_elsewhere_is_asked_for(self):
        world = ReturnedJudged(("Studied",), cell(A))
        claim = world.written("Studied: the part removed in Ablated explains the MSE of 0.3781 on Series.")
        assessment, arguments = world.judged(claim)
        self.assertEqual(assessment, "weak")
        self.assertIn("does not read on its own (C003): does not name the horizon 96 of its cell",
                      [argument["text"] for argument in arguments])

    def test_the_study_of_a_grid_trained_elsewhere_is_known(self):
        world = Returned(("Studied", "Ablated", "Naive"), cell(A))
        self.assertEqual(conclusions.study_of(world.db, world.experiment), "s")


_CODE_STATE = None


def returned(root: Path, home: Path, directory: Path, body: dict, key: str, *, noise: float,
             again: int = 0) -> Path:
    """What the job of one package leaves when run by hand: predictions that are the future of the test
    windows plus ``noise``, its log, and the report of its bootstrap. ``again``: the how-manyeth return of
    the same package, in its own folder."""
    staged = home / "remote" / "study" / body["id"] / kaggle.slug(key)
    manifest = json.loads((staged / kaggle.MANIFEST).read_text(encoding="utf-8"))
    data = yaml.safe_load((directory / "dataset_manifest.yaml").read_text(encoding="utf-8"))
    _, values = load_ett(locate(home, data))
    ready = prepare(values, Split.from_dict({part: data["split"][part] for part in ("train", "val", "test")}), 24, 8)
    origins = ready.origins("test")
    inputs, future = ready.inputs(origins), ready.targets(origins)
    out = root / (f"out-{key}" if not again else f"out-{key}-{again}")
    out.mkdir()
    rng = np.random.default_rng(len(key))
    np.save(out / "predictions.npy", (future + noise * rng.normal(size=future.shape)).astype(np.float32),
            allow_pickle=False)
    (out / "train_log.json").write_text(json.dumps({
        "test_inputs_sha256": train_patchtst.array_sha256(inputs), "best_epoch": 2, "best_val_loss": 0.5,
        "seconds": 1.0, "parameters": 10, "epochs": [{"epoch": 1}, {"epoch": 2}]}), encoding="utf-8")
    (out / "environment.json").write_text(json.dumps({"torch": "x"}), encoding="utf-8")
    (out / kaggle.RETURN_FILE).write_text(json.dumps({
        "staged_sha256": kaggle.staged_sha256(manifest["files"]), "exit_code": 0,
        "outputs": {path.name: sha256_file(path) for path in sorted(out.iterdir())}}), encoding="utf-8")
    return out


class AStudyWhoseAblationIsTrainedElsewhere(unittest.TestCase):
    """DLinear is studied and run here; its ablation is the pinned third-party model, packaged and trained by
    hand, its returns recorded under the keys of their planned runs; the reference is run here."""

    def setUp(self):
        global _CODE_STATE
        if _CODE_STATE is None:
            _CODE_STATE = pilot.code_state(ROOT)
        for module in (gridrun, gridrun.deeprun):
            patch = mock.patch.object(module, "code_state", lambda repo_root=None: dict(_CODE_STATE))
            patch.start()
            self.addCleanup(patch.stop)
        self._tmp = tempfile.TemporaryDirectory(prefix="auditpapers-test-")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.home = self.root / "home"
        self.db = memory_db()
        self.directory = _study.remote(self.root, self.home)
        body = protocol.load(self.directory, "study_protocol").body
        models = {model["name"]: model for model in body["models"]}
        body["models"] = [
            {"name": "DLinear", "role": "studied", "origin": {"kind": "own", "implementation": "numpy"},
             "configuration": {"moving_average_kernel": 5, **_study.TRAINING}, "tuning": {"budget_runs": 0}},
            {**models["PatchTST"], "role": "ablation", "ablation_of": "DLinear",
             "removes": "PLACEHOLDER. What the third-party model lacks."},
            models["Repeat"]]
        body["hypotheses"][0]["test"]["comparison"] = ["DLinear", "PatchTST"]
        (self.directory / "protocol.yaml").write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")
        protocol.sign(self.directory, "human:owner", "study_protocol")
        self.body = body

    def test_the_judge_reads_the_ablation_the_claim_states(self):
        self.assertEqual(design.problems(self.body), [])
        found = gridrun.run(self.db, self.home, self.directory, repo_root=ROOT, download=github)
        self.assertEqual([(item["model"], item["seed"]) for item in found["packaged"]], [("PatchTST", 1), ("PatchTST", 2)])
        for item in found["packaged"]:
            out = returned(self.root, self.home, self.directory, self.body, item["key"], noise=0.05)
            self.assertEqual(gridrun.record(self.db, self.home, self.directory, plan_key=item["key"], returned=out,
                                            repo_root=ROOT)["status"], "completed")
        concluded = conclude.run(self.db, self.home, self.directory)
        mechanism = next(claim for claim in concluded["claims"] if claim["kind"] == "mechanism")
        said = mechanism["text"].split("Without it (PatchTST): ", 1)[1].split(" ", 1)[0]
        self.assertNotIn("no ablation was recorded", mechanism["counterarguments"])
        # The ablation trained elsewhere does better than the model: the claim that the removed part explains
        # the result is refuted, on the number the claim itself gives for the ablation.
        self.assertIn(f"the ablation PatchTST reaches {said} against", mechanism["counterarguments"])
        self.assertEqual(mechanism["assessment"], "refuted")

    def test_without_its_data_in_the_bronze_layer_nothing_is_concluded_and_nothing_written(self):
        # The leak checks are made again on the data: read before anything is written.
        found = gridrun.run(self.db, self.home, self.directory, repo_root=ROOT, download=github)
        for item in found["packaged"]:
            out = returned(self.root, self.home, self.directory, self.body, item["key"], noise=0.05)
            gridrun.record(self.db, self.home, self.directory, plan_key=item["key"], returned=out, repo_root=ROOT)
        manifest = yaml.safe_load((self.directory / "dataset_manifest.yaml").read_text(encoding="utf-8"))
        before = [self.db.one(f"SELECT COUNT(*) AS n FROM {table}")["n"]  # nosec B608: the tests' own names
                  for table in ("analysis", "claim", "observation")]
        locate(self.home, manifest).unlink()
        with self.assertRaises(conclude.ConcludeError) as caught:
            conclude.run(self.db, self.home, self.directory)
        self.assertIn("the leak checks of the study cannot be made", str(caught.exception))
        self.assertIn("not found in the bronze layer", str(caught.exception))
        self.assertEqual([self.db.one(f"SELECT COUNT(*) AS n FROM {table}")["n"]  # nosec B608
                          for table in ("analysis", "claim", "observation")], before)
        self.assertFalse((self.home / "studies" / self.body["id"]).exists())

    def test_a_second_return_of_a_planned_run_is_not_what_the_judge_reads(self):
        found = gridrun.run(self.db, self.home, self.directory, repo_root=ROOT, download=github)
        keys = [item["key"] for item in found["packaged"]]
        for key in keys:
            out = returned(self.root, self.home, self.directory, self.body, key, noise=1.5)
            self.assertEqual(gridrun.record(self.db, self.home, self.directory, plan_key=key, returned=out,
                                            repo_root=ROOT)["status"], "completed")
        # A second return for the first key, recorded later: it does better than DLinear.
        out = returned(self.root, self.home, self.directory, self.body, keys[0], noise=0.05, again=1)
        self.assertEqual(gridrun.record(self.db, self.home, self.directory, plan_key=keys[0], returned=out,
                                        repo_root=ROOT)["status"], "completed")
        concluded = conclude.run(self.db, self.home, self.directory)
        mechanism = next(claim for claim in concluded["claims"] if claim["kind"] == "mechanism")
        row = next(row for row in concluded["ablations"]["analyses"] if row["metric"] == "mse")
        said = mechanism["text"].split("Without it (PatchTST): ", 1)[1].split(" ", 1)[0]
        self.assertEqual(said, f"{row['ablation_value']:.4f}")
        self.assertTrue(row["explains"])
        # The table, the claim and the ablation row read the first return: so does the judge.
        self.assertNotIn("the ablation PatchTST reaches", mechanism["counterarguments"])
        # A correction of the run no table reads changes nothing the claim stands on.
        project = self.db.one("SELECT id FROM project WHERE name = ?", (self.body["id"],))["id"]
        later = self.db.query("SELECT id FROM run WHERE project_id = ? AND plan_key = ? AND status = 'completed' "
                              "ORDER BY created_at, id", (project, keys[0]))[1]["id"]
        metric = self.db.one("SELECT id FROM metric WHERE run_id = ? AND name = 'mse' AND status = 'current'",
                             (later,))["id"]
        _, stale = invalidation.correct_metric(self.db, project, metric, 10.0, "set by the tests", CORRECTOR)
        self.assertEqual(stale, [])
        again = conclude.run(self.db, self.home, self.directory)
        self.assertEqual(again["claims_written"], 0)
        self.assertEqual([claim["assessment"] for claim in again["claims"]],
                         [claim["assessment"] for claim in concluded["claims"]])
        experiment = self.db.one("SELECT experiment_id FROM claim WHERE id = ?",
                                 (mechanism["claim_id"],))["experiment_id"]
        study = {"roles": {model["name"]: model["role"] for model in self.body["models"]},
                 "ablation_of": {"PatchTST": "DLinear"}, "aggregate": self.body["analysis"]["aggregate"]}
        verdict = next(judged for judged in conclusions.challenge(self.db, project, experiment, "run_test", study=study)
                       if judged["claim_id"] == mechanism["claim_id"])
        self.assertNotIn("the ablation PatchTST reaches",
                         " | ".join(argument["text"] for argument in verdict["counterarguments"]))


if __name__ == "__main__":
    unittest.main()
