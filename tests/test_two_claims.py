"""ADR-038: the advocate judges a reproduction claim and a mechanism claim apart.

The numbers have the shape of the pilot's central cell and are made up: a model within the
tolerance of the published value, an ablation that does as well, a naive baseline far
behind. One sentence used to carry both statements and came out weak; now the
reproduction stands and the mechanism falls. A claim with no kind is judged as before.
"""
import unittest

from _util import HUMAN, memory_db, tool

from auditpapers import conclusions, store

MODEL = (0.3780, 0.3781, 0.3782, 0.3783, 0.3784)


class World:
    def __init__(self, *, dataset="real", model=MODEL, ablation=(0.3786,) * 5, baseline=(1.2944,)):
        self.db, self.prov = memory_db(), tool()
        self.project = store.ensure_project(self.db, "alpha", HUMAN)
        protocol = self._add("protocol", name="p", version="1", sha256="9" * 64, signed=1, body_json={})
        self.experiment = self._add("experiment", name="e", protocol_id=protocol)
        self.dataset = self._add("dataset", name="d", kind=dataset, sha256="d" * 64, license="x", origin="x",
                                 split_json={})
        self.metrics = {}
        for name, role, values in (("Model", "paper", model), ("Ablated", "ablation", ablation),
                                   ("Naive", "baseline", baseline)):
            if values:
                self.metrics[role] = self._runs(name, role, values)
        self._add("analysis", experiment_id=self.experiment, kind="confirmatory", test="t", design_json={},
                  result_json={"reject_h0": True}, protocol_sha256="9" * 64)
        self.claims = {kind: self._claim(kind) for kind in ("reproduction", "mechanism", None)}

    def _add(self, table, **row):
        return store.insert(self.db, table, {"project_id": self.project, **row}, self.prov)

    def _runs(self, name, role, values):
        model = self._add("model", name=name, role=role, config_json={})
        ids = []
        for seed, value in enumerate(values, start=1):
            run = self._add("run", experiment_id=self.experiment, model_id=model, dataset_id=self.dataset,
                            status="completed", seed=seed, config_json={}, config_sha256="c" * 64,
                            code_tree_sha256="t" * 64, code_dirty=0, env_json={}, executor="local",
                            started_at="2026-12-13T00:00:00Z")
            artifact = self._add("artifact", run_id=run, kind="predictions", uri=f"{run}.parquet", sha256="a" * 64,
                                 format="parquet", bytes=1)
            ids.append(self._add("metric", run_id=run, predictions_artifact_id=artifact, name="mse", value=value,
                                 scale="original", n_obs=10, formula_ref="f", formula_sha256="f" * 64))
        return ids

    def _claim(self, kind):
        row = {"experiment_id": self.experiment, "text": f"{kind}"}
        claim = self._add("claim", **(row | {"kind": kind} if kind else row))
        for metric in self.metrics["paper"]:
            self._add("claim_evidence", claim_id=claim, metric_id=metric, relation="supports")
        return claim

    def verdicts(self):
        found = conclusions.challenge(self.db, self.project, self.experiment, "run_test")
        by_id = {v["claim_id"]: v for v in found}
        return {kind: (by_id[claim]["assessment"], " | ".join(a["text"] for a in by_id[claim]["counterarguments"]))
                for kind, claim in self.claims.items()}


class TwoClaims(unittest.TestCase):
    def test_the_reproduction_stands_and_the_mechanism_falls_when_the_ablation_does_as_well(self):
        verdicts = World().verdicts()
        self.assertEqual(verdicts["reproduction"], ("supported", ""))
        assessment, arguments = verdicts["mechanism"]
        self.assertEqual(assessment, "refuted")
        self.assertIn("the removed component does not explain the result", arguments)

    def test_a_claim_without_a_kind_is_judged_as_before(self):
        assessment, arguments = World().verdicts()[None]
        self.assertEqual(assessment, "weak")
        self.assertIn("the removed component does not explain the result", arguments)

    def test_without_an_ablation_the_mechanism_is_weak_and_the_reproduction_is_untouched(self):
        verdicts = World(ablation=()).verdicts()
        self.assertEqual(verdicts["reproduction"], ("supported", ""))
        self.assertEqual(verdicts["mechanism"][0], "weak")
        self.assertIn("no ablation was recorded", verdicts["mechanism"][1])

    def test_an_ablation_that_does_worse_leaves_the_mechanism_standing(self):
        verdicts = World(ablation=(0.45,) * 5).verdicts()
        self.assertEqual({kind: v[0] for kind, v in verdicts.items()},
                         {"reproduction": "supported", "mechanism": "supported", None: "supported"})

    def test_the_naive_baseline_speaks_to_the_mechanism_only(self):
        verdicts = World(baseline=(0.30,)).verdicts()
        self.assertEqual(verdicts["reproduction"], ("supported", ""))
        for kind in ("mechanism", None):
            self.assertEqual(verdicts[kind][0], "refuted")
            self.assertIn("does not beat the naive baseline", verdicts[kind][1])

    def test_synthetic_data_refutes_both(self):
        verdicts = World(dataset="synthetic").verdicts()
        self.assertEqual({v[0] for v in verdicts.values()}, {"refuted"})

    def test_too_few_seeds_weaken_both(self):
        verdicts = World(model=MODEL[:2], ablation=(0.45,) * 2).verdicts()
        for kind in ("reproduction", "mechanism"):
            self.assertEqual(verdicts[kind][0], "weak")
            self.assertIn("fewer than three", verdicts[kind][1])


if __name__ == "__main__":
    unittest.main()
