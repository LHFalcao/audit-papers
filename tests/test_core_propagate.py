"""Which dependents a change reaches: `invalidation.propagate` and its filter by type (rev-conclusions-4).

A correction of a metric reaches everything that rests on it. A change that leaves some kinds of
dependents as true as they were (a claim judged again with another grade: a report that only lists
the claim prints no grade) names the kinds it reaches, and the walk marks and follows those only.
"""
import unittest

from _runs import a_run
from _util import tool, world

from auditpapers import invalidation, store


class Reach(unittest.TestCase):
    def setUp(self):
        self.db, self.alpha, _ = world()
        self.run = a_run(self.db, self.alpha)
        experiment = self.db.one("SELECT experiment_id FROM run WHERE id = ?", (self.run,))["experiment_id"]
        predictions = self.artifact("predictions")
        self.metric = store.insert(self.db, "metric", {
            "project_id": self.alpha, "run_id": self.run, "predictions_artifact_id": predictions, "name": "mse",
            "value": 0.5, "scale": "original", "n_obs": 10, "formula_ref": "f", "formula_sha256": "f" * 64}, tool())
        self.claim = store.insert(self.db, "claim", {"project_id": self.alpha, "experiment_id": experiment,
                                                     "text": "The model reaches an MSE of 0.5."}, tool())
        store.insert(self.db, "claim_evidence", {"project_id": self.alpha, "claim_id": self.claim,
                                                 "metric_id": self.metric, "relation": "supports"}, tool())
        self.report = self.artifact("report")           # lists the claim
        self.depends("artifact", self.report, "claim", self.claim)
        self.figure = self.artifact("figure")           # drawn from the metric
        self.depends("artifact", self.figure, "metric", self.metric)

    def artifact(self, kind):
        return store.insert(self.db, "artifact", {"project_id": self.alpha, "run_id": self.run, "kind": kind,
                                                  "uri": kind, "sha256": "a" * 64, "bytes": 1, "format": "x"}, tool())

    def depends(self, dependent_type, dependent_id, on_type, on_id):
        store.insert(self.db, "dependency", {"project_id": self.alpha, "dependent_type": dependent_type,
                                             "dependent_id": dependent_id, "depends_on_type": on_type,
                                             "depends_on_id": on_id}, tool())

    def stale(self):
        found = {"claim": self.db.one("SELECT stale FROM claim WHERE id = ?", (self.claim,))["stale"]}
        for name, artifact in (("report", self.report), ("figure", self.figure)):
            found[name] = self.db.one("SELECT stale FROM artifact WHERE id = ?", (artifact,))["stale"]
        return found

    def propagate(self, root_type, root_id, **more):
        return invalidation.propagate(self.db, self.alpha, root_type, root_id, "test", tool(), **more)

    def test_without_a_filter_everything_that_rests_on_the_root_goes_stale(self):
        marked = self.propagate("metric", self.metric)
        self.assertEqual(set(marked), {("claim", self.claim), ("artifact", self.report), ("artifact", self.figure)})
        self.assertEqual(self.stale(), {"claim": 1, "report": 1, "figure": 1})

    def test_a_filter_marks_only_the_kinds_it_names(self):
        self.assertEqual(self.propagate("metric", self.metric, only={"claim"}), [("claim", self.claim)])
        self.assertEqual(self.stale(), {"claim": 1, "report": 0, "figure": 0})

    def test_a_kind_left_out_is_not_followed_either(self):
        # The report rests on the claim, and the claim is left out: the walk does not go through it.
        self.assertEqual(self.propagate("metric", self.metric, only={"artifact"}), [("artifact", self.figure)])
        self.assertEqual(self.stale(), {"claim": 0, "report": 0, "figure": 1})

    def test_what_follows_from_a_kind_that_is_named_is_reached_when_its_own_kind_is_named(self):
        marked = self.propagate("metric", self.metric, only={"claim", "artifact"})
        self.assertEqual(set(marked), {("claim", self.claim), ("artifact", self.report), ("artifact", self.figure)})

    def test_a_change_of_a_claim_that_reaches_statements_only_leaves_a_report_that_lists_it(self):
        self.assertEqual(self.propagate("claim", self.claim, only={"statement", "manuscript_build"}), [])
        self.assertEqual(self.stale(), {"claim": 0, "report": 0, "figure": 0})
        self.assertEqual(self.propagate("claim", self.claim), [("artifact", self.report)])

    def test_an_empty_filter_reaches_nothing(self):
        self.assertEqual(self.propagate("metric", self.metric, only=set()), [])
        self.assertEqual(self.stale(), {"claim": 0, "report": 0, "figure": 0})


if __name__ == "__main__":
    unittest.main()
