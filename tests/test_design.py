"""A study's design: what the checks refuse, how the grid unfolds, what a run's key depends on."""

import copy
import unittest

import yaml
from _util import ROOT, temp_home
from click.testing import CliRunner

from auditpapers import design
from auditpapers.cli import main
from auditpapers.contracts import errors_for

EXAMPLE = ROOT / "protocols" / "examples" / "study"


def example() -> dict:
    return yaml.safe_load((EXAMPLE / "protocol.yaml").read_text(encoding="utf-8"))


def model(body: dict, name: str) -> dict:
    return next(item for item in body["models"] if item["name"] == name)


class Contract(unittest.TestCase):
    def test_the_example_meets_the_contract_and_the_checks(self):
        self.assertEqual(errors_for("study_protocol", example()), [])
        self.assertEqual(design.problems(example()), [])

    def test_a_hypothesis_is_a_persons(self):
        body = example()
        for source in ("agent:scientist", "tool:search", "claude"):
            body["hypotheses"][0]["source"] = source
            self.assertTrue(errors_for("study_protocol", body), source)

    def test_hyperparameters_are_never_selected_on_the_test_range(self):
        body = example()
        model(body, "PatchTST")["tuning"] = {"budget_runs": 4, "space": {"lr": [1e-4, 1e-3]}, "selection": "test"}
        self.assertTrue(errors_for("study_protocol", body))

    def test_what_would_refute_a_hypothesis_is_required(self):
        body = example()
        del body["hypotheses"][0]["refuted_if"]
        self.assertTrue(errors_for("study_protocol", body))


class Grid(unittest.TestCase):
    def test_cells_models_and_seeds_unfold_and_a_deterministic_model_runs_once(self):
        body = example()
        self.assertEqual([cell.id for cell in design.cells(body)],
                         ["ETTh1-336-96", "ETTh1-336-192", "ETTh1-336-336", "ETTh1-336-720"])
        planned = design.runs(body)
        self.assertEqual(len(planned), 4 * (3 * 5 + 1))
        self.assertEqual({run.seed for run in planned if run.model == "Repeat"}, {None})
        self.assertEqual({run.executor for run in planned if run.model == "PatchTST"}, {"kaggle"})
        self.assertEqual(len({run.key for run in planned}), len(planned))
        committed = design.budget(body)
        self.assertEqual((committed["cells"], committed["runs"], committed["max_runs"]), (4, 64, 64))
        self.assertEqual(committed["models"]["DLinear"], {"final": 20, "tuning": 0})

    def test_an_excluded_cell_is_not_run_and_needs_its_reason(self):
        body = example()
        body["task"]["exclude"] = [{"horizon": 720, "reason": "the test range is too short for it"}]
        self.assertEqual(len(design.cells(body)), 3)
        self.assertEqual(errors_for("study_protocol", body), [])
        body["task"]["exclude"] = [{"horizon": 720}]
        self.assertTrue(errors_for("study_protocol", body))

    def test_a_runs_key_depends_on_the_run_and_on_nothing_else(self):
        body = example()
        before = {(run.cell.id, run.model, run.seed): run.key for run in design.runs(body)}
        body["hypotheses"][0]["statement"] = "Another wording of the same hypothesis, changed later."
        body["stopping_rule"]["max_runs"] = 500
        body["task"]["horizons"] = [720, 96]
        after = {(run.cell.id, run.model, run.seed): run.key for run in design.runs(body)}
        self.assertEqual({key: before[key] for key in after}, after)
        model(body, "PatchTST")["configuration"] = {"d_model": 32}
        changed = {(run.cell.id, run.model, run.seed): run.key for run in design.runs(body)}
        for key, value in changed.items():
            self.assertEqual(value != after[key], key[1] == "PatchTST", key)

    def test_tuning_runs_count_by_cell_dataset_or_study(self):
        body = example()
        tuned = model(body, "PatchTST")
        for per, expected in (("cell", 12), ("dataset", 3), ("study", 3)):
            tuned["tuning"] = {"budget_runs": 3, "per": per, "space": {"lr": [1e-4, 1e-3]},
                               "selection": "validation"}
            self.assertEqual(design.tuning_runs(body, tuned), expected)


class Checks(unittest.TestCase):
    def found(self, change) -> str:
        body = example()
        change(body)
        self.assertEqual(errors_for("study_protocol", body), [], "the change must stay inside the schema")
        return " | ".join(design.problems(body))

    def test_a_hypothesis_about_a_model_metric_or_cell_the_study_does_not_have(self):
        self.assertIn("'NLinear', which is not a model",
                      self.found(lambda b: b["hypotheses"][0]["test"].update(comparison=["DLinear", "NLinear"])))
        self.assertIn("'smape', which is not a metric",
                      self.found(lambda b: b["hypotheses"][0]["test"].update(metric="smape")))
        self.assertIn("speaks of no cell",
                      self.found(lambda b: b["hypotheses"][0].update(cells={"horizons": [48]})))
        self.assertIn("with itself",
                      self.found(lambda b: b["hypotheses"][0]["test"].update(comparison=["DLinear", "DLinear"])))

    def test_a_metric_this_code_does_not_compute(self):
        # The name was first used after training: every run trained, then failed, and the keys stayed failed.
        self.assertIn("metrics: 'mase' is not a metric this code computes (mae, mse, rmse, smape)",
                      self.found(lambda b: b.update(metrics=["mse", "mase"])))
        self.assertEqual(self.found(lambda b: b.update(metrics=["mse", "mae", "rmse", "smape"])), "")

    def test_the_original_scale_is_refused_while_no_code_computes_it(self):
        found = self.found(lambda b: b.update(metric_scale="original"))
        self.assertIn("metric_scale: 'original'", found)
        self.assertIn("standardized", found)

    def test_what_a_hypothesis_names_and_the_grid_lacks_is_named(self):
        # Before, only a hypothesis left with no cell at all was refused: 7200 would have narrowed H1 to 336.
        found = self.found(lambda b: b["hypotheses"][0].update(cells={"horizons": [336, 7200]}))
        self.assertIn("hypotheses.H1: names the horizon 7200, which the grid does not have", found)
        found = self.found(lambda b: b["hypotheses"][0].update(
            cells={"datasets": ["ETTh1", "ETTh2"], "lookbacks": [96, 336], "horizons": [336]}))
        self.assertIn("hypotheses.H1: names the dataset 'ETTh2', which the grid does not have", found)
        self.assertIn("hypotheses.H1: names the look-back 96, which the grid does not have", found)
        self.assertNotIn("336", found)

    def test_a_cell_a_hypothesis_names_that_an_exclusion_removes_is_named(self):
        found = self.found(lambda b: b["task"].update(
            exclude=[{"horizon": 96, "reason": "the test range is too short for it"},
                     {"horizon": 720, "reason": "the test range is too short for it"}]))
        self.assertEqual(found, "hypotheses.H1: names the horizon 720, and task.exclude[1] removes every cell "
                                "of the grid with it")
        self.assertEqual(self.found(lambda b: b["task"].update(
            exclude=[{"horizon": 96, "reason": "the test range is too short for it"}])), "")

    def test_what_a_hypothesis_does_not_name_is_whatever_the_grid_is(self):
        # A hypothesis naming only the dataset speaks of the grid's horizons, as one naming no cell does:
        # an exclusion of one horizon narrows neither of them.
        exclude = [{"horizon": 720, "reason": "the test range is too short for it"}]

        def named(cells):
            return lambda b: (b["task"].update(exclude=exclude), b["hypotheses"][0].update(cells=cells)
                              if cells else b["hypotheses"][0].pop("cells", None))
        self.assertEqual(self.found(named(None)), "")
        self.assertEqual(self.found(named({"datasets": ["ETTh1"]})), "")

    def test_a_pair_of_named_values_an_exclusion_removes_everywhere(self):
        def two(exclude, lookbacks=(336,)):
            def change(body):
                body["datasets"].append({"name": "ETTh2", "manifest": body["datasets"][0]["manifest"]})
                body["task"].update(lookbacks=list(lookbacks), exclude=exclude)
                body["hypotheses"][0]["cells"] = {"datasets": ["ETTh1", "ETTh2"], "horizons": [336, 720]}
                body["stopping_rule"]["max_runs"] = 10000
            return self.found(change)
        reason = "the test range is too short for it"
        self.assertIn("hypotheses.H1: names the dataset 'ETTh2' with the horizon 720, and task.exclude[0] "
                      "removes every cell of the grid with them",
                      two([{"dataset": "ETTh2", "horizon": 720, "reason": reason}]))
        # The look-back it does not name keeps a cell of ETTh2 at 720: nothing it names is gone.
        self.assertNotIn("removes", two([{"dataset": "ETTh2", "lookback": 512, "horizon": 720, "reason": reason}],
                                        lookbacks=(336, 512)))

    def test_two_hypotheses_with_one_id(self):
        self.assertIn("id 'H1' is used twice",
                      self.found(lambda b: b["hypotheses"].append(copy.deepcopy(b["hypotheses"][0]))))

    def test_an_unequal_tuning_budget_needs_its_reason_written_in_advance(self):
        def tune_only_the_studied(body):
            model(body, "DLinear")["tuning"] = {"budget_runs": 5, "per": "study",
                                                "space": {"lr": [0.0003, 0.001, 0.003, 0.01, 0.03]},
                                                "selection": "validation"}
            body["stopping_rule"]["max_runs"] = 100
        found = self.found(tune_only_the_studied)
        self.assertIn("models.PatchTST: 0 tuning run(s) where another model has 5", found)
        self.assertIn("models.Linear: 0 tuning run(s)", found)
        self.assertNotIn("models.Repeat", found)

        def with_reasons(body):
            tune_only_the_studied(body)
            for name in ("PatchTST", "Linear"):
                model(body, name)["tuning"]["reason"] = "Kept at the configuration its authors published."
        self.assertEqual(self.found(with_reasons), "")

    def test_a_budget_without_a_space_and_a_space_without_a_budget(self):
        self.assertIn("needs the space", self.found(
            lambda b: model(b, "PatchTST").update(tuning={"budget_runs": 2, "selection": "validation",
                                                           "reason": "Tuned as in the paper under study."})))
        self.assertIn("no run to search it", self.found(
            lambda b: model(b, "PatchTST").update(tuning={"budget_runs": 0, "space": {"lr": [0.1]}})))

    def test_an_ablation_names_its_model_and_what_it_removes(self):
        self.assertIn("names the model it is taken from",
                      self.found(lambda b: model(b, "Linear").update(ablation_of="Nothing")))
        self.assertIn("says what it removes", self.found(lambda b: model(b, "Linear").pop("removes")))
        self.assertIn("only an ablation", self.found(lambda b: model(b, "PatchTST").update(ablation_of="DLinear")))

    def test_third_party_code_needs_its_pinned_manifest(self):
        self.assertIn("needs the manifest", self.found(lambda b: model(b, "PatchTST")["origin"].pop("manifest")))

    def test_the_design_cannot_plan_more_runs_than_its_stopping_rule(self):
        self.assertIn("plans 64 runs and stops at 63",
                      self.found(lambda b: b["stopping_rule"].update(max_runs=63)))

    def test_several_tests_need_a_correction_or_a_reason(self):
        self.assertIn("2 tests and no correction",
                      self.found(lambda b: b["analysis"].update(multiple_comparisons={"correction": "none"})))
        self.assertEqual(self.found(lambda b: b["analysis"].update(multiple_comparisons={
            "correction": "none", "reason": "One planned comparison per cell, each reported on its own."})), "")

    def test_one_seed_shows_no_spread_and_a_study_needs_something_to_compare_with(self):
        self.assertIn("at least two seeds", self.found(lambda b: b.update(seeds=[1])))

        def alone(body):
            body["models"] = [m for m in body["models"] if m["name"] in ("DLinear", "Linear")]
        self.assertIn("compared with nothing", self.found(alone))


class Commands(unittest.TestCase):
    def test_check_and_grid_read_the_example(self):
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        checked = CliRunner().invoke(main, ["study", "check", str(EXAMPLE)])
        self.assertEqual(checked.exit_code, 0, checked.output)
        self.assertIn("runs 64 of at most 64", checked.output)
        self.assertIn("not signed", checked.output)
        self.assertIn("the owner's judgment", checked.output)
        grid = CliRunner().invoke(main, ["study", "grid", str(EXAMPLE)])
        self.assertEqual(grid.exit_code, 0, grid.output)
        self.assertEqual(len(grid.output.strip().splitlines()), 64)

    def test_the_example_is_never_signed_in_the_repository(self):
        self.assertFalse((EXAMPLE / "protocol.lock.json").exists())


if __name__ == "__main__":
    unittest.main()
