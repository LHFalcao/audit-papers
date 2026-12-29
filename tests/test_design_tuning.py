"""The tuning runs of a study, listed before any run (ADR-043, ADR-054).

The points of a model's space are taken in the order written in the protocol, the last
name varying fastest, and cut at the budget: nothing is drawn. Each has a key of its own.
"""

import shutil
import tempfile
import unittest
from pathlib import Path

import yaml
from _util import ROOT, temp_home
from click.testing import CliRunner

from auditpapers import design
from auditpapers.cli import main
from auditpapers.contracts import errors_for

EXAMPLE = ROOT / "protocols" / "examples" / "study"
REASON = "Kept at the configuration its authors published."


def example(budget=3, per="cell", space=None) -> dict:
    """The example study, with PatchTST tuned and the others saying why they are not."""
    body = yaml.safe_load((EXAMPLE / "protocol.yaml").read_text(encoding="utf-8"))
    for item in body["models"]:
        if item["name"] == "PatchTST":
            item["tuning"] = {"budget_runs": budget, "per": per, "selection": "validation",
                              "space": space or {"lr": [0.0001, 0.001], "dropout": [0.2, 0.3]}}
        elif item["role"] != "reference":
            item["tuning"]["reason"] = REASON
    body["stopping_rule"]["max_runs"] = 200
    return body


def points(found) -> list[dict]:
    return [run.point for run in found]


class Listing(unittest.TestCase):
    def test_the_points_come_in_the_order_written_and_stop_at_the_budget(self):
        body = example(budget=3, per="study")
        self.assertEqual(errors_for("study_protocol", body), [])
        self.assertEqual(design.problems(body), [])
        found = design.tuning(body)
        self.assertEqual(points(found), [{"lr": 0.0001, "dropout": 0.2}, {"lr": 0.0001, "dropout": 0.3},
                                         {"lr": 0.001, "dropout": 0.2}])
        self.assertEqual([run.index for run in found], [1, 2, 3])
        self.assertEqual({run.model for run in found}, {"PatchTST"})
        self.assertEqual({run.executor for run in found}, {"kaggle"})

    def test_the_other_order_of_names_gives_the_other_order_of_points(self):
        found = design.tuning(example(budget=2, per="study", space={"dropout": [0.2, 0.3], "lr": [0.0001, 0.001]}))
        self.assertEqual(points(found), [{"dropout": 0.2, "lr": 0.0001}, {"dropout": 0.2, "lr": 0.001}])

    def test_as_many_are_listed_as_the_budget_counts(self):
        for per, units in (("cell", 4), ("dataset", 1), ("study", 1)):
            body = example(budget=3, per=per)
            found = design.tuning(body)
            self.assertEqual(len(found), 3 * units, per)
            self.assertEqual(len(found), design.budget(body)["models"]["PatchTST"]["tuning"], per)
            self.assertEqual(len({run.key for run in found}), len(found), per)

    def test_where_each_is_trained(self):
        # Per cell: on that cell. Per dataset or per study: on the first cell written of it.
        body = example(budget=1, per="cell")
        self.assertEqual([(run.unit, run.cell.id) for run in design.tuning(body)],
                         [(cell.id, cell.id) for cell in design.cells(body)])
        self.assertEqual([(run.unit, run.cell.id) for run in design.tuning(example(budget=1, per="dataset"))],
                         [("ETTh1", "ETTh1-336-96")])
        self.assertEqual([(run.unit, run.cell.id) for run in design.tuning(example(budget=1, per="study"))],
                         [("example-study", "ETTh1-336-96")])

    def test_every_tuning_run_uses_the_first_seed_written(self):
        self.assertEqual({run.seed for run in design.tuning(example())}, {2021})

    def test_a_model_with_no_budget_has_no_tuning_run(self):
        body = yaml.safe_load((EXAMPLE / "protocol.yaml").read_text(encoding="utf-8"))
        self.assertEqual(design.tuning(body), [])


class Keys(unittest.TestCase):
    def test_a_key_is_of_a_tuning_run_and_never_of_a_final_one(self):
        body = example()
        tuning = {run.key for run in design.tuning(body)}
        self.assertTrue(all(key.startswith("tune-") for key in tuning))
        self.assertFalse(tuning & {run.key for run in design.runs(body)})

    def test_the_same_run_has_the_same_key_when_the_wording_changes(self):
        body = example()
        before = [run.key for run in design.tuning(body)]
        body["hypotheses"][0]["statement"] += " In other words."
        self.assertEqual([run.key for run in design.tuning(body)], before)

    def test_a_larger_budget_keeps_the_keys_of_the_runs_already_listed(self):
        small = [run.key for run in design.tuning(example(budget=2, per="study"))]
        large = [run.key for run in design.tuning(example(budget=4, per="study"))]
        self.assertEqual(large[:2], small)

    def test_another_point_another_seed_or_another_cell_is_another_run(self):
        base = design.tuning(example(budget=1, per="study"))[0].key
        other_point = design.tuning(example(budget=1, per="study", space={"lr": [0.01], "dropout": [0.2]}))[0].key
        body = example(budget=1, per="study")
        body["seeds"][0] = 7
        self.assertEqual(len({base, other_point, design.tuning(body)[0].key}), 3)
        self.assertEqual(len({run.key for run in design.tuning(example(budget=1, per="cell"))}), 4)


class Checks(unittest.TestCase):
    def test_a_space_that_does_not_list_its_values_cannot_be_listed_in_advance(self):
        body = example(space={"lr": {"min": 0.0001, "max": 0.01}})
        self.assertIn("models.PatchTST: tuning.space.lr must list its values",
                      "\n".join(design.problems(body)))
        self.assertIn("must list its values", "\n".join(design.problems(example(space={"lr": []}))))
        with self.assertRaises(ValueError):
            design.tuning(body)

    def test_a_budget_larger_than_the_space_is_refused(self):
        body = example(budget=5)
        self.assertIn("models.PatchTST: the budget is 5 run(s) and the space has 4 point(s)",
                      "\n".join(design.problems(body)))
        self.assertEqual(design.problems(example(budget=4)), [])

    def test_a_value_written_twice_is_refused(self):
        self.assertIn("tuning.space.lr lists 0.001 twice",
                      "\n".join(design.problems(example(space={"lr": [0.001, 0.001], "dropout": [0.2, 0.3]}))))

    def test_a_value_written_twice_under_two_names_is_refused_under_each(self):
        """Final review R-0538: a value written twice under one name hid the same value written twice under the next."""
        said = "\n".join(design.problems(example(budget=1, space={"lr": [1, 1], "dropout": [1, 1]})))
        self.assertIn("tuning.space.lr lists 1 twice", said)
        self.assertIn("tuning.space.dropout lists 1 twice", said)

    def test_a_budget_with_no_space_is_not_listed(self):
        """Final review R-0539: a budget with no space passed the checks `tuning` applies and listed no run."""
        body = example()
        tuned = next(model for model in body["models"] if model["name"] == "PatchTST")
        del tuned["tuning"]["space"]
        self.assertIn("models.PatchTST: a tuning budget needs the space it searches", "\n".join(design.problems(body)))
        with self.assertRaisesRegex(ValueError, "needs the space it searches"):
            design.tuning(body)


class Command(unittest.TestCase):
    def setUp(self):
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        self.directory = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.directory, ignore_errors=True)

    def grid(self, body, *options):
        (self.directory / "protocol.yaml").write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")
        return CliRunner().invoke(main, ["study", "grid", str(self.directory), *options])

    def test_the_tuning_runs_are_listed_before_the_final_ones(self):
        out = self.grid(example(budget=3, per="study"))
        self.assertEqual(out.exit_code, 0, out.output)
        lines = out.output.strip().splitlines()
        self.assertEqual(len(lines), 3 + 64)
        self.assertTrue(all(line.startswith("tune-") for line in lines[:3]))
        self.assertTrue(all(line.startswith("run-") for line in lines[3:]))
        self.assertIn("PatchTST", lines[0])
        self.assertIn("tuning 1 of 3", lines[0])
        self.assertIn("lr=0.0001 dropout=0.2", lines[0])
        self.assertIn("seed 2021", lines[0])
        self.assertIn("kaggle", lines[0])

    def test_only_one_kind_can_be_asked_for(self):
        self.assertEqual(len(self.grid(example(budget=3, per="study"), "--only", "tuning").output.strip().splitlines()), 3)
        self.assertEqual(len(self.grid(example(budget=3, per="study"), "--only", "final").output.strip().splitlines()), 64)

    def test_a_design_with_a_problem_is_not_listed(self):
        out = self.grid(example(budget=5))
        self.assertNotEqual(out.exit_code, 0)
        self.assertIn("the space has 4 point(s)", out.output)
        self.assertNotIn("tune-", out.output)


if __name__ == "__main__":
    unittest.main()
