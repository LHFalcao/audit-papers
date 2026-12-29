"""The checklist on training loops: what fails in silence, and what makes two runs differ."""

import unittest

from _util import ROOT

from auditpapers.review import benchmark, checklist

CASES = ROOT / "benchmarks" / "reviewer_v0" / "cases"
CLEAN = (CASES / "c21_clean_torch_dropout.py").read_text(encoding="utf-8")


def rules(code: str) -> list[str]:
    return [finding.rule for finding in checklist.review(code, {"lookback": 336, "horizon": 96})]


class TrainingLoop(unittest.TestCase):
    def test_a_correct_loop_with_dropout_has_no_finding(self):
        self.assertEqual(rules(CLEAN), [])

    def test_a_model_with_dropout_never_put_in_evaluation_mode(self):
        self.assertEqual(rules(CLEAN.replace("    model.eval()\n", "")), ["TS008"])
        self.assertEqual(rules(CLEAN.replace("model.eval()", "model.train(False)")), [])

    def test_a_model_without_such_layers_needs_no_evaluation_mode(self):
        plain = CLEAN.replace("nn.Dropout(0.3),", "").replace("    model.eval()\n", "")
        self.assertEqual(rules(plain), [])

    def test_a_dropout_given_as_an_argument_counts(self):
        code = CLEAN.replace("nn.Dropout(0.3),", "").replace("    model.eval()\n", "")
        code += "\nencoder = make_encoder(d_model=16, dropout=0.3)\n"
        self.assertEqual(rules(code), ["TS008"])
        self.assertEqual(rules(code.replace("dropout=0.3", "dropout=0")), [])

    def test_gradients_that_are_never_cleared(self):
        self.assertEqual(rules(CLEAN.replace("        optim.zero_grad()\n", "")), ["TS009"])
        by_hand = CLEAN.replace("optim.zero_grad()", "for p in model.parameters():\n            p.grad = None")
        self.assertEqual(rules(by_hand), [])

    def test_an_evaluation_loader_that_drops_its_last_batch(self):
        dropped = CLEAN.replace("test_loader = DataLoader(windows(test_raw), batch_size=256)",
                                "test_loader = DataLoader(windows(test_raw), batch_size=256, drop_last=True)")
        self.assertEqual(rules(dropped), ["TS010"])
        self.assertIn("drop_last=True", CLEAN, "the training loader may drop its last batch")

    def test_a_loader_of_values_is_not_an_evaluation_loader(self):
        """Final review R-0198: "val" was looked for as letters, so a loader over `values` or an
        `interval` was read as a validation loader and gave TS010."""
        loader = "{} = DataLoader(make({}), batch_size=32, drop_last=True)\n"
        for target, data in (("loader", "values"), ("loader", "interval")):
            with self.subTest(data=data):
                self.assertEqual(rules(loader.format(target, data)), [])
        for target, data in (("loader", "valset"), ("valloader", "windows"), ("loader", "valid_raw"),
                             ("eval_loader", "windows"), ("loader", "x_test")):
            with self.subTest(target=target, data=data):
                self.assertEqual(rules(loader.format(target, data)), ["TS010"])

    def test_timed_algorithm_choice_is_reported_and_does_not_fail_the_review(self):
        found = checklist.review(CLEAN + "\ntorch.backends.cudnn.benchmark = True\n")
        self.assertEqual([(f.rule, f.severity) for f in found], [("TS011", "minor")])
        self.assertEqual(checklist.verdict(found), "pass")

    def test_the_projects_own_training_script_passes_its_own_checklist(self):
        script = (ROOT / "src" / "auditpapers" / "jobs" / "train_patchtst.py").read_text(encoding="utf-8")
        self.assertEqual(rules(script), [])


class PlantedCases(unittest.TestCase):
    def test_each_planted_training_bug_is_found_where_it_is(self):
        report = benchmark.evaluate(benchmark.checklist_reviewer)
        cases = {case["file"]: case for case in report["cases"]}
        for name, category in (("b21_dropout_left_on.py", "train_mode_eval"),
                               ("b22_gradients_pile_up.py", "gradient_accumulation"),
                               ("b23_test_batch_dropped.py", "eval_drop_last")):
            self.assertEqual([(bug["category"], bug["detected"], bug["localized"]) for bug in cases[name]["bugs"]],
                             [(category, True, True)], name)
            self.assertEqual(len(cases[name]["findings"]), 1, name)
        self.assertEqual(cases["c21_clean_torch_dropout.py"]["findings"], [])


if __name__ == "__main__":
    unittest.main()
