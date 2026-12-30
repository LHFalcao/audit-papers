"""End-to-end pilot on synthetic data: the system part of stage 2."""

import sqlite3
import unittest
from pathlib import Path
from unittest import mock

from _util import DRAFT_PROTOCOL_DIR, HUMAN, PROTOCOL_DIR, ROOT, SMOKE, memory_db, temp_home, tool

from auditpapers import approvals, audit, conclusions, invalidation, lineage, pilot, tables

_CODE_STATE = None


def _run(tmp, db=None, code=None, **kwargs):
    """Run the smoke pilot. The source tree is hashed once per test session, not once per run.

    `code` replaces entries of the recorded code state, as `{"dirty": True}` for an uncommitted tree.
    """
    global _CODE_STATE
    if _CODE_STATE is None:
        _CODE_STATE = pilot.code_state(ROOT)
    db = db or memory_db()
    with mock.patch.object(pilot, "code_state", lambda repo_root=None: {**_CODE_STATE, **(code or {})}):
        return _run_pilot(tmp, db, **kwargs)


def _run_pilot(tmp, db, **kwargs):
    kwargs.setdefault("data", "synthetic")
    kwargs.setdefault("overrides", SMOKE)
    kwargs.setdefault("synthetic_rows", 1000)
    return db, pilot.run_pilot(db, kwargs.pop("protocol_dir", DRAFT_PROTOCOL_DIR), tmp, repo_root=ROOT, **kwargs)


class SmokePilot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = temp_home()
        cls.home = cls._tmp.name
        cls.db, cls.outcome = _run(cls.home)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_system_is_accepted_but_reproduction_is_not_claimed(self):
        o = self.outcome
        self.assertTrue(o.system_ok, o.system_notes)
        self.assertEqual(o.classification, "inconclusive")       # synthetic, unsigned, overridden
        self.assertFalse(o.protocol_signed)
        self.assertTrue(all(not t["comparable"] for t in o.targets))
        self.assertTrue(o.deviations)

    def test_baseline_and_every_seed_ran(self):
        models = [(r["model"], r["seed"]) for r in self.outcome.runs]
        self.assertEqual(models, [("Repeat", 0), ("DLinear", 1), ("DLinear", 2)])
        dlinear = [r["metrics"]["mse"] for r in self.outcome.runs if r["model"] == "DLinear"]
        self.assertLess(max(dlinear), self.outcome.runs[0]["metrics"]["mse"])   # beats the naive baseline

    def test_every_claim_traces_back_to_predictions_config_data_and_code(self):
        self.assertEqual(len(self.outcome.claims), 6)
        for claim_id in self.outcome.claims:
            rows = lineage.trace(self.db, claim_id, project_id=self.outcome.project_id)
            self.assertTrue(rows)
            for row in rows:
                for field in ("metric_id", "formula_sha256", "predictions_sha256", "config_sha256",
                              "dataset_sha256", "protocol_sha256", "code_tree_sha256"):
                    self.assertTrue(row.get(field), f"{claim_id}: missing {field}")
            self.assertEqual(lineage.verify(self.db, claim_id, project_id=self.outcome.project_id, home=self.home), [])

    def test_each_cell_has_a_reproduction_claim_and_the_paper_model_a_mechanism_claim(self):
        o = self.outcome                                          # ADR-038
        kinds = {r["id"]: r["kind"] for r in self.db.query("SELECT id, kind FROM claim")}
        self.assertEqual(sorted(kinds), sorted(o.claims))
        self.assertEqual({kinds[t["claim_id"]] for t in o.targets}, {"reproduction"})
        cells = {r["id"]: r["cell_id"] for r in self.db.query("SELECT id, cell_id FROM claim")}
        for target in o.targets:
            for claim_id in filter(None, (target["claim_id"], target["mechanism_claim_id"])):
                self.assertEqual(cells[claim_id], target["cell_id"])
        self.assertEqual(len({t["claim_id"] for t in o.targets}), 4)
        for target in o.targets:
            if target["model"] == "DLinear":
                self.assertEqual(kinds[target["mechanism_claim_id"]], "mechanism")
                text = self.db.one("SELECT text FROM claim WHERE id = ?", (target["mechanism_claim_id"],))["text"]
                self.assertIn("the trend decomposition explains", text)
                self.assertIn("No ablation was run", text)
                evidence = {r["metric_id"] for r in lineage.trace(self.db, target["mechanism_claim_id"],
                                                                 project_id=o.project_id)}
                self.assertEqual(evidence, set(target["metric_ids"]))
            else:
                self.assertIsNone(target["mechanism_claim_id"])

    def test_report_names_the_mechanism_claims(self):
        text = Path(self.outcome.report_path).read_text(encoding="utf-8")
        for target in self.outcome.targets:
            if target["mechanism_claim_id"]:
                self.assertIn(target["mechanism_claim_id"], text)

    def test_leak_detector_ran_and_passed(self):
        self.assertTrue(self.outcome.leak["passed"])
        self.assertEqual(len(self.outcome.leak["checks_run"]), 4)

    def test_statistical_analysis_is_exploratory_without_a_signed_protocol(self):
        self.assertEqual(self.outcome.analysis["test"], "diebold_mariano")
        self.assertEqual(self.outcome.analysis["kind"], "exploratory")

    def test_the_report_says_why_the_analysis_is_exploratory(self):
        """Final review R-0828: the report said 'Exploratory analysis' and left out the reason the analysis row records."""
        row = self.db.one("SELECT deviation FROM analysis WHERE test = 'diebold_mariano'")
        self.assertTrue(row["deviation"])
        self.assertEqual(self.outcome.analysis["deviation"], row["deviation"])
        text = Path(self.outcome.report_path).read_text(encoding="utf-8")
        self.assertIn(f"**Exploratory** analysis: {row['deviation']}.", text)

    def test_report_includes_registered_seed_range(self):
        text = Path(self.outcome.report_path).read_text(encoding="utf-8")
        for target in self.outcome.targets:
            row = next(line for line in text.splitlines() if line.startswith("| " + target["cell_id"]))
            self.assertIn(f"{target['min']:.4f} to {target['max']:.4f}", row)

    def test_report_is_written_and_says_it_is_not_a_reproduction(self):
        text = Path(self.outcome.report_path).read_text(encoding="utf-8")
        self.assertIn("inconclusive", text)
        self.assertIn("synthetic", text)

    def test_audit_chain_is_intact(self):
        self.assertEqual(audit.verify(self.db), (True, None))

    def test_claims_are_proposals_until_reviewed(self):
        rows = self.db.query("SELECT assessment FROM claim")
        self.assertEqual({r["assessment"] for r in rows}, {"proposed"})

    def test_adversarial_review_refutes_claims_on_synthetic_data(self):
        with temp_home() as tmp:
            db, o = _run(tmp)
            verdicts = conclusions.challenge(db, o.project_id, o.experiment_id, o.pipeline_id)
            self.assertEqual(len(verdicts), len(o.claims))
            self.assertTrue(all(v["assessment"] == "refuted" for v in verdicts))


class Extras(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = temp_home()
        cls.db, cls.outcome = _run(cls._tmp.name, extras=True)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_ablation_and_seasonal_baseline_run_as_exploratory(self):
        extra = [(r["model"], r["seed"]) for r in self.outcome.runs if r["exploratory"]]
        self.assertEqual(extra, [("SeasonalNaive", 0), ("Linear", 1), ("Linear", 2)])
        row = self.db.one("SELECT kind, deviation FROM analysis WHERE test = 'ablation_and_extra_baseline'")
        self.assertEqual(row["kind"], "exploratory")
        self.assertTrue(row["deviation"])

    def test_extra_runs_never_feed_a_target_or_the_evidence_of_a_claim(self):
        self.assertEqual(len(self.outcome.claims), 6)
        self.assertEqual({t["n_runs"] for t in self.outcome.targets}, {1, 2})
        extra_ids = {r["run_id"] for r in self.outcome.runs if r["exploratory"]}
        used = {row["run_id"] for claim in self.outcome.claims
                for row in lineage.trace(self.db, claim, project_id=self.outcome.project_id)}
        self.assertFalse(extra_ids & used)

    def test_the_mechanism_claim_names_the_ablation_and_goes_stale_with_it(self):
        with temp_home() as tmp:
            db, o = _run(tmp, extras=True)
            target = next(t for t in o.targets if t["model"] == "DLinear" and t["metric"] == "mse")
            text = db.one("SELECT text FROM claim WHERE id = ?", (target["mechanism_claim_id"],))["text"]
            self.assertIn("Without it (Linear):", text)
            self.assertNotIn("No ablation was run", text)
            ablated = next(r for r in o.runs if r["model"] == "Linear")["metric_ids"]["mse"]
            stale = invalidation.propagate(db, o.project_id, "metric", ablated, "test", tool())
            self.assertIn(("claim", target["mechanism_claim_id"]), stale)
            self.assertNotIn(("claim", target["claim_id"]), stale)

    def test_extra_runs_keep_predictions_and_metrics_like_any_run(self):
        for run in self.outcome.runs:
            self.assertTrue((Path(self._tmp.name) / run["predictions_uri"]).exists())
            self.assertEqual(set(run["metrics"]), {"mse", "mae"})

    def test_report_separates_exploratory_results(self):
        text = Path(self.outcome.report_path).read_text(encoding="utf-8")
        self.assertIn("Exploratory analyses (outside the protocol)", text)
        self.assertIn("Linear (exploratory)", text)

    def test_devil_advocate_uses_the_ablation(self):
        verdicts = conclusions.challenge(self.db, self.outcome.project_id, self.outcome.experiment_id,
                                         self.outcome.pipeline_id)
        texts = " ".join(a["text"] for v in verdicts for a in v["counterarguments"])
        self.assertNotIn("no ablation was recorded", texts)


class ScientificDecision(unittest.TestCase):
    def test_decimal_boundary_is_inclusive_without_widening_it(self):
        import math
        tolerance = {"kind": "absolute", "value": 0.010}
        self.assertTrue(pilot.metrics.within_tolerance(0.385, 0.375, tolerance))
        self.assertFalse(pilot.metrics.within_tolerance(math.nextafter(0.385, math.inf), 0.375, tolerance))

    def test_relative_tolerance_is_a_share_of_the_published_value(self):
        import math
        four_percent = {"kind": "relative", "value": 0.04}
        within = pilot.metrics.within_tolerance
        self.assertTrue(within(0.390, 0.375, four_percent))          # 0.375 * 1.04, on the boundary
        self.assertTrue(within(0.360, 0.375, four_percent))          # 0.375 * 0.96, on the boundary
        self.assertFalse(within(math.nextafter(0.390, math.inf), 0.375, four_percent))
        self.assertFalse(within(math.nextafter(0.360, -math.inf), 0.375, four_percent))
        self.assertTrue(within(0.41496, 0.399, four_percent))
        self.assertFalse(within(0.41497, 0.399, four_percent))

    def test_tolerance_is_described_with_the_interval_it_accepts(self):
        describe = pilot.metrics.describe_tolerance
        self.assertEqual(describe(0.375, {"kind": "relative", "value": 0.04}), "±4% (0.36 to 0.39)")
        self.assertEqual(describe(0.399, {"kind": "relative", "value": 0.04}), "±4% (0.38304 to 0.41496)")
        self.assertEqual(describe(1.295, {"kind": "absolute", "value": 0.005}), "±0.005 (1.29 to 1.3)")

    def test_registered_tolerances_are_the_ones_the_owner_set(self):
        import yaml
        body = yaml.safe_load((PROTOCOL_DIR / "protocol.yaml").read_text(encoding="utf-8"))
        tolerances = {t["cell_id"]: t["tolerance"] for t in body["targets"]}
        for cell in ("T2-ETTh1-96-DLinear-MSE", "T2-ETTh1-96-DLinear-MAE"):
            self.assertEqual(tolerances[cell], {"kind": "relative", "value": 0.04})
        for cell in ("T2-ETTh1-96-Repeat-MSE", "T2-ETTh1-96-Repeat-MAE"):
            self.assertEqual(tolerances[cell], {"kind": "absolute", "value": 0.005})

    def test_failed_repeat_or_failed_integrity_prevents_reproduction(self):
        from types import SimpleNamespace

        targets = [{"central": True, "within": True, "model": "DLinear"},
                   {"central": False, "within": False, "model": "Repeat"}]
        outcome = SimpleNamespace(targets=targets, system_ok=True, deviations=[])
        self.assertEqual(pilot._classification(outcome, True), "inconclusive")
        targets[1]["within"] = True
        outcome.system_ok = False
        self.assertEqual(pilot._classification(outcome, True), "inconclusive")


class ProtocolSnapshot(unittest.TestCase):
    def test_each_experiment_keeps_its_protocol_state_at_run_time(self):
        from dataclasses import replace
        proto = pilot.protocol_mod.load(DRAFT_PROTOCOL_DIR)
        with temp_home() as tmp:
            db, first = _run(tmp)
            with mock.patch.object(pilot.protocol_mod, "load", return_value=replace(proto, signed=True)):
                _, second = _run(tmp, db=db)
            for expected, outcome in ((False, first), (True, second)):
                rows = lineage.trace(db, outcome.claims[0], project_id=outcome.project_id)
                self.assertEqual({bool(r["protocol_signed"]) for r in rows}, {expected})


class Tampering(unittest.TestCase):
    def test_lineage_checks_recorded_identity_count_and_exact_value(self):
        import math
        with temp_home() as tmp:
            db, outcome = _run(tmp)
            claim = outcome.targets[0]["claim_id"]
            rows = lineage.trace(db, claim, project_id=outcome.project_id)
            for field, value in (("metric_value", math.nextafter(rows[0]["metric_value"], math.inf)),
                                 ("config_sha256", "0" * 64), ("formula_ref", "wrong"),
                                 ("n_obs", 1), ("run_id", "wrong")):
                with self.subTest(field=field), mock.patch.object(
                        lineage, "trace", return_value=[{**rows[0], field: value}]):
                    self.assertTrue(lineage.verify(db, claim, project_id=outcome.project_id, home=tmp))

    def test_edited_prediction_table_is_detected(self):
        with temp_home() as tmp:
            db, o = _run(tmp)
            path = Path(tmp) / o.runs[1]["predictions_uri"]
            frame = tables.read_table(path)
            frame.loc[0, "y_pred"] += 1.0
            tables.write_table(frame, path.with_suffix(""))
            problems = lineage.verify(db, o.targets[0]["claim_id"], project_id=o.project_id, home=tmp)
            self.assertTrue(any("hash differs" in p for p in problems), problems)

    def test_deleted_prediction_table_is_detected(self):
        with temp_home() as tmp:
            db, o = _run(tmp)
            (Path(tmp) / o.runs[1]["predictions_uri"]).unlink()
            problems = lineage.verify(db, o.targets[0]["claim_id"], project_id=o.project_id, home=tmp)
            self.assertTrue(any("missing" in p for p in problems))

    def test_claim_cannot_cite_another_projects_metric(self):
        import sqlite3

        from auditpapers import store
        with temp_home() as tmp:
            db, outcome = _run(tmp)
            other = store.ensure_project(db, "other", HUMAN)
            claim = store.insert(db, "claim", {"project_id": other, "text": "other result"}, tool())
            with self.assertRaises((ValueError, sqlite3.IntegrityError)):
                store.insert(db, "claim_evidence", {"project_id": other, "claim_id": claim,
                             "metric_id": outcome.runs[0]["metric_ids"]["mse"], "relation": "supports"}, tool())
            self.assertEqual(lineage.trace(db, claim, project_id=other), [])

    def test_stored_metric_cannot_be_edited_in_place(self):
        with temp_home() as tmp:
            db, o = _run(tmp)
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("UPDATE metric SET value = 0.1 WHERE id = ?", (o.runs[1]["metric_ids"]["mse"],))


class Correction(unittest.TestCase):
    def test_one_ulp_correction_is_recomputed(self):
        import math
        with temp_home() as tmp:
            db, outcome = _run(tmp)
            run = outcome.runs[0]
            value = run["metrics"]["mse"]
            invalidation.correct_metric(db, outcome.project_id, run["metric_ids"]["mse"],
                                        math.nextafter(value, math.inf), "round trip", tool())
            fixes = invalidation.recompute_run(db, outcome.project_id, run["run_id"], tmp, tool())
            self.assertEqual([fix["new_value"] for fix in fixes], [value])


    def test_correcting_a_metric_invalidates_what_depends_on_it(self):
        with temp_home() as tmp:
            db, o = _run(tmp)
            target = o.targets[0]
            new_id, stale = invalidation.correct_metric(
                db, o.project_id, target["metric_ids"][0], 0.5, "formula bug found in review", tool())
            kinds = {kind for kind, _ in stale}
            self.assertIn("claim", kinds)
            self.assertIn(("claim", target["claim_id"]), stale)
            claim = db.one("SELECT stale, stale_reason FROM claim WHERE id = ?", (target["claim_id"],))
            self.assertEqual(claim["stale"], 1)
            self.assertIn("corrected", claim["stale_reason"])
            old = db.one("SELECT status FROM metric WHERE id = ?", (target["metric_ids"][0],))
            new = db.one("SELECT status, supersedes_id, value FROM metric WHERE id = ?", (new_id,))
            self.assertEqual((old["status"], new["status"], new["supersedes_id"]),
                             ("superseded", "current", target["metric_ids"][0]))
            # The report and the analysis built on the old number are stale too.
            self.assertTrue(db.one("SELECT COUNT(*) AS n FROM artifact WHERE stale = 1")["n"] >= 1)
            problems = lineage.verify(db, target["claim_id"], project_id=o.project_id, home=tmp)
            self.assertTrue(any("stale" in p for p in problems))
            # Claims that never used that metric are untouched.
            other = o.targets[2]["claim_id"]
            self.assertEqual(db.one("SELECT stale FROM claim WHERE id = ?", (other,))["stale"], 0)

    def test_correction_needs_a_reason_and_keeps_history(self):
        with temp_home() as tmp:
            db, o = _run(tmp)
            metric_id = o.runs[0]["metric_ids"]["mse"]
            with self.assertRaises(ValueError):
                invalidation.correct_metric(db, o.project_id, metric_id, 1.0, "  ", tool())
            invalidation.correct_metric(db, o.project_id, metric_id, 1.0, "recount", tool())
            self.assertEqual(db.one("SELECT COUNT(*) AS n FROM metric WHERE id = ?", (metric_id,))["n"], 1)
            with self.assertRaises(ValueError):      # the old row is history, not correctable again
                invalidation.correct_metric(db, o.project_id, metric_id, 2.0, "again", tool())

    def test_recompute_without_changes_corrects_nothing(self):
        with temp_home() as tmp:
            db, o = _run(tmp)
            self.assertEqual(invalidation.recompute_run(db, o.project_id, o.runs[1]["run_id"], tmp, tool()), [])

    def test_a_metric_whose_formula_is_gone_stops_the_recomputation_before_any_correction(self):
        """Final review R-0645: a metric row whose name has no formula now ended `recompute_run` in a
        KeyError, after the corrections of the run's other metrics were already on record."""
        from auditpapers import store
        with temp_home() as tmp:
            db, outcome = _run(tmp)
            run = outcome.runs[0]
            kept = db.one("SELECT * FROM metric WHERE id = ?", (run["metric_ids"]["mse"],))
            invalidation.correct_metric(db, outcome.project_id, kept["id"], kept["value"] + 1.0, "to be undone", tool())
            store.insert(db, "metric", {
                "project_id": outcome.project_id, "run_id": run["run_id"],
                "predictions_artifact_id": kept["predictions_artifact_id"], "name": "mape", "value": 0.0,
                "scale": kept["scale"], "n_obs": kept["n_obs"], "formula_ref": "metrics.mape",
                "formula_sha256": "a" * 64}, tool(name="tool:metrics"))
            rows = db.one("SELECT COUNT(*) AS n FROM metric")["n"]
            with self.assertRaisesRegex(RuntimeError, "metric mape of run .* has no formula in this code now"):
                invalidation.recompute_run(db, outcome.project_id, run["run_id"], tmp, tool())
            self.assertEqual(db.one("SELECT COUNT(*) AS n FROM metric")["n"], rows)


class Guards(unittest.TestCase):
    def test_real_data_needs_a_signed_protocol(self):
        with temp_home() as tmp, self.assertRaisesRegex(pilot.PilotError, "not signed"):
            _run(tmp, data="real", overrides=None)

    def test_a_protocol_folder_that_cannot_be_read_is_a_refusal_of_the_pilot(self):
        """Final review R-0011: a folder with no protocol, a protocol that fails its contract, a damaged
        lock or a manifest with a syntax error left `run_pilot` as OSError or ValueError, which
        `pilot run` does not hold, so the command ended in a traceback."""
        import shutil

        def no_protocol(folder):
            (folder / "protocol.yaml").unlink()

        def outside_the_contract(folder):
            path = folder / "protocol.yaml"
            path.write_text(path.read_text(encoding="utf-8") + "\nsurprise: 1\n", encoding="utf-8")

        def damaged_lock(folder):
            (folder / "protocol.lock.json").write_text("{", encoding="utf-8")

        def manifest_not_yaml(folder):
            (folder / "dataset_manifest.yaml").write_text("name: [unclosed\nsha256: null\n", encoding="utf-8")

        for damage in (no_protocol, outside_the_contract, damaged_lock, manifest_not_yaml):
            with self.subTest(damage=damage.__name__), temp_home() as tmp:
                directory = Path(tmp) / "protocol"
                shutil.copytree(DRAFT_PROTOCOL_DIR, directory)
                damage(directory)
                db = memory_db()
                with self.assertRaisesRegex(pilot.PilotError, "the protocol folder .* cannot be read"):
                    _run(tmp, db=db, protocol_dir=directory)
                self.assertEqual(db.query("SELECT id FROM project"), [])

    def test_real_data_needs_target_values_confirmed_by_a_human(self):
        import shutil

        import yaml
        with temp_home() as tmp:
            directory = Path(tmp) / "protocol"
            shutil.copytree(DRAFT_PROTOCOL_DIR, directory)
            manifest = directory / "paper_manifest.yaml"
            body = yaml.safe_load(manifest.read_text(encoding="utf-8"))
            body["human_verified"] = False
            manifest.write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")
            pilot.protocol_mod.sign(directory, "human:owner")
            with self.assertRaisesRegex(pilot.PilotError, "confirmed by a human"):
                _run(tmp, protocol_dir=directory, data="real", overrides=None)
            body["human_verified"] = True
            manifest.write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")
            with self.assertRaisesRegex(pilot.PilotError, "dataset not found"):      # past both gates
                _run(tmp, protocol_dir=directory, data="real", overrides=None)

    def test_real_data_needs_the_features_to_be_the_columns_of_the_file_in_their_order(self):
        """Final review R-0189: on real data the channels were named by the protocol and valued by the
        file's seven columns, never compared, so other names or another order mislabelled the predictions."""
        import shutil

        import yaml
        changes = {"one column": lambda names: names[-1:],
                   "two columns swapped": lambda names: [names[1], names[0], *names[2:]]}
        for said, change in changes.items():
            with self.subTest(said), temp_home() as tmp:
                directory = Path(tmp) / "protocol"
                shutil.copytree(DRAFT_PROTOCOL_DIR, directory)
                body = yaml.safe_load((directory / "protocol.yaml").read_text(encoding="utf-8"))
                body["task"]["features"] = change(body["task"]["features"])
                (directory / "protocol.yaml").write_text(yaml.safe_dump(body), encoding="utf-8")
                pilot.protocol_mod.sign(directory, "human:owner")
                db = memory_db()
                with self.assertRaisesRegex(pilot.PilotError, "features of the protocol are not the columns"):
                    _run(tmp, db=db, protocol_dir=directory, data="real", overrides=None)
                self.assertEqual(db.one("SELECT COUNT(*) AS n FROM run")["n"], 0)

    def _refused_before_any_run(self, changes: dict) -> None:
        """Each change made to a copy of the draft protocol is refused, in the words given, with no run made."""
        import shutil

        import yaml
        for said, change in changes.items():
            with self.subTest(said), temp_home() as tmp:
                directory = Path(tmp) / "protocol"
                shutil.copytree(DRAFT_PROTOCOL_DIR, directory)
                body = yaml.safe_load((directory / "protocol.yaml").read_text(encoding="utf-8"))
                change(body)
                (directory / "protocol.yaml").write_text(yaml.safe_dump(body), encoding="utf-8")
                db = memory_db()
                with self.assertRaises(pilot.PilotError) as raised:
                    _run(tmp, db=db, protocol_dir=directory)
                self.assertIn(said, str(raised.exception))
                self.assertEqual(db.one("SELECT COUNT(*) AS n FROM run")["n"], 0)
                self.assertEqual(db.one("SELECT COUNT(*) AS n FROM experiment")["n"], 0)

    def test_a_protocol_the_pilot_does_not_run_as_written_is_refused_before_any_run(self):
        """Sweep S-106: every run was made and recorded, then the pilot crashed on the target of another model."""
        self._refused_before_any_run({
            "a target of Linear": lambda body: body["targets"][0].update(model="Linear"),
            "registers 'Naive'": lambda body: body["baselines"][0].update(name="Naive"),
            "registers ['DLinear', 'Linear']":
                lambda body: body["confirmatory_analysis"].update(comparison=["DLinear", "Linear"])})

    def test_a_learning_rate_schedule_or_an_order_of_batches_the_pilot_does_not_train_with_is_refused(self):
        """Final review R-0142: another schedule or unshuffled batches were signed, then trained as halving and shuffled."""
        self._refused_before_any_run({
            "registers 'constant'": lambda body: body["training"]["lr_schedule"].update(kind="constant"),
            "shuffle_train is False": lambda body: body["training"].update(shuffle_train=False)})

    def test_another_model_or_a_second_baseline_is_refused_before_any_run(self):
        """Final review R-0187: a protocol naming another model or two baselines was run as DLinear against Repeat alone."""
        self._refused_before_any_run({
            "registers the model 'PatchTST'": lambda body: body["model"].update(name="PatchTST"),
            "registers 2: Repeat, SeasonalNaive":
                lambda body: body["baselines"].append({"name": "SeasonalNaive"})})

    def test_a_target_on_a_metric_the_protocol_does_not_list_is_refused_before_any_run(self):
        """Final review R-0022: a target on mae beside `metrics: [mse]` ended in KeyError after every run was recorded."""
        self._refused_before_any_run({
            "a target names mae, which the protocol's metrics do not list":
                lambda body: body.update(metrics=["mse"])})

    def test_the_report_of_extra_runs_is_written_when_the_protocol_lists_one_metric(self):
        """Final review R-0022: with `metrics: [mse]` and extra runs, the report ended in KeyError on the MAE column."""
        import shutil

        import yaml
        with temp_home() as tmp:
            directory = Path(tmp) / "protocol"
            shutil.copytree(DRAFT_PROTOCOL_DIR, directory)
            body = yaml.safe_load((directory / "protocol.yaml").read_text(encoding="utf-8"))
            body["metrics"] = ["mse"]
            body["targets"] = [t for t in body["targets"] if t["metric"] == "mse"]
            (directory / "protocol.yaml").write_text(yaml.safe_dump(body), encoding="utf-8")
            _db, o = _run(tmp, protocol_dir=directory, extras=True)
            text = Path(o.report_path).read_text(encoding="utf-8")
            row = next(line for line in text.splitlines() if line.startswith("| Linear |"))
            self.assertEqual(row.split("|")[4].strip(), "nan")          # the MAE column of a metric not computed
            self.assertEqual(row.split("|")[5].strip(), "2")            # two Linear runs

    def test_the_report_names_the_project_the_claims_were_written_to(self):
        """Final review R-0830: for a protocol of an article, the report pointed `lineage show` at the protocol's id."""
        import shutil

        import yaml
        with temp_home() as tmp:
            directory = Path(tmp) / "protocol"
            shutil.copytree(DRAFT_PROTOCOL_DIR, directory)
            body = yaml.safe_load((directory / "protocol.yaml").read_text(encoding="utf-8"))
            body["article"] = "my-article"
            (directory / "protocol.yaml").write_text(yaml.safe_dump(body), encoding="utf-8")
            _db, o = _run(tmp, protocol_dir=directory)
            text = Path(o.report_path).read_text(encoding="utf-8")
            self.assertIn("auditpapers lineage show <claim id> --project my-article", text)
            self.assertIn("auditpapers lineage verify <claim id> --project my-article", text)

    def test_an_even_or_non_positive_moving_average_kernel_is_refused_before_any_run(self):
        """Final review R-0754: a kernel of 24 failed inside the first DLinear run, after runs were recorded."""
        self._refused_before_any_run({
            "moving_average_kernel is 24": lambda body: body["model"].update(moving_average_kernel=24),
            "moving_average_kernel is -3": lambda body: body["model"].update(moving_average_kernel=-3)})

    def test_overrides_are_refused_on_real_data_and_unknown_ones_everywhere(self):
        with temp_home() as tmp:
            with self.assertRaisesRegex(pilot.PilotError, "overrides"):
                _run(tmp, data="real")
            with self.assertRaisesRegex(pilot.PilotError, "unknown"):
                _run(tmp, overrides={"learning_rate_of_my_choice": 1})

    def test_planted_leak_is_caught_and_the_result_is_inconclusive(self):
        with temp_home() as tmp:
            _db, o = _run(tmp, leak="scaler_full")
            self.assertFalse(o.leak["passed"])
            self.assertEqual(o.leak_variant, "scaler_full")
            self.assertEqual(o.classification, "inconclusive")
            self.assertEqual(o.analysis["kind"], "exploratory")
            # The system did its job: it caught the leak. What fails is the scientific result.
            self.assertTrue(o.system_ok, o.system_notes)

    def test_an_uncommitted_tree_is_noted_without_failing_the_system(self):
        """Final review R-0773: the system result was decided by the wording of the dirty-tree note.

        A tree with uncommitted changes is a warning, not a failure: the run is accepted and says so.
        """
        with temp_home() as tmp:
            _db, o = _run(tmp, code={"dirty": True})
            self.assertTrue(o.system_ok, o.system_notes)
            self.assertEqual(o.system_notes, ["no clean commit: results are tied to the source-tree hash only"])

    def test_conclusions_without_counter_arguments_do_not_reach_the_gate(self):
        with temp_home() as tmp:
            db, o = _run(tmp)
            bare = [{"claim_id": c, "text": "x", "assessment": None} for c in o.claims]
            with self.assertRaises(ValueError):
                conclusions.request_gate(db, o.project_id, o.experiment_id, bare, o.protocol_sha256, o.pipeline_id)

    def test_approving_a_conclusion_does_not_turn_it_into_evidence(self):
        with temp_home() as tmp:
            db, o = _run(tmp)
            verdicts = conclusions.challenge(db, o.project_id, o.experiment_id, o.pipeline_id)
            before = db.query("SELECT id, assessment, stale, text FROM claim ORDER BY id")
            metrics_before = db.one("SELECT COUNT(*) AS n FROM metric")["n"]
            approval_id = conclusions.request_gate(db, o.project_id, o.experiment_id, verdicts,
                                                   o.protocol_sha256, o.pipeline_id)
            approvals.decide(db, approval_id, verdict="approved", prov=HUMAN, review_seconds=90, rationale="ok")
            self.assertEqual(db.query("SELECT id, assessment, stale, text FROM claim ORDER BY id"), before)
            self.assertEqual(db.one("SELECT COUNT(*) AS n FROM metric")["n"], metrics_before)
            self.assertEqual(db.one("SELECT COUNT(*) AS n FROM decision WHERE approval_id = ?", (approval_id,))["n"], 1)


if __name__ == "__main__":
    unittest.main()
