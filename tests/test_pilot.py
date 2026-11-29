"""End-to-end pilot on synthetic data: the system part of stage 2."""

import unittest
from pathlib import Path
from unittest import mock

from _util import HUMAN, PROTOCOL_DIR, ROOT, SMOKE, memory_db, temp_home, tool

from auditpapers import approvals, audit, conclusions, invalidation, lineage, pilot, tables


_CODE_STATE = None


def _run(tmp, db=None, **kwargs):
    """Run the smoke pilot. The source tree is hashed once per test session, not once per run."""
    global _CODE_STATE
    if _CODE_STATE is None:
        _CODE_STATE = pilot.code_state(ROOT)
    db = db or memory_db()
    with mock.patch.object(pilot, "code_state", lambda repo_root=None: dict(_CODE_STATE)):
        return _run_pilot(tmp, db, **kwargs)


def _run_pilot(tmp, db, **kwargs):
    kwargs.setdefault("data", "synthetic")
    kwargs.setdefault("overrides", SMOKE)
    kwargs.setdefault("synthetic_rows", 1000)
    return db, pilot.run_pilot(db, PROTOCOL_DIR, tmp, repo_root=ROOT, **kwargs)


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
        for claim_id in self.outcome.claims:
            rows = lineage.trace(self.db, claim_id, project_id=self.outcome.project_id)
            self.assertTrue(rows)
            for row in rows:
                for field in ("metric_id", "formula_sha256", "predictions_sha256", "config_sha256",
                              "dataset_sha256", "protocol_sha256", "code_tree_sha256"):
                    self.assertTrue(row.get(field), f"{claim_id}: missing {field}")
            self.assertEqual(lineage.verify(self.db, claim_id, project_id=self.outcome.project_id, home=self.home), [])

    def test_leak_detector_ran_and_passed(self):
        self.assertTrue(self.outcome.leak["passed"])
        self.assertEqual(len(self.outcome.leak["checks_run"]), 4)

    def test_statistical_analysis_is_exploratory_without_a_signed_protocol(self):
        self.assertEqual(self.outcome.analysis["test"], "diebold_mariano")
        self.assertEqual(self.outcome.analysis["kind"], "exploratory")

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

    def test_extra_runs_never_feed_a_target_or_a_claim(self):
        self.assertEqual(len(self.outcome.claims), 4)
        self.assertEqual({t["n_runs"] for t in self.outcome.targets}, {1, 2})
        extra_ids = {r["run_id"] for r in self.outcome.runs if r["exploratory"]}
        used = {row["run_id"] for claim in self.outcome.claims
                for row in lineage.trace(self.db, claim, project_id=self.outcome.project_id)}
        self.assertFalse(extra_ids & used)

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


class Tampering(unittest.TestCase):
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

    def test_stored_metric_cannot_be_edited_in_place(self):
        with temp_home() as tmp:
            db, o = _run(tmp)
            with self.assertRaises(Exception):
                db.execute("UPDATE metric SET value = 0.1 WHERE id = ?", (o.runs[1]["metric_ids"]["mse"],))


class Correction(unittest.TestCase):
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


class Guards(unittest.TestCase):
    def test_real_data_needs_a_signed_protocol(self):
        with temp_home() as tmp, self.assertRaisesRegex(pilot.PilotError, "not signed"):
            _run(tmp, data="real", overrides=None)

    def test_overrides_are_refused_on_real_data_and_unknown_ones_everywhere(self):
        with temp_home() as tmp:
            with self.assertRaisesRegex(pilot.PilotError, "overrides"):
                _run(tmp, data="real")
            with self.assertRaisesRegex(pilot.PilotError, "unknown"):
                _run(tmp, overrides={"learning_rate_of_my_choice": 1})

    def test_planted_leak_is_caught_and_the_result_is_inconclusive(self):
        with temp_home() as tmp:
            db, o = _run(tmp, leak="scaler_full")
            self.assertFalse(o.leak["passed"])
            self.assertEqual(o.leak_variant, "scaler_full")
            self.assertEqual(o.classification, "inconclusive")
            self.assertEqual(o.analysis["kind"], "exploratory")
            # The system did its job: it caught the leak. What fails is the scientific result.
            self.assertTrue(o.system_ok, o.system_notes)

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
