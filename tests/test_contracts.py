import json
import os
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from _ett import etth_split
from _util import DRAFT_PROTOCOL_DIR, PROTOCOL_DIR, ROOT, temp_home

from auditpapers import contracts, protocol, tables
from auditpapers.data.ett import ETT_COLUMNS
from auditpapers.predictions import predictions_frame


def _good_frame():
    y = np.arange(2 * 3 * 7, dtype=float).reshape(2, 3, 7)
    return predictions_frame("run_1", "m", np.array([100, 101]), y, y + 0.5, ETT_COLUMNS)


class RepositoryFiles(unittest.TestCase):
    def test_manifests_and_protocol_satisfy_their_contracts(self):
        contracts.load_yaml(PROTOCOL_DIR / "paper_manifest.yaml", "paper_manifest")
        contracts.load_yaml(PROTOCOL_DIR / "dataset_manifest.yaml", "dataset_manifest")
        contracts.load_yaml(PROTOCOL_DIR / "protocol.yaml", "protocol")

    def test_protocol_matches_the_dataset_manifest_and_the_ett_split(self):
        proto = protocol.load(PROTOCOL_DIR)
        manifest = yaml.safe_load((PROTOCOL_DIR / "dataset_manifest.yaml").read_text(encoding="utf-8"))
        self.assertEqual(proto.body["split"]["train"], manifest["split"]["train"])
        self.assertEqual(proto.split, etth_split())
        self.assertEqual(proto.body["task"]["features"], manifest["columns"])
        self.assertEqual(proto.body["normalization"]["fit_on"], "train")

    def test_protocol_targets_match_the_paper_manifest(self):
        proto = protocol.load(PROTOCOL_DIR)
        paper = yaml.safe_load((PROTOCOL_DIR / "paper_manifest.yaml").read_text(encoding="utf-8"))
        published = {c["cell_id"]: c["value"] for t in paper["target_tables"] for c in t["cells"]}
        for target in proto.body["targets"]:
            self.assertEqual(published[target["cell_id"]], target["published"])

    def test_official_code_is_blocked_in_evaluation_mode(self):
        paper = yaml.safe_load((PROTOCOL_DIR / "paper_manifest.yaml").read_text(encoding="utf-8"))
        self.assertEqual(paper["official_code"]["access_in_evaluation_mode"], "blocked")

    def test_dataset_is_not_shipped_in_the_repository(self):
        manifest = yaml.safe_load((PROTOCOL_DIR / "dataset_manifest.yaml").read_text(encoding="utf-8"))
        self.assertFalse(manifest["redistributable"])
        self.assertIn("data/", (ROOT / ".gitignore").read_text(encoding="utf-8"))


class SchemaValidation(unittest.TestCase):
    def test_invalid_protocols_are_rejected(self):
        good = yaml.safe_load((PROTOCOL_DIR / "protocol.yaml").read_text(encoding="utf-8"))
        for mutate in (
            lambda p: p["normalization"].update(fit_on="all"),          # scaling must be train-only
            lambda p: p.pop("seeds"),
            lambda p: p["targets"][0]["tolerance"].update(value=0),
            lambda p: p.update(surprise=1),
            lambda p: p["task"].pop("covariates_at_forecast_time"),
        ):
            bad = yaml.safe_load(yaml.safe_dump(good))
            mutate(bad)
            with self.assertRaises(contracts.ContractError):
                contracts.validate("protocol", bad)

    def test_unknown_contract(self):
        with self.assertRaises(KeyError):
            contracts.schema("does_not_exist")


class PredictionContract(unittest.TestCase):
    def test_good_table_passes(self):
        self.assertEqual(contracts.prediction_errors(_good_frame(), horizon=3), [])

    def test_bad_tables_are_caught(self):
        cases = {
            "nan": lambda f: f.assign(y_pred=np.where(f.index == 0, np.nan, f["y_pred"])),
            "duplicate": lambda f: pd.concat([f, f.iloc[:1]], ignore_index=True),
            "horizon": lambda f: f.assign(step=f["step"] + 5),
            "missing column": lambda f: f.drop(columns=["t0"]),
            "two runs": lambda f: f.assign(run_id=np.where(f.index % 2 == 0, "a", "b")),
            "integer target": lambda f: f.assign(y_true=f["y_true"].astype(int)),
            "empty": lambda f: f.iloc[:0],
        }
        for name, mutate in cases.items():
            with self.subTest(name):
                self.assertTrue(contracts.prediction_errors(mutate(_good_frame()), horizon=3))

    def test_failures_go_to_quarantine(self):
        with temp_home() as tmp:
            frame = _good_frame().drop(columns=["t0"])
            errors = contracts.prediction_errors(frame)
            record = contracts.quarantine_payload(Path(tmp) / "q", "predictions", frame, errors)
            self.assertTrue(Path(record["payload_uri"]).exists())
            self.assertEqual(len(record["payload_sha256"]), 64)
            self.assertEqual(record["errors_json"], errors)


class Tables(unittest.TestCase):
    def test_csv_keeps_labels_and_signed_zero(self):
        from unittest.mock import patch

        frame = _good_frame()
        frame["channel"] = "NA"
        frame["y_true"] = -0.0
        with temp_home() as tmp, patch.object(tables, "parquet_available", return_value=False):
            path, _ = tables.write_table(frame, Path(tmp) / "predictions")
            back = tables.read_table(path)
        self.assertEqual(back.channel.tolist(), frame.channel.tolist())
        self.assertTrue(np.signbit(back.y_true).all())


    def test_prediction_grid_requires_all_steps_and_unique_origins(self):
        frame = _good_frame()
        incomplete = frame.iloc[1:]
        self.assertTrue(contracts.prediction_errors(incomplete, horizon=3))
        duplicated_origin = frame.assign(t0=100)
        self.assertTrue(contracts.prediction_errors(duplicated_origin, horizon=3))

    def test_fractional_forecast_origins_are_refused(self):
        y = np.zeros((1, 1, 1))
        with self.assertRaises(ValueError):
            predictions_frame("run", "model", np.array([3.5]), y, y, ["series"])

    def test_round_trip_preserves_values_exactly(self):
        with temp_home() as tmp:
            frame = _good_frame()
            frame["y_pred"] = frame["y_pred"] / 3.0            # values that need all 17 digits
            path, fmt = tables.write_table(frame, Path(tmp) / "t" / "predictions")
            self.assertIn(fmt, ("parquet", "csv"))
            back = tables.read_table(path)
            np.testing.assert_array_equal(back["y_pred"].to_numpy(), frame["y_pred"].to_numpy())
            self.assertEqual(list(back.columns), list(frame.columns))

    @unittest.skipUnless(tables.parquet_available(), "pyarrow not installed")
    def test_parquet_is_used_when_available(self):
        with temp_home() as tmp:
            self.assertEqual(tables.write_table(_good_frame(), Path(tmp) / "p")[1], "parquet")

    def test_csv_needs_explicit_opt_in(self):
        from unittest.mock import patch

        previous = os.environ.pop("AUDITPAPERS_ALLOW_CSV", None)
        try:
            with temp_home() as tmp, patch.object(tables, "parquet_available", return_value=False), \
                    self.assertRaises(RuntimeError):
                tables.write_table(_good_frame(), Path(tmp) / "p")
        finally:
            if previous is not None:
                os.environ["AUDITPAPERS_ALLOW_CSV"] = previous


class ProtocolSigning(unittest.TestCase):
    def _copy(self, tmp):
        for name in ("protocol.yaml", "paper_manifest.yaml", "dataset_manifest.yaml"):
            (Path(tmp) / name).write_text((PROTOCOL_DIR / name).read_text(encoding="utf-8"), encoding="utf-8")
        return Path(tmp)

    def test_a_signed_repository_protocol_still_matches_its_signature(self):
        """Editing protocol.yaml after signing must break the build, not pass unnoticed."""
        lock = PROTOCOL_DIR / "protocol.lock.json"
        if not lock.exists():
            self.assertFalse(protocol.load(PROTOCOL_DIR).signed)
            return
        record = json.loads(lock.read_text(encoding="utf-8"))
        loaded = protocol.load(PROTOCOL_DIR)
        self.assertTrue(loaded.signed, "protocol.yaml no longer matches protocol.lock.json: it was edited after signing")
        self.assertEqual(record["sha256"], loaded.sha256)
        self.assertTrue(record["signed_by"].startswith("human:"))

    def test_the_draft_copy_used_by_the_tests_is_unsigned(self):
        self.assertFalse(protocol.load(DRAFT_PROTOCOL_DIR).signed)
        self.assertEqual(protocol.load(DRAFT_PROTOCOL_DIR).sha256, protocol.load(PROTOCOL_DIR).sha256)

    def test_only_a_human_signs(self):
        with temp_home() as tmp:
            directory = self._copy(tmp)
            for signer in ("agent:planner", "tool:pilot"):
                with self.assertRaises(PermissionError):
                    protocol.sign(directory, signer)
            self.assertTrue(protocol.sign(directory, "human:owner").signed)

    def test_editing_a_signed_protocol_unsigns_it(self):
        with temp_home() as tmp:
            directory = self._copy(tmp)
            signed = protocol.sign(directory, "human:owner")
            body = yaml.safe_load((directory / "protocol.yaml").read_text(encoding="utf-8"))
            body["training"]["learning_rate"] = 0.01
            (directory / "protocol.yaml").write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")
            edited = protocol.load(directory)
            self.assertFalse(edited.signed)
            self.assertNotEqual(edited.sha256, signed.sha256)

    def test_status_field_alone_does_not_change_the_hash(self):
        with temp_home() as tmp:
            directory = self._copy(tmp)
            before = protocol.load(directory).sha256
            body = yaml.safe_load((directory / "protocol.yaml").read_text(encoding="utf-8"))
            body["status"] = "signed"
            (directory / "protocol.yaml").write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")
            self.assertEqual(protocol.load(directory).sha256, before)


if __name__ == "__main__":
    unittest.main()
