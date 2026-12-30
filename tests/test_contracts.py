import json
import os
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from _ett import etth_split
from _util import DRAFT_PROTOCOL_DIR, PROTOCOL_DIR, ROOT, temp_home

from auditpapers import (
    answers,
    contracts,
    literature,
    manuscript_review,
    protocol,
    response,
    studydraft,
    tables,
)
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
        for part in ("train", "val", "test"):
            self.assertEqual(proto.body["split"][part], manifest["split"][part], part)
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

    def test_a_file_that_is_not_yaml_breaks_its_contract(self):
        """Final review R-0013: a YAML syntax error left the reader as yaml.YAMLError, which is not a
        ValueError, so the commands that hold ContractError or ValueError ended in a traceback."""
        with temp_home() as tmp:
            path = Path(tmp) / "dataset_manifest.yaml"
            path.write_text("name: [unclosed\nsha256: null\n", encoding="utf-8")
            with self.assertRaisesRegex(contracts.ContractError, r"dataset_manifest\.yaml is not YAML.*line 2"):
                contracts.load_yaml(path, "dataset_manifest")


class LimitsWrittenTwice(unittest.TestCase):
    def test_a_limit_the_code_holds_as_a_constant_is_the_one_its_schema_states(self):
        """A limit or a list of values typed in a schema and again in Python is the same in both."""
        items = contracts.schema("response_items")["properties"]["items"]["items"]["properties"]
        self.assertEqual(items["quoted_point"]["minLength"], response.MIN_QUOTE)
        self.assertEqual(tuple(items["action"]["enum"]), response.ACTIONS)
        self.assertEqual(tuple(items["targets"]["items"]["properties"]["kind"]["enum"]), manuscript_review.TARGETS)
        comment = contracts.schema("review_comments")["properties"]["comments"]["items"]["properties"]
        self.assertEqual(tuple(comment["target_kind"]["enum"]), manuscript_review.TARGETS)
        self.assertEqual(contracts.schema("tool_answer")["properties"]["summary"]["maxLength"], answers._SUMMARY_LIMIT)
        statement = contracts.schema("synthesis_proposal")["properties"]["statements"]["items"]["properties"]
        self.assertEqual(statement["evidence"]["items"]["properties"]["quote"]["minLength"],
                         literature.MIN_QUOTE_CHARS)
        screening = contracts.schema("review_protocol")["properties"]["screening"]["properties"]
        self.assertEqual(tuple(screening["stages"]["items"]["enum"]), literature.STAGES)
        self.assertEqual(tuple(contracts.schema("screening_decision")["properties"]["stage"]["enum"]),
                         literature.STAGES)


def _at(schema: dict, path: str) -> dict:
    """The part of a schema a dotted path names, with every `description` taken out."""
    node = schema
    for key in path.split("."):
        node = node[key]
    return _undescribed(node)


def _undescribed(node):
    if isinstance(node, dict):
        return {key: _undescribed(value) for key, value in node.items() if key != "description"}
    if isinstance(node, list):
        return [_undescribed(value) for value in node]
    return node


_MODEL = "properties.models.items.properties."
_HYPOTHESIS = "properties.hypotheses.items.properties."
# (first schema, path in it, second schema, path in it)
_COPIES = (
    ("study_request", _MODEL + "origin", "study_protocol", _MODEL + "origin"),
    ("study_request", _HYPOTHESIS + "cells", "study_protocol", _HYPOTHESIS + "cells"),
    ("study_proposal", "properties.task.properties.exclude",
     "study_protocol", "properties.task.properties.exclude"),
    ("study_proposal", _MODEL + "tuning", "study_protocol", _MODEL + "tuning"),
    ("study_proposal", "properties.analysis", "study_protocol", "properties.analysis"),
    ("study_proposal", "properties.stopping_rule", "study_protocol", "properties.stopping_rule"),
)
_ENUMS = (
    ("study_proposal", _MODEL + "role", "study_protocol", _MODEL + "role"),
    ("study_proposal", _MODEL + "executor", "study_protocol", _MODEL + "executor"),
    ("study_request", _MODEL + "executors.items", "study_protocol", _MODEL + "executor"),
    ("study_proposal", "properties.tests.items.properties.statistic",
     "study_protocol", _HYPOTHESIS + "test.properties.statistic"),
    ("study_proposal", "properties.tests.items.properties.unit_of_analysis",
     "study_protocol", _HYPOTHESIS + "test.properties.unit_of_analysis"),
    ("study_request", _HYPOTHESIS + "direction", "study_protocol", _HYPOTHESIS + "test.properties.direction"),
    ("study_request", "properties.task_kind", "study_protocol", "properties.task.properties.kind"),
    ("study_request", "properties.metric_scale", "study_protocol", "properties.metric_scale"),
    ("study_request", "properties.evaluation_mode", "study_protocol", "properties.evaluation_mode"),
    ("study_proposal", "properties.analysis.properties.aggregate",
     "study_protocol", "properties.analysis.properties.aggregate"),
    ("study_proposal", "properties.analysis.properties.multiple_comparisons.properties.correction",
     "study_protocol", "properties.analysis.properties.multiple_comparisons.properties.correction"),
    ("study_proposal", "properties.stopping_rule.properties.on_failed_run",
     "study_protocol", "properties.stopping_rule.properties.on_failed_run"),
)
# Where each schema holds a name of the study: a hypothesis, a dataset, a model or a metric.
# The other patterns of these files (a sha256, an actor, the id of the study) are not names.
_NAMES = {
    "study_request": (
        _HYPOTHESIS + "id",
        _HYPOTHESIS + "cells.properties.datasets.items",
        _HYPOTHESIS + "comparison.items",
        _HYPOTHESIS + "metric",
        "properties.datasets.items.properties.name",
        _MODEL + "name",
        _MODEL + "ablation_of",
    ),
    "study_proposal": (
        "properties.datasets.items",
        "properties.task.properties.exclude.items.properties.dataset",
        _MODEL + "name",
        "properties.metrics.items",
        "properties.tests.items.properties.hypothesis",
    ),
    "study_protocol": (
        _HYPOTHESIS + "id",
        _HYPOTHESIS + "cells.properties.datasets.items",
        _HYPOTHESIS + "test.properties.comparison.items",
        _HYPOTHESIS + "test.properties.metric",
        "properties.datasets.items.properties.name",
        "properties.task.properties.exclude.items.properties.dataset",
        _MODEL + "name",
        _MODEL + "ablation_of",
        "properties.metrics.items",
        "properties.targets.items.properties.metric",
    ),
}


class StudySchemasCopiedBlocks(unittest.TestCase):
    """The request, the proposal and the protocol of a study hold copies of the same blocks.

    The loader of the schemas follows no reference from one file to another, so the copies are
    typed in each file and these tests are what keeps them equal: a proposal that passes its own
    schema must not fail the protocol's on a block they are meant to share.
    """

    def test_a_block_two_study_schemas_hold_is_the_same_in_both(self):
        """Final review R-0512: nothing kept the blocks copied between the study schemas equal."""
        for first, first_path, second, second_path in _COPIES:
            with self.subTest(first=first, path=first_path):
                self.assertEqual(_at(contracts.schema(first), first_path),
                                 _at(contracts.schema(second), second_path))

    def test_a_list_of_values_two_study_schemas_hold_is_the_same_in_both(self):
        """Final review R-0512: nothing kept the lists of values of the study schemas equal."""
        for first, first_path, second, second_path in _ENUMS:
            with self.subTest(first=first, path=first_path):
                self.assertEqual(_at(contracts.schema(first), first_path)["enum"],
                                 _at(contracts.schema(second), second_path)["enum"])

    def test_a_name_in_a_study_schema_has_the_pattern_the_draft_is_checked_with(self):
        """Final review R-0512: the pattern of a name was typed in each schema and again in the code."""
        for name, paths in _NAMES.items():
            for path in paths:
                with self.subTest(schema=name, path=path):
                    self.assertEqual(_at(contracts.schema(name), path)["pattern"], studydraft._NAME.pattern)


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
