"""`conclusions challenge` and the grid of a study.

The generic command judges an experiment as one comparison: it knows neither the cells of a study nor
the role a model has in it. Pointed at the grid of a study it refuses, writes nothing and names the
commands that conclude and send a study. Any other experiment is judged as before.
"""
import os
from unittest import mock

from _util import HUMAN
from click.testing import CliRunner
from test_study_submit import World as Submitting

from auditpapers import conclusions, store
from auditpapers.cli import main
from auditpapers.db import connect


class World(Submitting):
    def setUp(self):
        super().setUp()
        self.db = connect(f"sqlite:///{(self.home / 'auditpapers.sqlite').as_posix()}")
        self.addCleanup(self.db.close)

    def grid(self):
        return self.db.one("SELECT id FROM experiment WHERE name = 'grid'")["id"]

    def call(self, project, experiment, *more):
        with mock.patch.dict(os.environ, {"AUDITPAPERS_HOME": str(self.home)}):
            os.environ.pop("AUDITPAPERS_DB_URL", None)
            return CliRunner().invoke(
                main, ["conclusions", "challenge", "--project", project, "--experiment", experiment, *more])

    def written(self):
        return (self.claims(), self.count("observation"), self.approvals())


class TheGridOfAStudy(World):
    def test_the_study_of_an_experiment_is_the_one_its_runs_carry(self):
        self.made()
        self.assertEqual(conclusions.study_of(self.db, self.grid()), self.body["id"])

    def test_it_is_refused_and_the_commands_of_a_study_are_named(self):
        self.made().concluded()
        before = self.written()
        out = self.call(self.body["id"], self.grid())
        self.assertNotEqual(out.exit_code, 0)
        self.assertIn(f"is the grid of the study '{self.body['id']}'", out.output)
        self.assertIn("auditpapers study conclude", out.output)
        self.assertIn("auditpapers study submit", out.output)
        self.assertEqual(self.written(), before)

    def test_it_is_refused_with_the_request_for_the_gate_too(self):
        self.made().concluded()
        before = self.written()
        out = self.call(self.body["id"], self.grid(), "--request-gate")
        self.assertNotEqual(out.exit_code, 0)
        self.assertIn("auditpapers study submit", out.output)
        self.assertEqual(self.written(), before)
        self.assertEqual(self.approvals(), [])

    def test_the_judge_is_never_called(self):
        self.made().concluded()
        with mock.patch.object(conclusions, "challenge") as judge:
            self.call(self.body["id"], self.grid())
        judge.assert_not_called()


class AnotherExperiment(World):
    def other(self):
        project = store.ensure_project(self.db, "alpha", HUMAN)
        protocol = store.insert(self.db, "protocol", {
            "project_id": project, "name": "p", "version": "1", "sha256": "9" * 64, "signed": 1,
            "body_json": {}}, HUMAN)
        return store.insert(self.db, "experiment", {
            "project_id": project, "name": "pilot", "protocol_id": protocol}, HUMAN)

    def test_it_has_no_study(self):
        self.assertIsNone(conclusions.study_of(self.db, self.other()))

    def test_it_is_judged_as_before(self):
        experiment = self.other()
        with mock.patch.object(conclusions, "challenge", return_value=[]) as judge:
            out = self.call("alpha", experiment)
        self.assertEqual(out.exit_code, 0, out.output)
        judge.assert_called_once()
        self.assertEqual(judge.call_args.args[2], experiment)
