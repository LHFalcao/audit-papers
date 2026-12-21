"""One article is one project, whatever its protocols are called (ADR-061).

A protocol may say which article it belongs to (`article`, the id of the article's charter). Its
project is then the article's, and its own `id` stays its name: the keys of a study's runs, the
subject of its signature. A body that names no article lands in the project its `id` names, as before.
"""
import copy
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import _study
import yaml
from _util import ROOT
from click.testing import CliRunner
from test_charter import complete
from test_gridrun import Runner
from test_literature import REVIEW
from test_studydraft import parts

from auditpapers import design, flow, grid, manuscript, store, studydraft
from auditpapers.cli import main
from auditpapers.contracts import errors_for
from auditpapers.db import connect

EXAMPLES = {
    "protocol": ROOT / "protocols" / "dlinear-etth1-h96" / "protocol.yaml",
    "review_protocol": ROOT / "protocols" / "examples" / "literature-review" / "protocol.yaml",
    "study_protocol": ROOT / "protocols" / "examples" / "study" / "protocol.yaml",
    "study_request": ROOT / "protocols" / "examples" / "study" / "request.yaml",
}


class TheProjectOfABody(unittest.TestCase):
    def test_it_is_the_article_when_one_is_named_and_the_id_when_none_is(self):
        self.assertEqual(store.project_name({"id": "a-study", "article": "the-article"}), "the-article")
        self.assertEqual(store.project_name({"id": "a-study"}), "a-study")


class TheContracts(unittest.TestCase):
    def test_each_protocol_may_name_its_article_and_only_by_an_id(self):
        for contract, path in EXAMPLES.items():
            body = yaml.safe_load(path.read_text(encoding="utf-8"))
            self.assertEqual(errors_for(contract, body), [], contract)
            self.assertEqual(errors_for(contract, {**body, "article": "the-article"}), [], contract)
            for wrong in ("The Article", "", "a", 7):
                self.assertNotEqual(errors_for(contract, {**body, "article": wrong}), [], (contract, wrong))

    def test_a_charter_names_no_article_since_it_is_the_article(self):
        body = yaml.safe_load((ROOT / "protocols" / "examples" / "charter" / "charter.yaml").read_text(encoding="utf-8"))
        self.assertEqual(errors_for("charter", body), [])
        self.assertNotEqual(errors_for("charter", {**body, "article": "the-article"}), [])


class TwoStudiesOfOneArticle(Runner):
    def of_the_article(self, name, folder, **design_of):
        body = _study.body(**design_of)
        body |= {"id": name, "article": "the-article"}
        return body, _study.write(self.root / folder, body)

    def test_their_runs_are_in_one_project_and_each_study_sees_its_own(self):
        first, one = self.of_the_article("first-study", "one")
        second, two = self.of_the_article("second-study", "two")
        for directory in (one, two):
            found = self.run_grid(directory)
            self.assertEqual((found["completed"], found["failed"]), (10, 0))
        self.assertEqual([row["name"] for row in self.db.query("SELECT name FROM project")], ["the-article"])
        self.assertEqual(self.count("run"), 20)
        for body in (first, second):
            state = grid.state(self.db, body)
            self.assertEqual(state.counts, {"final": {"completed": 10}})
            # The runs of the other study are in the project and are not this one's: not counted against its
            # stopping rule, not listed as runs its plan does not have.
            self.assertEqual((state.attempted, state.unplanned), (10, []))
            self.assertEqual(sorted(row.key for row in state.runs), sorted(run.key for run in design.runs(body)))
        self.assertFalse({run.key for run in design.runs(first)} & {run.key for run in design.runs(second)})
        # Running one of them again makes nothing: its runs are found in the article's project.
        again = self.run_grid(one)
        self.assertEqual(again["made"], [])
        self.assertEqual(self.count("run"), 20)

    def test_the_stopping_rule_of_a_study_counts_its_own_runs(self):
        _, one = self.of_the_article("first-study", "one", max_runs=10)
        _, two = self.of_the_article("second-study", "two", max_runs=10)
        self.assertEqual(self.run_grid(one)["completed"], 10)
        found = self.run_grid(two)
        self.assertEqual((found["completed"], found["failed"]), (10, 0))
        self.assertEqual(self.count("run"), 20)

    def test_a_run_of_this_study_that_its_plan_no_longer_has_is_still_counted(self):
        body, one = self.of_the_article("first-study", "one")
        self.run_grid(one)
        fewer = copy.deepcopy(body)
        fewer["seeds"] = fewer["seeds"][:-1]
        state = grid.state(self.db, fewer)
        dropped = {run.key for run in design.runs(body)} - {run.key for run in design.runs(fewer)}
        self.assertTrue(dropped)
        self.assertEqual((state.attempted, sorted(state.unplanned)), (10, sorted(dropped)))

    def test_what_reads_the_protocol_of_a_project_finds_one_of_the_article_s(self):
        # Two places ask for "the protocol of the project": the agents' flow (is this a study's?) and the
        # manuscript's request to the owner (which protocol hash it carries). With two, the newest answers.
        _, one = self.of_the_article("first-study", "one")
        _, two = self.of_the_article("second-study", "two")
        self.run_grid(one)
        self.run_grid(two)
        project_id = self.db.one("SELECT id FROM project WHERE name = 'the-article'")["id"]
        rows = self.db.query("SELECT name, sha256, signed FROM protocol WHERE project_id = ? ORDER BY created_at, id",
                             (project_id,))
        self.assertEqual([row["name"] for row in rows], ["first-study", "second-study"])
        self.assertTrue(flow.is_study(self.db, project_id))
        signed = [row["sha256"] for row in rows if row["signed"]]
        self.assertEqual(manuscript._protocol_of(self.db, project_id), signed[-1] if signed else "unsigned")

    def test_a_study_that_names_no_article_keeps_the_project_of_its_id(self):
        self.study()
        self.run_grid()
        self.assertEqual([row["name"] for row in self.db.query("SELECT name FROM project")], ["small-study"])


class Signed(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="auditpapers-test-")
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.home = self.root / "home"
        patch = mock.patch.dict(os.environ, {"AUDITPAPERS_HOME": str(self.home)})
        patch.start()
        self.addCleanup(patch.stop)
        os.environ.pop("AUDITPAPERS_DB_URL", None)

    def rows(self, sql):
        db = connect(f"sqlite:///{(self.home / 'auditpapers.sqlite').as_posix()}")
        try:
            return [tuple(row.values()) for row in db.query(sql)]
        finally:
            db.close()

    def test_a_review_and_a_study_of_one_article_are_signed_in_its_project_under_their_own_names(self):
        review = self.root / "review"
        review.mkdir()
        (review / "protocol.yaml").write_text(yaml.safe_dump({**REVIEW, "article": "the-article"}), encoding="utf-8")
        body = _study.body()
        body |= {"id": "the-study", "article": "the-article"}
        study = _study.write(self.root / "study", body)
        signed_charter = self.root / "charter"
        signed_charter.mkdir()
        (signed_charter / "charter.yaml").write_text(yaml.safe_dump(complete(id="the-article")), encoding="utf-8")
        for words in (["charter", "sign", "--dir", str(signed_charter), "--yes"],     # the charter comes first
                      ["literature", "sign", "--dir", str(review), "--yes"], ["study", "sign", str(study), "--yes"]):
            done = CliRunner().invoke(main, words)
            self.assertEqual(done.exit_code, 0, done.output)
        self.assertEqual(self.rows("SELECT name FROM project"), [("the-article",)])
        self.assertEqual(sorted(self.rows("SELECT p.name, d.subject_type, d.subject_id FROM decision d "
                                          "JOIN project p ON p.id = d.project_id")),
                         sorted([("the-article", "charter", "the-article"), ("the-article", "protocol", REVIEW["id"]),
                                 ("the-article", "protocol", "the-study")]))


class ADraftedStudy(unittest.TestCase):
    def test_the_article_the_request_names_is_the_draft_s(self):
        request, proposal = parts()
        draft, problems = studydraft.assemble({**request, "article": "the-article"}, proposal)
        self.assertEqual(problems, [])
        self.assertEqual(draft["article"], "the-article")
        self.assertEqual(draft["id"], request["id"])
        plain, problems = studydraft.assemble(copy.deepcopy(request), proposal)
        self.assertEqual(problems, [])
        self.assertNotIn("article", plain)
