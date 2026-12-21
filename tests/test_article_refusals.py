"""The charter is enforced at two points, in an article only (ADR-061).

  1. A phase outside the track of the article is refused: a study or a pilot protocol is not signed,
     a study is not run, and the agents' flow does not start, in an article of type survey.
  2. A protocol that names an article is not signed while that article has no charter in force, and no
     manuscript is opened in a project that protocols name as their article and that has none.

A project with no charter is not an article: nothing is refused in it. An earlier phase still open is
reported by `article status`, never refused.
"""
import importlib.util
import unittest

import _study
import yaml
from test_charter import complete
from test_cli_flow import WithHome
from test_cli_requests_late import TheFlowKeepsToAProjectOfItsOwn
from test_gridrun import Runner
from test_literature import REVIEW

from auditpapers import charter, gridrun, manuscript, protocol, signing, store
from auditpapers.cli import main
from auditpapers.provenance import Provenance

OWNER = Provenance("human:owner", "tests")
NAME = complete()["id"]


def sign_charter(db, root, **changes):
    folder = root / "charter"
    folder.mkdir(exist_ok=True)
    (folder / charter.FILE_NAME).write_text(yaml.safe_dump(complete(**changes)), encoding="utf-8")
    return signing.sign(db, folder, OWNER, shown_sha256=charter.load(folder).sha256, contract="charter")


class InAnArticle(Runner):
    def a_study(self, article=NAME):
        body = _study.body()
        body |= {"id": "the-study"} | ({"article": article} if article else {})
        return _study.write(self.root / "the-study", body)

    def a_review(self, article=NAME):
        folder = self.root / "review"
        folder.mkdir(exist_ok=True)
        (folder / "protocol.yaml").write_text(yaml.safe_dump({**REVIEW, "article": article}), encoding="utf-8")
        return folder

    def sign(self, folder, contract):
        shown = protocol.load(folder, contract)
        return signing.sign(self.db, folder, OWNER, shown_sha256=shown.sha256, contract=contract)

    def nothing_signed(self, folder):
        self.assertFalse((folder / protocol.LOCK_NAME).exists())
        self.assertEqual(self.count("decision", "subject_type = 'protocol'"), 0)


class APhaseOutsideTheTrack(InAnArticle):
    def test_a_survey_signs_no_study(self):
        sign_charter(self.db, self.root, article_type="survey")
        folder = self.a_study()
        with self.assertRaises(signing.SigningError) as refused:
            self.sign(folder, "study_protocol")
        said = str(refused.exception)
        for part in (NAME, "survey", "phase 3 study design", "not in its track", "0 charter, 1 literature, 7 conclusions"):
            self.assertIn(part, said)
        self.nothing_signed(folder)

    def test_a_survey_runs_no_study(self):
        sign_charter(self.db, self.root, article_type="survey")
        with self.assertRaisesRegex(gridrun.GridError, "phase 5 execution is not in its track"):
            self.run_grid(self.a_study())
        self.assertEqual(self.count("run"), 0)
        self.assertEqual(self.count("protocol"), 0)

    def test_a_survey_signs_its_review(self):
        sign_charter(self.db, self.root, article_type="survey")
        self.assertFalse(self.sign(self.a_review(), "review_protocol")["already"])

    def test_a_reproduction_signs_and_runs_its_study(self):
        sign_charter(self.db, self.root)
        folder = self.a_study()
        self.assertFalse(self.sign(folder, "study_protocol")["already"])
        self.assertEqual(self.run_grid(folder, limit=1)["completed"], 1)

    def test_the_charter_in_force_is_the_one_that_counts(self):
        sign_charter(self.db, self.root, article_type="survey")
        sign_charter(self.db, self.root, article_type="reproduction", version="0.2.0")
        self.assertFalse(self.sign(self.a_study(), "study_protocol")["already"])


class NoCharterInForce(InAnArticle):
    def test_a_protocol_that_names_an_article_with_no_charter_is_not_signed(self):
        for folder, contract in ((self.a_review("nobody-signed"), "review_protocol"),
                                 (self.a_study("nobody-signed"), "study_protocol")):
            with self.assertRaisesRegex(signing.SigningError, "'nobody-signed', which has no signed charter"):
                self.sign(folder, contract)
            self.nothing_signed(folder)
        self.assertEqual(self.count("project"), 0)

    def test_it_is_signed_once_the_charter_is(self):
        folder = self.a_review()
        with self.assertRaises(signing.SigningError):
            self.sign(folder, "review_protocol")
        sign_charter(self.db, self.root)
        self.assertFalse(self.sign(folder, "review_protocol")["already"])

    def test_a_protocol_that_names_no_article_is_signed_as_before(self):
        self.assertFalse(self.sign(self.a_study(article=None), "study_protocol")["already"])

    def test_no_manuscript_is_opened_in_a_project_protocols_name_as_their_article_while_it_has_no_charter(self):
        self.run_grid(self.a_study(), limit=1)           # an unsigned run records the protocol and the project
        project_id = self.db.one("SELECT id FROM project WHERE name = ?", (NAME,))["id"]
        with self.assertRaisesRegex(manuscript.ManuscriptError, "has no signed charter"):
            manuscript.create(self.db, project_id, "main", OWNER)
        self.assertEqual(self.count("manuscript"), 0)
        sign_charter(self.db, self.root)
        manuscript.create(self.db, project_id, "main", OWNER)
        self.assertEqual(self.count("manuscript"), 1)

    def test_a_project_that_is_not_an_article_opens_a_manuscript_as_before(self):
        project_id = store.ensure_project(self.db, "a-pilot", OWNER)
        manuscript.create(self.db, project_id, "main", OWNER)
        self.assertEqual(self.count("manuscript"), 1)


class TheAgentsFlowInASurvey(WithHome):
    init = TheFlowKeepsToAProjectOfItsOwn.init
    run_flow = TheFlowKeepsToAProjectOfItsOwn.run_flow

    def setUp(self):
        super().setUp()
        sign_charter(self.db, self.home.parent, article_type="survey")

    def test_init_is_refused(self):
        done = self.init(NAME)
        self.assertEqual(done.exit_code, 1, done.output)
        self.assertIn("phase 3 study design is not in its track", done.output)
        self.assertIsNone(self.db.one("SELECT id FROM protocol"))

    @unittest.skipUnless(importlib.util.find_spec("langgraph"), "the orchestration extra is not installed")
    def test_run_is_refused_before_any_worker_is_called(self):
        done = self.run_flow(NAME)
        self.assertEqual(done.exit_code, 1, done.output)
        self.assertIn("phase 3 study design is not in its track", done.output)
        self.assertEqual(self.world.calls, [])

    def test_a_project_that_is_not_an_article_starts_a_flow_as_before(self):
        self.assertEqual(self.init("cell-agents").exit_code, 0)


class TheCommands(WithHome):
    def test_study_sign_and_study_run_say_the_refusal_in_one_line(self):
        sign_charter(self.db, self.home.parent, article_type="survey")
        body = _study.body()
        body |= {"id": "the-study", "article": NAME}
        folder = _study.write(self.home.parent / "the-study", body)
        for words in (["study", "sign", str(folder), "--yes"], ["study", "run", str(folder)]):
            done = self.runner.invoke(main, words)
            self.assertEqual(done.exit_code, 1, (words, done.output))
            self.assertIn("is not in its track", done.output)
            self.assertNotIn("Traceback", done.output)
