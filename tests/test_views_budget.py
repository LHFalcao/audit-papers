"""Applying budget.yaml: checked whole before anything is written, written whole or not at all.

cli-P5 (fields dropped, typo projects), cli-M2 (not atomic), walkthrough-G1 and cli-G1 (the
limit of active projects printed as applied and stored nowhere).
"""

import copy
import unittest
from pathlib import Path
from unittest import mock

import yaml
from _util import HUMAN, ROOT, agent, temp_home, world

from auditpapers import ledger
from auditpapers.provenance import Provenance

FILE = {"period": "month", "currency": "USD", "global": {"api": 16.0, "gpu": 0.0, "subscription": None},
        "per_project": {"alpha": {"api": 2.0, "gpu": 0.0}}, "active_projects_limit": 2,
        "decided_by": "human:owner"}


class Applying(unittest.TestCase):
    def setUp(self):
        self.db, self.alpha, self.beta = world()
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "budget.yaml"

    def apply(self, payload, prov=HUMAN, **options):
        self.path.write_text(payload if isinstance(payload, str) else yaml.safe_dump(payload), encoding="utf-8")
        return ledger.load_budget_file(self.db, self.path, prov, **options)

    def changed(self, **changes):
        body = copy.deepcopy(FILE)
        body.update(changes)
        return body

    def nothing_written(self):
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM budget")["n"], 0)
        self.assertEqual(ledger.active_projects(self.db), ["alpha", "beta"])

    def refused(self, payload, words, prov=HUMAN, **options):
        with self.assertRaisesRegex(ledger.BudgetFileError, words):
            self.apply(payload, prov, **options)
        self.nothing_written()

    def test_the_file_as_the_owner_writes_it_is_applied(self):
        applied = self.apply(FILE)
        self.assertEqual(applied["global"], {"api": 16.0, "gpu": 0.0})
        self.assertEqual(applied["per_project"], {"alpha": {"api": 2.0, "gpu": 0.0}})
        self.assertEqual(applied["created_projects"], [])
        self.assertEqual((ledger.limit(self.db, "api"), ledger.limit(self.db, "api", self.alpha)), (16.0, 2.0))

    def test_the_limit_of_active_projects_is_not_reported_as_applied(self):
        applied = self.apply(FILE)
        self.assertNotIn("active_projects_limit", applied)
        self.assertEqual(applied["not_applied"]["active_projects_limit"]["value"], 2)
        self.assertIn("stored nowhere", applied["not_applied"]["active_projects_limit"]["why"])

    def test_a_flat_fee_written_in_the_file_is_reported_as_not_applied(self):
        # views-R4: authorize never caps a subscription call, so a subscription ceiling of a
        # project is no more applied than the global one.
        applied = self.apply(self.changed(**{"global": {"api": 16.0, "gpu": 0.0, "subscription": 20.0}},
                                          per_project={"alpha": {"api": 2.0, "subscription": 5.0}}))
        self.assertEqual(applied["not_applied"]["global.subscription"]["value"], 20.0)
        self.assertEqual(applied["not_applied"]["per_project.alpha.subscription"]["value"], 5.0)
        self.assertIn("not a ceiling", applied["not_applied"]["per_project.alpha.subscription"]["why"])
        self.assertEqual(applied["per_project"], {"alpha": {"api": 2.0}})
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM budget WHERE billing = 'subscription'")["n"], 0)
        self.assertEqual(ledger.limit(self.db, "api", self.alpha), 2.0)

    def test_a_ceiling_in_another_currency_or_period_is_refused(self):
        self.refused(self.changed(currency="BRL", **{"global": {"api": 100}}), "US dollars")
        self.refused(self.changed(period="week"), "month")

    def test_the_ceilings_are_recorded_in_the_name_of_the_person_who_applies_them(self):
        # views-R3: whether a file whose decided_by names someone else is refused is the owner's
        # decision (proposal cli-P5). Until then it is applied, and the difference is said.
        rehearsal = Provenance("human:review-rehearsal", "cli")
        applied = self.apply(FILE, prov=rehearsal)
        self.assertEqual(applied["global"], {"api": 16.0, "gpu": 0.0})
        self.assertEqual({row["actor"] for row in self.db.query("SELECT actor FROM budget")}, {rehearsal.actor})
        said = applied["not_applied"]["decided_by"]
        self.assertEqual(said["value"], "human:owner")
        self.assertIn(rehearsal.actor, said["why"])
        for written in ("owner", 42):
            with self.subTest(decided_by=written):
                self.assertEqual(self.apply(self.changed(decided_by=written))["not_applied"]["decided_by"]["value"],
                                 written)
        for same in (FILE, self.changed(decided_by=None), {k: v for k, v in FILE.items() if k != "decided_by"}):
            with self.subTest(decided_by=same.get("decided_by")):
                self.assertNotIn("decided_by", self.apply(same)["not_applied"])

    def test_a_write_that_fails_partway_applies_nothing(self):
        # views-R5: the file is applied in one transaction; checking it first is not enough when a
        # write fails after the first ceilings and a new project were written.
        real, calls = ledger.set_budget, []

        def failing(*args, **kwargs):
            calls.append(kwargs["scope"])
            if kwargs["scope"] == "project":
                raise RuntimeError("the database went away")
            return real(*args, **kwargs)

        with mock.patch.object(ledger, "set_budget", side_effect=failing), \
                self.assertRaisesRegex(RuntimeError, "went away"):
            self.apply(self.changed(per_project={"gamma": {"api": 1.0}}))
        self.assertEqual(calls, ["global", "global", "project"])        # the global ceilings were written
        self.nothing_written()
        self.assertIsNone(self.db.one("SELECT id FROM project WHERE name = 'gamma'"))

    def test_a_bad_entry_anywhere_applies_nothing(self):
        # cli-M2: the global ceilings and a new project were written before the bad entry failed.
        self.refused(self.changed(per_project={"gamma": {"API": 5}}), "per_project.gamma.API")
        self.assertIsNone(self.db.one("SELECT id FROM project WHERE name = 'gamma'"))
        for broken, words in ((self.changed(**{"global": {"api": -1}}), "global.api"),
                              (self.changed(**{"global": {"api": "16"}}), "global.api"),
                              (self.changed(**{"global": {"api": True}}), "global.api"),
                              (self.changed(**{"global": {"gpu": float("nan")}}), "global.gpu"),
                              (self.changed(**{"global": [16]}), "global"),
                              (self.changed(per_project={"alpha": 5}), "per_project.alpha"),
                              (self.changed(per_project={"alpha": {"cpu": 1}}), "per_project.alpha.cpu"),
                              (self.changed(per_project={"": {"api": 1}}), "per_project"),
                              (self.changed(active_projects_limit=0), "active_projects_limit"),
                              (self.changed(globl={"api": 1}), "globl")):
            with self.subTest(words=words):
                self.refused(broken, words)

    def test_only_a_human_applies_the_file(self):
        with self.assertRaises(PermissionError):
            self.apply({key: value for key, value in FILE.items() if key != "decided_by"},
                       prov=agent("agent:planner"))
        self.nothing_written()

    def test_a_file_that_is_not_a_mapping_is_refused_not_a_traceback(self):
        for text in ("", "16\n", "- api: 16\n"):
            with self.subTest(text=text):
                self.refused(text, "budget file")

    def test_a_project_name_that_is_not_a_project_is_said(self):
        applied = self.apply(self.changed(per_project={"alhpa": {"api": 2.0}}))
        self.assertEqual(applied["created_projects"], ["alhpa"])
        self.assertEqual(ledger.limit(self.db, "api", self.alpha), None)

    def test_a_project_name_that_is_not_a_project_can_be_refused(self):
        self.refused(self.changed(per_project={"alhpa": {"api": 2.0}}), "alhpa", known_projects_only=True)
        self.assertEqual(self.apply(FILE, known_projects_only=True)["per_project"], {"alpha": {"api": 2.0, "gpu": 0.0}})

    def test_the_repository_file_is_well_formed(self):
        applied = ledger.load_budget_file(self.db, ROOT / "budget.yaml", HUMAN)
        self.assertEqual(set(applied["global"]), {"api", "gpu"})
        self.assertEqual(ledger.budget_problems(yaml.safe_load((ROOT / "budget.yaml").read_text(encoding="utf-8"))),
                         [])
        self.assertEqual(set(applied["not_applied"]), {"active_projects_limit"})    # decided_by is HUMAN's


if __name__ == "__main__":
    unittest.main()
