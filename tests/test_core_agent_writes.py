"""Agents never write evidence (core-G4): the kinds of artifact an agent may write.

The artifact table holds proposals (a plan, a review) and evidence (prediction tables, figures,
reports, logs, models, packages). The permission to write the table is per actor; the store also
checks the kind, so a planner, a programmer or a reviewer cannot write a prediction table that
the metrics tool would then read as the run's.
"""
import unittest

from _runs import a_run
from _util import HUMAN, agent, tool, world

from auditpapers import store
from auditpapers.provenance import PermissionDenied

EVIDENCE = ("predictions", "figure", "report", "log", "model", "dataset", "paper", "package")
PROPOSALS = {"agent:planner": "spec", "agent:programmer": "spec", "agent:reviewer": "review"}


class ArtifactKinds(unittest.TestCase):
    def setUp(self):
        self.db, self.alpha, _ = world()
        self.run = a_run(self.db, self.alpha)

    def artifact(self, kind, run=True):
        return {"project_id": self.alpha, "run_id": self.run if run else None, "kind": kind, "uri": f"{kind}.bin",
                "sha256": "a" * 64, "bytes": 1, "format": "bin"}

    def count(self):
        return self.db.one("SELECT COUNT(*) AS n FROM artifact")["n"]

    def test_an_agent_writes_no_artifact_that_is_evidence(self):
        before = self.count()
        for role in PROPOSALS:
            for kind in EVIDENCE:
                with self.subTest(role=role, kind=kind), self.assertRaises(PermissionDenied):
                    store.insert(self.db, "artifact", self.artifact(kind), agent(role))
        self.assertEqual(self.count(), before)

    def test_an_agent_writes_the_kind_it_proposes_and_no_other(self):
        for role, kind in PROPOSALS.items():
            with self.subTest(role=role):
                store.insert(self.db, "artifact", self.artifact(kind, run=False), agent(role))
                other = "review" if kind == "spec" else "spec"
                with self.assertRaises(PermissionDenied):
                    store.insert(self.db, "artifact", self.artifact(other, run=False), agent(role))
        for role in ("agent:writer", "agent:librarian"):
            with self.subTest(role=role), self.assertRaises(PermissionDenied):
                store.insert(self.db, "artifact", self.artifact("spec", run=False), agent(role))

    def test_tools_and_humans_write_every_kind(self):
        for kind in (*EVIDENCE, "spec", "review"):
            with self.subTest(kind=kind):
                store.insert(self.db, "artifact", self.artifact(kind), tool())
                store.insert(self.db, "artifact", self.artifact(kind, run=False), HUMAN)


if __name__ == "__main__":
    unittest.main()
