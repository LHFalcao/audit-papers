"""What the judge of gate 4 asks of a claim follows from what its evidence agrees on.

Brought in from the review of 2026-12-14 (mut-today-P10, CO11): a claim whose evidence comes from two
horizons is not asked to name a horizon (C003), since the evidence does not agree on one
(`conclusions._known`). No test pinned it.
"""
import unittest

from test_conclusions_selfcontained import Judged
from test_conclusions_study import A, B, cell

TEXT = "Studied: the part removed in Ablated explains the MSE of 0.3781 on Series."


class WhatTheEvidenceAgreesOn(unittest.TestCase):
    def claim(self, world, keys):
        claim = world._add("claim", experiment_id=world.experiment, kind="mechanism", cell_id=A, text=TEXT)
        for key in keys:
            for metric in world.metrics[key]:
                world._add("claim_evidence", claim_id=claim, metric_id=metric, relation="supports")
        return claim

    def asked_for_a_horizon(self, world, claim):
        _, arguments = world.judged(claim)
        return [argument["text"] for argument in arguments if "(C003)" in argument["text"]]

    def test_a_horizon_the_evidence_does_not_agree_on_is_not_asked_for(self):
        world = Judged(cell(A) + cell(B))
        claim = self.claim(world, (("Studied", A, "final"), ("Studied", B, "final")))
        self.assertEqual(self.asked_for_a_horizon(world, claim), [])

    def test_a_horizon_the_evidence_agrees_on_is_asked_for(self):
        # The other half, so that the test above cannot pass because C003 is never said for this text.
        world = Judged(cell(A) + cell(B))
        claim = self.claim(world, (("Studied", A, "final"),))
        self.assertEqual(len(self.asked_for_a_horizon(world, claim)), 1)


if __name__ == "__main__":
    unittest.main()
