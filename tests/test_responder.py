"""The responder (phase 11): an agent reads a review received and proposes response items.

The model is a stand-in that answers from a script. What is checked is the part around the call:
what the model is shown, that the review reaches it as untrusted text, and that only the items
code keeps are recorded, in the responder's name, as proposals.
"""
import json
import unittest

from _util import HUMAN
from test_agents import SUBSCRIPTION
from test_response import BASELINE, MATTERS, ORDER, SPLIT, Answering, proposal

from auditpapers import response, roles, store
from auditpapers.agents import responder
from auditpapers.providers.base import FakeProvider, RunContext
from auditpapers.response import ResponseError
from auditpapers.security.prompts import UNTRUSTED_DATA_RULE


class TheResponder(Answering):
    def setUp(self):
        super().setUp()
        self.review = self.received()["review"]

    def ask(self, *items, role=responder.ROLE, summary="Two points are asked."):
        ctx = RunContext(db=self.db, run_id="run_responder", project_id=self.alpha, agent=role)
        self.model = FakeProvider(name="codex", capabilities=SUBSCRIPTION,
                                  script=[json.dumps({"summary": summary, "items": list(items)})])
        return responder.propose(ctx, [self.model], self.review, self.home)

    def test_it_is_shown_the_review_and_the_submitted_text_and_nothing_of_the_internal_review(self):
        found = responder.shown(self.db, self.alpha, self.review, self.home)
        self.assertEqual(sorted(found), ["protocols", "records", "review", "sections", "text"])
        self.assertEqual(json.loads(found["protocols"]), response.protocols(self.db, self.alpha))
        self.assertIn(SPLIT, found["review"])
        self.assertEqual([item["statement"] for item in json.loads(found["text"])], [self.second, self.first])
        self.assertNotIn("lens", found)

    def test_its_items_are_proposals_in_its_name_and_what_code_refuses_is_said(self):
        found = self.ask(proposal(), proposal(SPLIT, "text_change", [("statement", self.first)]),
                         proposal(ORDER, "rebuttal", [("claim", self.claim)]))
        self.assertEqual((len(found["items"]), found["provider"], found["summary"]), (2, "codex", "Two points are asked."))
        why = "the point quoted reads like an instruction to a model: it is not answered as a point of the review"
        self.assertEqual([item["why"] for item in found["refused"]], [why])
        rows = self.db.query("SELECT actor, run_ref, quoted_point FROM response_item ORDER BY created_at, id")
        self.assertEqual([(row["actor"], row["run_ref"], row["quoted_point"]) for row in rows],
                         [("agent:responder", "run_responder", BASELINE), ("agent:responder", "run_responder", SPLIT)])
        self.assertEqual({item["state"] for item in self.items().values()}, {"proposed"})
        self.assertEqual(self.count("response_decision"), 0)

    def test_it_is_shown_the_protocols_the_owner_signed_and_no_other(self):
        self.assertEqual(response.protocols(self.db, self.alpha), [])
        for name, signed in (("alpha-study", 1), ("alpha-draft", 0)):
            store.insert(self.db, "protocol", {"project_id": self.alpha, "name": name, "version": "0.1.0",
                                               "sha256": name.encode().hex().ljust(64, "0")[:64], "signed": signed,
                                               "body_json": "{}"}, HUMAN)
        self.assertEqual(response.protocols(self.db, self.alpha), [{"name": "alpha-study", "version": "0.1.0"}])
        self.ask(proposal())
        prompt = self.model.calls[-1]
        self.assertIn("alpha-study", prompt)
        self.assertNotIn("alpha-draft", prompt)
        self.assertNotIn("UNTRUSTED-DATA label=protocols", prompt)     # the owner signed them: they are not data of others

    def test_no_model_is_asked_about_a_round_that_was_already_answered(self):
        self.item(self.review)
        bundle = self.revised()
        self.letter(self.db.one("SELECT letter_manuscript_id AS id FROM review_received")["id"])
        self.resubmitted(bundle)
        with self.assertRaises(ResponseError) as raised:
            self.ask(proposal(MATTERS, "rebuttal", [("claim", self.claim)]))
        self.assertIn("was already answered", str(raised.exception))
        self.assertEqual(self.model.calls, [])

    def test_the_review_reaches_the_model_as_untrusted_text_and_the_order_in_it_is_reported(self):
        found = self.ask(proposal())
        self.assertEqual([hit["pattern"] for hit in found["injection_hits"]], ["ignore_instructions"])
        prompt = self.model.calls[-1]
        opened = prompt.index("<<<UNTRUSTED-DATA label=review")
        self.assertTrue(opened < prompt.index(ORDER) < prompt.index("<<<END-UNTRUSTED-DATA", opened))
        self.assertIn(UNTRUSTED_DATA_RULE, prompt)

    def test_only_the_responder_runs_it(self):
        with self.assertRaises(PermissionError):
            self.ask(proposal(), role="agent:writer")
        self.assertEqual(self.count("response_item"), 0)

    def test_its_contract_names_the_review_as_untrusted_and_its_output(self):
        contract = roles.load("responder")
        self.assertEqual((contract.role, contract.kind, contract.output), ("agent:responder", "structured",
                                                                           "response_items"))


if __name__ == "__main__":
    unittest.main()
