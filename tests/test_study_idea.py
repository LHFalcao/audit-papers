"""A study may name the idea of its article (G14): signed only while the owner's approval of it stands.

The field is optional in both contracts and changes nothing for a study that names no idea. The
idea is the owner's choice and the hypotheses stay his: no agent writes either.
"""
import copy

import _study
from _ideation import OWNER, Ideation
from _util import tool
from test_article_position import NAME

from auditpapers import (
    approvals,
    contracts,
    ideas,
    protocol,
    signing,
    store,
    studycheck,
    studydraft,
)

IDEA = "ide_0123456789abcdefghijkl"


class Naming(Ideation):
    def setUp(self):
        super().setUp()
        self.new_method()
        self.idea_id = self.idea()

    def a_study(self, idea=None, name="the-study", article=NAME):
        body = _study.body() | {"id": name}
        body |= {key: value for key, value in (("article", article), ("idea", idea)) if value}
        return _study.write(self.root / name, body)

    def sign(self, folder):
        shown = protocol.load(folder, "study_protocol")
        return signing.sign(self.db, folder, OWNER, shown_sha256=shown.sha256, contract="study_protocol")

    def approved(self):
        asked = ideas.select(self.db, self.idea_id, OWNER)
        self.decide(asked)
        return asked


class TheContracts(Naming):
    def test_both_contracts_take_the_id_of_an_idea_and_its_absence_and_nothing_else_there(self):
        body = _study.body() | {"article": NAME}
        request = {key: body[key] for key in contracts.schema("study_request")["required"] if key in body}
        for contract, given in (("study_protocol", body), ("study_request", request)):
            if contracts.errors_for(contract, given):
                continue                                   # the request built here is not complete: the protocol is
            with self.subTest(contract=contract):
                self.assertEqual(contracts.errors_for(contract, given | {"idea": IDEA}), [])
                for bad in ("the-first-idea", "ide_short", "clm_0123456789abcdefghijkl", 7):
                    self.assertTrue(contracts.errors_for(contract, given | {"idea": bad}), bad)
        for contract in ("study_protocol", "study_request"):
            found = contracts.schema(contract)
            self.assertEqual(found["properties"]["idea"]["pattern"], "^ide_[0-9a-z]{22}$")
            self.assertNotIn("idea", found["required"])
        self.assertNotIn("idea", contracts.schema("study_proposal")["properties"])   # the planner names none

    def test_a_study_that_names_no_idea_is_what_it_was(self):
        folder = self.a_study()
        loaded = protocol.load(folder, "study_protocol")
        self.assertNotIn("idea", loaded.body)
        self.assertIsNone(ideas.study_problem(self.db, loaded.body))
        self.assertFalse(self.sign(folder)["already"])

    def test_the_hypotheses_stay_the_owner_s_when_a_study_names_an_idea(self):
        body = _study.body() | {"article": NAME, "idea": IDEA}
        body = copy.deepcopy(body)
        body["hypotheses"][0]["source"] = "agent:ideator"
        self.assertTrue(contracts.errors_for("study_protocol", body))


class Signing(Naming):
    def refusal(self, folder):
        with self.assertRaises(signing.SigningError) as raised:
            self.sign(folder)
        self.assertFalse(protocol.load(folder, "study_protocol").signed)
        return str(raised.exception)

    def test_a_study_that_names_the_approved_idea_of_its_article_is_signed(self):
        self.approved()
        done = self.sign(self.a_study(self.idea_id))
        self.assertFalse(done["already"])
        self.assertEqual(done["project_id"], self.project_id)

    def test_an_idea_that_is_not_approved_is_not_signed_under_and_the_line_says_which(self):
        folder = self.a_study(self.idea_id)
        self.assertIn(f"the protocol cannot be signed: the idea {self.idea_id} was not sent to gate 1 "
                      "(`auditpapers article select-idea`)", self.refusal(folder))
        asked = ideas.select(self.db, self.idea_id, OWNER)
        self.assertIn(f"the idea {self.idea_id} waits at gate 1 ({asked})", self.refusal(folder))
        self.decide(asked, "rejected", "not now")
        said = self.refusal(folder)
        self.assertIn(f"the idea {self.idea_id} was rejected", said)
        self.assertNotIn("not now", said)                       # the reason is the owner's to read in `article ideas`
        plain = self.idea(contribution="Another idea of the owner about gates")
        ideas.reject(self.db, plain, OWNER, reason="not this one")
        self.assertIn(f"the idea {plain} was rejected", self.refusal(self.a_study(plain, name="the-second")))

    def test_an_idea_whose_approval_was_cancelled_is_not_signed_under(self):
        asked = self.approved()
        approvals.invalidate(self.db, asked, "cancelled in a test", tool(name="tool:gates"))
        self.assertIn(f"the idea {self.idea_id} had its approval cancelled ({asked})",
                      self.refusal(self.a_study(self.idea_id)))

    def test_an_idea_of_another_article_and_an_unknown_one_are_not_signed_under(self):
        self.approved()
        for name, idea in (("the-study", IDEA),):
            self.assertIn(f"{idea} is not an idea of the article '{NAME}'", self.refusal(self.a_study(idea, name=name)))
        other = store.ensure_project(self.db, "another-article", OWNER)
        self.assertEqual(ideas.study_problem(self.db, {"article": "another-article", "idea": self.idea_id}),
                         f"{self.idea_id} is not an idea of the article 'another-article'")
        self.assertEqual(ideas.study_problem(self.db, {"article": "no-such-article", "idea": self.idea_id}),
                         f"{self.idea_id} is not an idea of the article 'no-such-article'")
        self.assertTrue(other)

    def test_a_study_that_names_an_idea_and_no_article_is_not_signed(self):
        self.approved()
        said = self.refusal(self.a_study(self.idea_id, article=None))
        self.assertIn(f"the study names the idea {self.idea_id} and no article", said)

    def test_a_signed_study_stays_signed_when_the_approval_ends_later(self):
        asked = self.approved()
        folder = self.a_study(self.idea_id)
        self.sign(folder)
        approvals.invalidate(self.db, asked, "cancelled in a test", tool(name="tool:gates"))
        self.assertTrue(self.sign(folder)["already"])            # the signature recorded what was true then

    def test_the_design_checks_know_nothing_of_the_idea(self):
        folder = self.a_study(self.idea_id)
        self.assertEqual(studycheck.preflight(protocol.load(folder, "study_protocol").body, folder), [])


class ADraft(Naming):
    def test_the_idea_the_request_names_is_the_draft_s(self):
        from test_article_identity import parts
        request, proposal = parts()
        draft, problems = studydraft.assemble({**request, "article": NAME, "idea": self.idea_id}, proposal)
        self.assertEqual(problems, [])
        self.assertEqual((draft["article"], draft["idea"]), (NAME, self.idea_id))
        plain, _ = studydraft.assemble(copy.deepcopy(request), proposal)
        self.assertNotIn("idea", plain)
