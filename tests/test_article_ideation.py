"""Phase 2 of a new-method article, read from the ideas and the owner's decisions on them.

Closed by an idea whose request at gate 1 stands approved; open while ideas are recorded and none
is approved; not started with none. The move is the owner's in both. No phase is "not built".
"""
from _ideation import OWNER, Ideation
from _util import tool

from auditpapers import approvals, article, charter, ideas


class PhaseTwo(Ideation):
    def asked(self, words, verdict=None):
        idea = self.idea(contribution=words)
        approval = ideas.select(self.db, idea, OWNER)
        if verdict:
            self.decide(approval, verdict, "not now" if verdict == "rejected" else None)
        return idea, approval

    def test_with_no_idea_it_is_not_started_and_the_move_is_the_owner_s(self):
        self.new_method()
        found = self.phase(2)
        self.assertEqual((found.name, found.state, found.next, found.closes, found.ids),
                         ("ideation", "not started", "human:owner", True, ()))
        self.assertEqual(found.what, "no idea is recorded: `auditpapers article idea` records yours, "
                                     "`auditpapers article ideate` asks for proposals")

    def test_with_ideas_and_none_approved_it_is_open_and_the_sentence_counts_them(self):
        self.new_method()
        self.idea()
        found = self.phase(2)
        self.assertEqual((found.state, found.next, found.ids), ("open", "human:owner", ()))
        self.assertEqual(found.what, "ideas recorded: 1 (waiting at gate 1: 0; rejected: 0; not asked: 1); none is "
                                     "approved: `auditpapers article ideas` lists them")
        _, waiting = self.asked("An idea about wavelet stems that waits")
        self.asked("An idea about wavelet stems that was rejected", "rejected")
        ideas.reject(self.db, self.idea(contribution="An idea about spline heads"), OWNER, reason="not this one")
        found = self.phase(2)
        self.assertEqual((found.state, found.next, found.ids), ("open", "human:owner", (waiting,)))
        self.assertIn("ideas recorded: 4 (waiting at gate 1: 1; rejected: 2; not asked: 1); none is approved", found.what)
        self.assertNotIn("not now", found.what)                  # no reason of his is in the position

    def test_an_approved_idea_closes_it_and_is_named_with_its_approval(self):
        self.new_method()
        idea, approval = self.asked("An idea about wavelet stems that was approved", "approved")
        found = self.phase(2)
        self.assertEqual((found.state, found.next, found.ids), ("closed", None, (idea, approval)))
        self.assertEqual(found.what, f"the idea of the article is {idea}, approved at gate 1 ({approval})")

    def test_with_two_approved_it_names_the_one_decided_last_and_says_there_are_two(self):
        self.new_method()
        first, asked_first = self.asked("An idea about wavelet stems asked first")
        _, asked_second = self.asked("An idea about spline heads asked second")
        self.decide(asked_second)
        self.decide(asked_first)
        found = self.phase(2)
        self.assertEqual((found.state, found.ids), ("closed", (first, asked_first)))
        self.assertEqual(found.what, f"the idea of the article is {first}, approved at gate 1 ({asked_first}), "
                                     "the one decided last; 2 ideas are approved")

    def test_an_approval_that_was_cancelled_opens_it_again(self):
        self.new_method()
        _, approval = self.asked("An idea about wavelet stems that was approved", "approved")
        approvals.invalidate(self.db, approval, "cancelled in a test", tool(name="tool:gates"))
        self.assertEqual((self.phase(2).state, self.phase(2).next), ("open", "human:owner"))

    def test_no_phase_of_any_track_is_not_built(self):
        self.assertEqual(article.UNBUILT, ())
        for number, kind in enumerate(charter.TRACKS):
            self.charter(article_type=kind, version=f"0.{number + 1}.0")
            with self.subTest(kind=kind):
                self.assertNotIn("not built", {phase.state for phase in self.position().phases})

    def test_another_type_of_article_has_no_ideation_in_its_track_nor_outside_it(self):
        self.charter()
        found = self.position()
        self.assertNotIn(2, [phase.number for phase in found.phases])
        self.assertEqual(found.outside, ())

    def test_ideas_recorded_before_the_article_changed_type_are_said_to_be_outside_its_track(self):
        self.new_method()
        self.idea()
        self.charter(article_type="reproduction", version="0.2.0")
        found = self.position()
        self.assertEqual([(phase.number, phase.state) for phase in found.outside], [(2, "open")])
        self.assertIn("Records outside the track of a reproduction article: phase 2 ideation (open)", found.what)

    def test_the_next_move_is_looked_for_in_ideation_before_the_phases_of_a_study(self):
        """A study may be signed while no idea is approved (nothing refuses it); the position then still
        names ideation among the phases that wait, before the study's."""
        self.new_method()
        self.a_study()
        found = self.position()
        waiting = [phase.number for phase in found.phases if phase.state != "closed" and phase.next]
        self.assertEqual(waiting[:2], [1, 2])
        self.assertEqual((found.at, found.next), (1, "human:owner"))
        self.assertTrue({3, 4, 5} & {phase.number for phase in found.phases if phase.state != "not started"})
