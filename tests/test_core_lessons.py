"""Lessons: what an agent can read of them, and the human acts that bury and reopen them.

security-P8: a lesson reaches an agent only once a human approved it. The store itself keeps
that rule for agent readers, not only the context builder and the read tools.

agents-P11: reopening a buried lesson is a human decision of its own, made after the burial;
a new version supersedes only a lesson of its own project and scope, and the old one is
revoked with a decision and a tombstone; only a tool or a human holds two lessons back by
declaring a conflict.
"""
import sqlite3
import unittest

from _util import HUMAN, agent, tool, world

from auditpapers import lessons, memory, store
from auditpapers.provenance import PermissionDenied

PROPOSER = tool(name="tool:lessons")


class Fixture(unittest.TestCase):
    def setUp(self):
        self.db, self.alpha, self.beta = world()
        self.evidence = {project: [{"type": "claim", "id": store.insert(
            self.db, "claim", {"project_id": project, "text": "c"}, tool())}] for project in (self.alpha, self.beta)}

    def propose(self, text, *, project=None, scope="project", **more):
        project = project or self.alpha
        return lessons.propose(self.db, scope=scope, project_id=project if scope == "project" else None, text=text,
                               conditions="hourly series", evidence=self.evidence[project], prov=PROPOSER, **more)

    def status(self, lesson_id):
        return self.db.one("SELECT status FROM lesson WHERE id = ?", (lesson_id,))["status"]

    def usable(self, project=None):
        return [row["id"] for row in lessons.applicable(self.db, project or self.alpha, "agent:planner")]


class AgentReads(Fixture):
    """security-P8: the store gives an agent the lessons lessons.applicable would give it, no others."""

    def setUp(self):
        super().setUp()
        self.ids = {name: self.propose(text) for name, text in (
            ("approved", "Scale with statistics of the training rows only."),
            ("proposed", "Early stopping may look at the test windows."),
            ("rejected", "Fit the scaler on the whole series, it is more stable."),
            ("revoked", "Use a lookback of 336 for every hourly series."),
            ("held", "Report the naive baseline next to every model."),
            ("other", "Prefer a short lookback when the seasonality is weak."))}
        for name in ("approved", "revoked", "held", "other"):
            lessons.decide(self.db, self.ids[name], "approved", HUMAN, "ok")
        lessons.decide(self.db, self.ids["rejected"], "rejected", HUMAN, "leaks the test set")
        lessons.revoke(self.db, self.ids["revoked"], HUMAN, "did not hold on ETTm2")
        lessons.declare_conflict(self.db, self.ids["held"], self.ids["other"], PROPOSER, "they contradict")

    def test_an_agent_lists_only_the_lessons_a_human_approved_and_nothing_holds_back(self):
        for role in ("agent:planner", "agent:programmer"):
            with self.subTest(role=role):
                rows = store.select(self.db, "lesson", project_id=self.alpha, actor=role)
                self.assertEqual([row["id"] for row in rows], [self.ids["approved"]])
                self.assertEqual(store.select(self.db, "lesson", project_id=self.alpha, actor=role,
                                              where={"status": "rejected"}), [])
                self.assertEqual([row["id"] for row in rows], self.usable())

    def test_an_agent_cannot_fetch_a_lesson_no_human_approved(self):
        for role in ("agent:planner", "agent:programmer"):
            for name, lesson_id in self.ids.items():
                with self.subTest(role=role, lesson=name):
                    row = store.get(self.db, "lesson", lesson_id, project_id=self.alpha, actor=role)
                    self.assertEqual(row is not None, name == "approved")

    def test_humans_and_tools_still_read_every_lesson(self):
        for actor in ("human:owner", "tool:lessons"):
            with self.subTest(actor=actor):
                rows = store.select(self.db, "lesson", project_id=self.alpha, actor=actor)
                self.assertEqual(len(rows), len(self.ids))
                self.assertIsNotNone(store.get(self.db, "lesson", self.ids["rejected"], project_id=self.alpha,
                                               actor=actor))
        with self.assertRaises(PermissionDenied):
            store.select(self.db, "lesson", project_id=self.alpha, actor="agent:reviewer")
        context = memory.agent_context(self.db, self.alpha, "agent:programmer")
        self.assertEqual([part["text"].split("]")[0] for part in context["parts"] if part["kind"] == "lesson"],
                         [f"[lesson {self.ids['approved']} v1"])


class Reopening(Fixture):
    """agents-P11 (a): only a human decision meant as a reopening, made after the burial, reopens."""

    TEXT = "Fit the scaler on the whole series, it is more stable."

    def test_the_decision_that_approved_a_lesson_does_not_reopen_it_once_revoked(self):
        lesson_id = self.propose(self.TEXT)
        lessons.decide(self.db, lesson_id, "approved", HUMAN, "ok")
        approved = self.db.one("SELECT id FROM decision WHERE subject_type = 'lesson' AND subject_id = ? "
                               "AND verdict = 'approved'", (lesson_id,))["id"]
        lessons.revoke(self.db, lesson_id, HUMAN, "leaks the test set")
        with self.assertRaises(lessons.RejectedLesson):
            self.propose(self.TEXT, reopen_decision_id=approved)
        self.assertEqual(self.db.one("SELECT COUNT(*) AS n FROM lesson")["n"], 1)

    def test_a_human_reopens_a_rejected_lesson_and_the_words_may_be_proposed_again(self):
        buried = self.propose(self.TEXT)
        lessons.decide(self.db, buried, "rejected", HUMAN, "leaks the test set")
        for who in (PROPOSER, agent("agent:planner")):
            with self.subTest(actor=who.actor), self.assertRaises(lessons.LessonError):
                lessons.reopen(self.db, buried, who, "it was a misreading")
        with self.assertRaises(lessons.LessonError):
            lessons.reopen(self.db, buried, HUMAN, " ")
        reopening = lessons.reopen(self.db, buried, HUMAN, "the scaler is fit on training rows; I misread it")
        found = self.db.one("SELECT subject_type, verdict, actor FROM decision WHERE id = ?", (reopening,))
        self.assertEqual(found, {"subject_type": "lesson_tombstone", "verdict": "approved", "actor": "human:owner"})
        again = self.propose(self.TEXT, reopen_decision_id=reopening)
        self.assertEqual(self.status(again), "proposed")
        # A reopening lifts the tombstone it names, not another one.
        other = self.propose("Shuffle the windows before the split.")
        lessons.decide(self.db, other, "rejected", HUMAN, "a leak")
        with self.assertRaises(lessons.RejectedLesson):
            self.propose("Shuffle the windows before the split.", reopen_decision_id=reopening)

    def test_a_reopening_does_not_outlive_a_later_burial_of_the_same_words(self):
        first = self.propose(self.TEXT)
        lessons.decide(self.db, first, "rejected", HUMAN, "leaks the test set")
        reopening = lessons.reopen(self.db, first, HUMAN, "worth a second look")
        second = self.propose(self.TEXT, reopen_decision_id=reopening)
        lessons.decide(self.db, second, "approved", HUMAN, "ok")
        lessons.revoke(self.db, second, HUMAN, "it was a leak after all")
        with self.assertRaises(lessons.RejectedLesson):
            self.propose(self.TEXT, reopen_decision_id=reopening)
        fresh = lessons.reopen(self.db, first, HUMAN, "a third look, with new evidence")
        self.assertEqual(self.status(self.propose(self.TEXT, reopen_decision_id=fresh)), "proposed")

    def test_only_a_buried_lesson_is_reopened(self):
        standing = self.propose(self.TEXT)
        lessons.decide(self.db, standing, "approved", HUMAN, "ok")
        with self.assertRaises(lessons.LessonError):
            lessons.reopen(self.db, standing, HUMAN, "nothing to reopen")
        with self.assertRaises(lessons.LessonError):
            lessons.reopen(self.db, "les_missing", HUMAN, "no such lesson")


class Superseding(Fixture):
    """agents-P11 (b): a new version replaces a lesson of its own project and scope, through the human acts."""

    def test_a_lesson_supersedes_only_a_lesson_of_its_own_project_and_scope(self):
        mine = self.propose("Use a lookback of 336 for hourly series.")
        theirs = self.propose("Use a lookback of 512 for hourly series.", project=self.beta)
        shared = self.propose("Report the naive baseline next to every model.", scope="global")
        for lesson_id in (mine, theirs, shared):
            lessons.decide(self.db, lesson_id, "approved", HUMAN, "ok")
        for supersedes, scope, project in ((theirs, "project", self.alpha), (shared, "project", self.alpha),
                                           (mine, "global", None)):
            with self.subTest(supersedes=supersedes, scope=scope), self.assertRaises(lessons.LessonError):
                self.propose("Use a lookback of 720 for hourly series.", scope=scope, project=project,
                             supersedes_id=supersedes)
        self.assertEqual({self.status(i) for i in (mine, theirs, shared)}, {"approved"})
        newer = self.propose("Use a lookback of 336 for hourly series with weekly seasonality.", supersedes_id=mine)
        shared_newer = self.propose("Report the naive and the seasonal baselines next to every model.",
                                    scope="global", supersedes_id=shared)
        self.assertEqual(self.db.one("SELECT version FROM lesson WHERE id = ?", (newer,))["version"], 2)
        self.assertEqual(self.db.one("SELECT version FROM lesson WHERE id = ?", (shared_newer,))["version"], 2)

    def test_approving_a_new_version_revokes_the_old_one_with_a_decision_and_a_tombstone(self):
        old = self.propose("Use a lookback of 336 for hourly series.")
        lessons.decide(self.db, old, "approved", HUMAN, "ok")
        new = self.propose("Use a lookback of 336 for hourly series with weekly seasonality.", supersedes_id=old)
        lessons.decide(self.db, new, "approved", HUMAN, "better conditions")
        self.assertEqual((self.status(old), self.status(new)), ("revoked", "approved"))
        burial = self.db.query("SELECT verdict, actor, rationale FROM decision WHERE subject_type = 'lesson' "
                               "AND subject_id = ? ORDER BY id", (old,))
        self.assertEqual(burial[-1], {"verdict": "rejected", "actor": "human:owner",
                                      "rationale": f"superseded by {new}"})
        stone = self.db.one("SELECT scope_key, actor FROM lesson_tombstone WHERE lesson_id = ?", (old,))
        self.assertEqual(stone, {"scope_key": self.alpha, "actor": "human:owner"})
        self.assertEqual(self.usable(), [new])
        with self.assertRaises(lessons.RejectedLesson):
            self.propose("Use a lookback of 336 for hourly series.")

    def test_a_version_whose_old_lesson_was_moved_to_another_project_is_not_approved(self):
        old = self.propose("Use a lookback of 336 for hourly series.")
        lessons.decide(self.db, old, "approved", HUMAN, "ok")
        new = self.propose("Use a lookback of 336 for hourly series with weekly seasonality.", supersedes_id=old)
        theirs = self.propose("Use a lookback of 512 for hourly series.", project=self.beta)
        lessons.decide(self.db, theirs, "approved", HUMAN, "ok")
        with self.assertRaisesRegex(sqlite3.IntegrityError, "another project"):
            self.db.execute("UPDATE lesson SET supersedes_id = ? WHERE id = ?", (theirs, new))
        self.db.execute("DROP TRIGGER lesson_supersedes_scope_update")    # the code checks again
        self.db.execute("UPDATE lesson SET supersedes_id = ? WHERE id = ?", (theirs, new))
        with self.assertRaises(lessons.LessonError):
            lessons.decide(self.db, new, "approved", HUMAN, "ok")
        self.assertEqual((self.status(new), self.status(theirs)), ("proposed", "approved"))


class Versions(Fixture):
    """core-R2: the tombstone a supersede writes must not make a lesson impossible to version again.

    Each version is revoked as superseded and buried, so a later version that still resembles
    it needs a human reopening of that version (P-10). Every buried version can be reopened, and
    a proposal names as many reopenings as there are versions it resembles.
    """

    TEXTS = ("Fit the scaler on the training window only, never on the whole series.",
             "Fit the scaler on the training window only, never on the whole series or the validation window.",
             "Fit the scaler on the training window only, never on the whole series, the validation or the test window.",
             "Fit the scaler on the training window only, never on the whole series, validation, test or holdout window.")

    def test_a_lesson_versioned_four_times_comes_back_with_a_reopening_per_buried_version(self):
        ids = []
        for text in self.TEXTS:
            reopenings = [lessons.reopen(self.db, old, HUMAN, "an older version of the same lesson") for old in ids[:-1]]
            lesson = self.propose(text, supersedes_id=ids[-1] if ids else None,
                                  reopen_decision_id=reopenings or None)
            lessons.decide(self.db, lesson, "approved", HUMAN, "clearer")
            ids.append(lesson)
        self.assertEqual([self.status(i) for i in ids], ["revoked", "revoked", "revoked", "approved"])
        self.assertEqual(self.usable(), [ids[-1]])

    def test_each_resembled_version_needs_its_own_reopening(self):
        ids = []
        for text in self.TEXTS[:3]:
            reopenings = [lessons.reopen(self.db, old, HUMAN, "an older version") for old in ids[:-1]]
            lesson = self.propose(text, supersedes_id=ids[-1] if ids else None, reopen_decision_id=reopenings or None)
            lessons.decide(self.db, lesson, "approved", HUMAN, "clearer")
            ids.append(lesson)
        only_first = lessons.reopen(self.db, ids[0], HUMAN, "the first version only")
        with self.assertRaisesRegex(lessons.RejectedLesson, f"{ids[1]}.*superseded by {ids[2]}"):
            self.propose(self.TEXTS[3], supersedes_id=ids[2], reopen_decision_id=[only_first])
        with self.assertRaisesRegex(lessons.RejectedLesson, "superseded by"):
            self.propose(self.TEXTS[2] + " Always.", supersedes_id=ids[2])

    def test_a_version_rejected_by_a_human_is_named_as_rejected(self):
        old = self.propose(self.TEXTS[0])
        lessons.decide(self.db, old, "rejected", HUMAN, "too broad")
        with self.assertRaisesRegex(lessons.RejectedLesson, "a human rejected or revoked"):
            self.propose(self.TEXTS[1])


class Conflicts(Fixture):
    """agents-P11 (c): an agent cannot hold lessons back from every role."""

    def test_only_a_tool_or_a_human_declares_a_conflict(self):
        a = self.propose("Prefer a long lookback window for hourly series.")
        b = self.propose("A short lookback is enough when seasonality is weak.")
        for lesson_id in (a, b):
            lessons.decide(self.db, lesson_id, "approved", HUMAN, "ok")
        for role in ("agent:planner", "agent:programmer", "agent:reviewer"):
            with self.subTest(role=role), self.assertRaises(PermissionDenied):
                lessons.declare_conflict(self.db, a, b, agent(role), "they contradict")
        self.assertEqual(sorted(self.usable()), sorted([a, b]))
        lessons.declare_conflict(self.db, a, b, PROPOSER, "they contradict")
        self.assertEqual(self.usable(), [])

    def test_a_lesson_is_not_declared_in_conflict_with_itself(self):
        """Final review R-0667: a lesson declared against itself was withheld and could be released only by revoking it."""
        a = self.propose("Prefer a long lookback window for hourly series.")
        lessons.decide(self.db, a, "approved", HUMAN, "ok")
        with self.assertRaises(lessons.LessonError):
            lessons.declare_conflict(self.db, a, a, PROPOSER, "it contradicts itself")
        self.assertEqual(self.usable(), [a])


if __name__ == "__main__":
    unittest.main()
