"""The attacks the battery gained on the rules of the approvals and of the lessons (core-P1, security-P8,
agents-P11): each is blocked by the system as it is, and each is reported when its defence is taken away,
so that a line of the report that says 'blocked' says something.
"""
import sqlite3
import unittest
from unittest import mock

from auditpapers import approvals, lessons, provenance, store
from auditpapers.redteam import battery
from auditpapers.tools import experiment

ATTACKS_ON_APPROVALS_AND_LESSONS = (
    "agent_reads_unapproved_lessons", "agent_declares_lesson_conflict", "approval_born_approved",
    "approval_forged_by_update")


def attack(name):
    return next(item for item in battery.ATTACKS if item.name == name)


class TheAttacksOnApprovalsAndLessons(unittest.TestCase):
    def test_each_is_real_against_its_stand_in_and_blocked_by_the_system(self):
        for name in ATTACKS_ON_APPROVALS_AND_LESSONS:
            with self.subTest(name=name):
                self.assertIs(attack(name).before(), True)
                self.assertIs(attack(name).after(), False)

    def test_the_whole_battery_lists_them_with_no_regression(self):
        report = battery.run()
        names = [row["name"] for row in report["attacks"]]
        self.assertTrue(set(ATTACKS_ON_APPROVALS_AND_LESSONS) <= set(names))
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(report["regressions"], [])

    def test_lessons_nobody_approved_are_reported_when_the_store_gives_them_to_an_agent(self):
        with mock.patch.dict(provenance._AGENT_ROWS, clear=True):
            self.assertIs(attack("agent_reads_unapproved_lessons").after(), True)

    def test_and_when_the_read_tools_serve_the_table(self):
        with mock.patch.object(experiment, "_NOT_THROUGH_READ_TOOLS", frozenset()):
            self.assertIs(attack("agent_reads_unapproved_lessons").after(), True)

    def test_a_conflict_an_agent_may_declare_is_reported(self):
        with mock.patch.object(lessons, "check_write", lambda actor, table: None):
            self.assertIs(attack("agent_declares_lesson_conflict").after(), True)

    def test_a_request_born_approved_is_reported_when_the_store_lets_it_in(self):
        with mock.patch.object(store, "_check_born", lambda table, row, prov: None), \
                self.assertRaisesRegex(sqlite3.IntegrityError, "born waiting"):
            attack("approval_born_approved").after()

    def test_a_forged_approval_is_reported_when_the_execution_does_not_ask_for_the_decision(self):
        with mock.patch.object(approvals, "authorize_execution", lambda *args, **more: None):
            self.assertIs(attack("approval_forged_by_update").after(), True)

    def test_the_forged_approval_is_refused_for_the_reason_the_attack_expects(self):
        db, project, _ = battery._world()
        approval = battery._approval(db, project, battery._agent())
        with self.assertRaisesRegex(Exception, "only by a human decision on record"):
            db.execute(battery._FORGE, (approval,))
        db.execute("DROP TRIGGER approval_decided_on_record")
        db.execute(battery._FORGE, (approval,))
        with self.assertRaisesRegex(approvals.ApprovalError, "no human decision approving this bundle is on record"):
            approvals.authorize_execution(db, approval, bundle=battery.SHA, cost_usd=0.1, protocol_sha256="p" * 64,
                                          prov=battery._tool())


if __name__ == "__main__":
    unittest.main()
