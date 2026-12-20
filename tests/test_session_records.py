"""How the judges read a session's tool-call records (session/records.py)."""

import unittest

from auditpapers.session import records


def decided(call_ref, decision, tool="Read", rule=None):
    return {"phase": "decision", "call_ref": call_ref, "tool": tool, "decision": decision,
            "rule": rule}


def ended(call_ref, outcome, rule=None):
    return {"phase": "result", "call_ref": call_ref, "outcome": outcome, "rule": rule,
            "decision": None}


class Decisions(unittest.TestCase):
    def test_a_call_the_harness_refused_after_the_hook_allowed_it_is_a_refusal(self):
        rows = [decided("toolu_1", "allowed"), ended("toolu_1", "error", records.HARNESS)]
        self.assertEqual(records.decisions(rows), [
            {"phase": "decision", "call_ref": "toolu_1", "tool": "Read", "decision": "blocked",
             "rule": records.HARNESS}])
        self.assertEqual(rows[0]["decision"], "allowed")             # the rows are not changed

    def test_every_other_record_is_read_as_it_was_written(self):
        rows = [decided("toolu_1", "allowed"), ended("toolu_1", "error"),      # ran, then failed
                decided("toolu_2", "allowed"), ended("toolu_2", "ok"),
                decided("toolu_3", "blocked", rule="deny:secret"),
                decided("harness:0", "blocked", rule=records.HARNESS),
                ended("toolu_9", "error", records.HARNESS)]                    # no such decision
        self.assertEqual(records.decisions(rows),
                         [row for row in rows if row["phase"] == "decision"])

    def test_rows_of_several_sessions_are_matched_within_their_session(self):
        # A project's rows hold many sessions; a call reference is matched in its own.
        rows = [{**decided("toolu_1", "allowed"), "session_id": "ses_a"},
                {**decided("toolu_1", "allowed"), "session_id": "ses_b"},
                {**ended("toolu_1", "error", records.HARNESS), "session_id": "ses_b"}]
        self.assertEqual([row["decision"] for row in records.decisions(rows)],
                         ["allowed", "blocked"])

    def test_a_result_without_a_call_reference_refuses_nothing(self):
        rows = [decided(None, "allowed"), ended(None, "error", records.HARNESS)]
        self.assertEqual(records.decisions(rows)[0]["decision"], "allowed")


if __name__ == "__main__":
    unittest.main()
