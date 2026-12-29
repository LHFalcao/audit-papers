"""The closed lists a database guard holds are the lists the code holds, in both dialects.

A trigger that refuses a value outside a list (the profiles of a reading, the roles of a
section, the kinds of a binding, the moves of an approval) carries its own copy of that list,
once in sql/sqlite and once in sql/postgres, beside the constant the code checks first. The
three are written by hand. A list changed in one place only passes every other test on
SQLite, and on PostgreSQL the database refuses what the code allows.

Each list is found by one anchored pattern, never by every quoted word of the trigger (its
message has quoted words too). The SQLite side is the trigger text of a migrated database,
which is the text in force; the PostgreSQL side is read from its migration files in the order
`Database.migrate` applies them, the last definition of a name being the one in force: they
cannot run here.
"""
import re
import unittest

from _util import memory_db

from auditpapers import approvals, contracts, manuscript, manuscript_review
from auditpapers.db import SQL_DIR

_QUOTED = re.compile(r"'([^']*)'")
# One row per list: what it is, the SQLite trigger and the PostgreSQL trigger or function that
# hold it, the pattern whose one group is the list between its brackets, and the code's list
# (None where the code has no constant: the two dialects are then compared with each other).
_COMMENT = contracts.schema("review_comments")["properties"]["comments"]["items"]["properties"]
LISTS = (
    ("the profiles of a reading", "manuscript_review_profile", "manuscript_review_profile",
     r"NEW\.profile NOT IN \(([^)]*)\)", set(manuscript_review.PROFILES)),
    ("the severities of a comment", "review_comment_listed", "review_comment_listed",
     r"NEW\.severity NOT IN \(([^)]*)\)", set(_COMMENT["severity"]["enum"])),
    ("what a comment points at", "review_comment_listed", "review_comment_listed",
     r"NEW\.target_kind NOT IN \(([^)]*)\)", set(manuscript_review.TARGETS)),
    ("the answers to a comment", "comment_resolution_listed", "comment_resolution_listed",
     r"NEW\.resolution NOT IN \(([^)]*)\)", set(manuscript_review.RESOLUTIONS)),
    ("the roles of a section", "manuscript_section_role", "ap_manuscript_section_role",
     r"NEW\.role NOT IN \(([^)]*)\)", set(manuscript.ROLES)),
    ("the roles an agent writes in", "statement_by_an_agent", "ap_statement_by_an_agent",
     r"NEW\.section_id\), ''\) NOT IN \(([^)]*)\)", set(manuscript.WRITER_ROLES)),
    ("the fields of a test a binding prints", "binding_names_a_record", "ap_binding_names_a_record",
     r"COALESCE\(NEW\.field, ''\) IN \(([^)]*)\)", set(manuscript.FIELDS)),
    ("the tests a binding names", "binding_names_a_record", "ap_binding_names_a_record",
     r"\btest IN \(([^)]*)\)", set(manuscript.TESTS)),
    ("the kinds of a basis of an idea", "idea_basis_kind", "ap_idea_basis_insert",
     r"NEW\.kind NOT IN \(([^)]*)\)", None),
)
_BINDING = ("binding_names_a_record", "ap_binding_names_a_record")
_KIND = re.compile(r"NEW\.kind = '(\w+)'")
_MOVES = ("approval_state_machine", "approval_state_machine")
_MOVE = re.compile(r"OLD\.state = '(\w+)'\s+AND NEW\.state IN \(([^)]*)\)")


def listed(text: str, pattern: str) -> set[str]:
    """The quoted values of the one list a pattern finds; a pattern that finds none, or two, fails."""
    found = re.findall(pattern, text)
    if len(found) != 1:
        raise AssertionError(f"{pattern} is found {len(found)} time(s), not once, in:\n{text}")
    return set(_QUOTED.findall(found[0]))


def kinds(text: str) -> set[str]:
    """The kinds a binding guard has a case for."""
    found = set(_KIND.findall(text))
    if not found:
        raise AssertionError(f"no `NEW.kind = '...'` in:\n{text}")
    return found


def moves(text: str) -> dict[str, set[str]]:
    """The changes of state an approval guard lets through, by the state they leave."""
    found = {state: set(_QUOTED.findall(after)) for state, after in _MOVE.findall(text)}
    if not found:
        raise AssertionError(f"no `OLD.state = '...' AND NEW.state IN (...)` in:\n{text}")
    return found


def postgres_text() -> str:
    files = sorted((SQL_DIR / "core").glob("*.sql")) + sorted((SQL_DIR / "postgres").glob("*.sql"))
    return "\n".join(path.read_text(encoding="utf-8") for path in files)


def postgres_definition(text: str, name: str) -> str:
    """The last definition of a trigger (up to the function it calls) or of a function (its body)."""
    found = re.findall(rf"CREATE\s+(?:OR\s+REPLACE\s+)?(?:FUNCTION\s+{name}\(\).*?\$\$\s*LANGUAGE"
                       rf"|TRIGGER\s+{name}\b.*?EXECUTE\s+FUNCTION)", text, re.DOTALL)
    if not found:
        raise AssertionError(f"no trigger or function named {name} in the PostgreSQL migrations")
    return found[-1]


class GuardLists(unittest.TestCase):
    def setUp(self):
        self.db = memory_db()
        self.postgres = postgres_text()

    def sqlite(self, name: str) -> str:
        row = self.db.one("SELECT sql FROM sqlite_master WHERE type = 'trigger' AND name = ?", (name,))
        self.assertIsNotNone(row, f"no SQLite trigger named {name}")
        return row["sql"]

    def both(self, names: tuple[str, str]) -> tuple[str, str]:
        return self.sqlite(names[0]), postgres_definition(self.postgres, names[1])

    def test_a_list_in_a_guard_is_the_list_of_the_code_in_both_dialects(self):
        """Final review R-0218: a list changed in one dialect, or in the code alone, passed the suite."""
        for what, lite, postgres, pattern, in_code in LISTS:
            with self.subTest(what):
                in_sqlite, in_postgres = (listed(text, pattern) for text in self.both((lite, postgres)))
                self.assertEqual(in_sqlite, in_postgres)
                if in_code is not None:
                    self.assertEqual(in_sqlite, in_code)

    def test_a_binding_guard_has_a_case_for_each_kind_of_binding(self):
        """Final review R-0218: a kind of binding added to the code alone was refused by the database."""
        in_sqlite, in_postgres = map(kinds, self.both(_BINDING))
        self.assertEqual(in_sqlite, set(manuscript.KINDS))
        self.assertEqual(in_postgres, set(manuscript.KINDS))

    def test_an_approval_guard_lets_through_the_moves_the_code_makes(self):
        """Final review R-0218: a change of state allowed in one place only was not seen."""
        in_code = {state: after for state, after in approvals._TRANSITIONS.items() if after}
        in_sqlite, in_postgres = map(moves, self.both(_MOVES))
        self.assertEqual(in_sqlite, in_code)
        self.assertEqual(in_postgres, in_code)

    def test_a_changed_copy_is_seen_and_a_pattern_that_finds_nothing_fails(self):
        """Final review R-0218: the comparison is shown to see a copy that differs, and a later
        definition, instead of passing on a list it no longer finds."""
        profile = self.sqlite("manuscript_review_profile")
        pattern = r"NEW\.profile NOT IN \(([^)]*)\)"
        self.assertNotEqual(listed(profile.replace("'board',", ""), pattern), set(manuscript_review.PROFILES))
        with self.assertRaises(AssertionError):
            listed(profile.replace("NEW.profile", "NEW.reader"), pattern)
        # A later migration that defines the function again is the one read.
        later = self.postgres + ("\nCREATE OR REPLACE FUNCTION ap_binding_names_a_record() RETURNS trigger AS $$\n"
                                 "BEGIN IF NOT (NEW.kind = 'metric') THEN RAISE EXCEPTION 'x'; END IF; "
                                 "RETURN NEW; END;\n$$ LANGUAGE plpgsql;\n")
        self.assertEqual(kinds(postgres_definition(later, "ap_binding_names_a_record")), {"metric"})
        with self.assertRaises(AssertionError):
            postgres_definition(self.postgres, "ap_no_such_guard")
        self.assertNotEqual(moves(self.sqlite("approval_state_machine").replace("'failed', ", "")),
                            {state: after for state, after in approvals._TRANSITIONS.items() if after})


if __name__ == "__main__":
    unittest.main()
