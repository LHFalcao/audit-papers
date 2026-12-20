"""Every table is guarded or listed as open, and the two dialects guard the same events (core-O3).

A new table without guards, or a guard written in one dialect only, fails here instead of
accumulating silently, as 13 unguarded tables once did. The PostgreSQL side is read from its
migration files: they cannot run here.
"""
import re
import unittest

from _util import world

from auditpapers.db import SQL_DIR

# Tables with no update or delete guard yet. A new table gets guards, or a line here saying why not.
OPEN = {
    "schema_migration": "kept by Database.migrate itself, outside the store",
    "project": "no code updates or deletes it; its status (active, paused, archived) is meant to change",
    "relation": "no code updates or deletes it; not guarded yet",
    "consolidation": "no code updates or deletes it; not guarded yet",
    "quarantine_item": "no code updates or deletes it; not guarded yet",
}
_EVENT = re.compile(r"\b(?:BEFORE|AFTER|INSTEAD OF)\s+(INSERT|UPDATE|DELETE)\b", re.IGNORECASE)
_PG = re.compile(r"CREATE\s+(?:OR\s+REPLACE\s+)?TRIGGER\s+(\w+)\s+(?:BEFORE|AFTER|INSTEAD\s+OF)\s+(.+?)\s+ON\s+(\w+)"
                 r"|DROP\s+TRIGGER\s+(?:IF\s+EXISTS\s+)?(\w+)", re.IGNORECASE | re.DOTALL)


def sqlite_events(db) -> dict[str, set[str]]:
    events = {row["name"]: set() for row in db.query(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'")}
    for row in db.query("SELECT tbl_name, sql FROM sqlite_master WHERE type = 'trigger'"):
        events[row["tbl_name"]].add(_EVENT.search(row["sql"]).group(1).upper())
    return events


def postgres_events(text: str) -> dict[str, set[str]]:
    triggers = {}
    for match in _PG.finditer(text):
        name, when, table, dropped = match.groups()
        if dropped:
            triggers.pop(dropped, None)
        else:
            parts = re.split(r"\s+OR\s+", when, flags=re.IGNORECASE)
            triggers[name] = (table, {part.split()[0].upper() for part in parts})
    events: dict[str, set[str]] = {}
    for table, kinds in triggers.values():
        events.setdefault(table, set()).update(kinds - {"TRUNCATE"})
    return events


def postgres_text() -> str:
    files = sorted((SQL_DIR / "core").glob("*.sql")) + sorted((SQL_DIR / "postgres").glob("*.sql"))
    return "\n".join(path.read_text(encoding="utf-8") for path in files)


def unguarded(events: dict[str, set[str]]) -> set[str]:
    return {table for table, kinds in events.items() if not {"UPDATE", "DELETE"} <= kinds}


class GuardMatrix(unittest.TestCase):
    def setUp(self):
        self.db, _, _ = world()

    def test_every_table_is_guarded_or_listed_as_open(self):
        self.assertEqual(unguarded(sqlite_events(self.db)), set(OPEN))

    def test_the_two_dialects_guard_the_same_events_on_each_table(self):
        lite, postgres = sqlite_events(self.db), postgres_events(postgres_text())
        for table in sorted(set(lite) | set(postgres)):
            with self.subTest(table=table):
                self.assertEqual(lite.get(table, set()), postgres.get(table, set()))

    def test_the_matrix_sees_a_missing_guard(self):
        name = self.db.one("SELECT name FROM sqlite_master WHERE type = 'trigger' AND tbl_name = 'audit_log' "
                           "AND sql LIKE '%BEFORE DELETE%'")["name"]
        self.db.execute(f"DROP TRIGGER {name}")
        self.assertEqual(unguarded(sqlite_events(self.db)), set(OPEN) | {"audit_log"})
        text = postgres_text()
        cut = re.sub(r"CREATE TRIGGER citation_check_level_four_is_a_judgment\b", "-- ", text)
        self.assertNotEqual(postgres_events(cut).get("citation_check"), postgres_events(text).get("citation_check"))
        self.assertIn("INSERT", postgres_events(text)["citation_check"])


if __name__ == "__main__":
    unittest.main()
