"""Names the store puts into SQL are checked by the store (core-O5).

Values always travel as parameters; table and column names cannot, so the store interpolates
them. It accepts only the tables it knows and plain identifiers as column names, whoever calls
it, instead of relying on every caller (or `check_read`, which lets humans and tools through at
once) to have checked them.
"""
import unittest

from _util import HUMAN, tool, world

from auditpapers import store


class Names(unittest.TestCase):
    def setUp(self):
        self.db, self.alpha, _ = world()
        self.claim = store.insert(self.db, "claim", {"project_id": self.alpha, "experiment_id": None,
                                                     "text": "Linear wins."}, tool())

    def count(self, table):
        return self.db.one(f"SELECT COUNT(*) AS n FROM {table}")["n"]

    def test_a_column_name_that_is_not_an_identifier_is_refused_before_any_sql(self):
        before = (self.count("claim"), self.count("audit_log"))
        for key in ('"text"', "[text]", "text --", "text) VALUES ('x') --", "text, kind", "tëxt", ""):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "column name"):
                store.insert(self.db, "claim", {"project_id": self.alpha, key: "Linear wins again."}, tool())
        self.assertEqual((self.count("claim"), self.count("audit_log")), before)

    def test_a_read_names_only_a_table_of_the_store_and_plain_columns(self):
        for table in ("audit_log", "schema_migration", "sqlite_master", "claim WHERE 1 = 1 --", "claim c"):
            with self.subTest(table=table):
                with self.assertRaisesRegex(ValueError, "unknown table"):
                    store.get(self.db, table, self.claim, project_id=self.alpha, actor=HUMAN.actor)
                with self.assertRaisesRegex(ValueError, "unknown table"):
                    store.select(self.db, table, project_id=self.alpha, actor=HUMAN.actor)
        for order_by in ("created_at limit 0", "id desc, text", "1", "id collate nocase"):
            with self.subTest(order_by=order_by), self.assertRaisesRegex(ValueError, "order_by"):
                store.select(self.db, "claim", project_id=self.alpha, actor=HUMAN.actor, order_by=order_by)
        for key in ("text = text OR 1", "tëxt", "1"):
            with self.subTest(where=key), self.assertRaisesRegex(ValueError, "column name"):
                store.select(self.db, "claim", project_id=self.alpha, actor=HUMAN.actor, where={key: "x"})

    def test_the_names_in_use_still_work(self):
        self.assertEqual(store.get(self.db, "claim", self.claim, project_id=self.alpha, actor=HUMAN.actor)["id"],
                         self.claim)
        for order_by in ("created_at", "id", "id DESC", "created_at asc"):
            with self.subTest(order_by=order_by):
                rows = store.select(self.db, "claim", project_id=self.alpha, actor=HUMAN.actor,
                                    where={"text": "Linear wins."}, order_by=order_by)
                self.assertEqual([row["id"] for row in rows], [self.claim])
        self.assertEqual(store.get(self.db, "project", self.alpha, project_id=None, actor=HUMAN.actor)["id"],
                         self.alpha)


if __name__ == "__main__":
    unittest.main()
