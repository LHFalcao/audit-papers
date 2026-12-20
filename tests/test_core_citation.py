"""Level 4 of a citation is a judgment (literature-P9).

Whether the words of a passage support a claim is settled by a human, and a model may propose
it (literature.METHODS). `literature.check` refuses any other method at level 4; migration 014
refuses it in the database as well, so a tool with a bug cannot mark a citation verified with a
level-4 pass that nobody judged (P-27: such rules are enforced twice).
"""
import sqlite3
import unittest

from _util import HUMAN, agent, tool, world

from auditpapers import literature, store

RECORD = {"registry": "openalex", "title": "Are Transformers Effective for Time Series Forecasting?",
          "authors": ["Ailing Zeng", "Muxi Chen"], "year": 2023, "venue": "AAAI", "doi": "10.1609/aaai.v37i9.26317",
          "arxiv_id": "2205.13504v3", "openalex_id": "W4281557260", "abstract": "We question this line of research.",
          "license": "CC-BY-4.0", "open_access": True, "retrieved_at": "2026-12-03T00:00:00.000Z"}
TEXT = ("Are Transformers Effective for Time Series Forecasting?\n\n"
        "Surprisingly, our results show that LTSF-Linear outperforms existing complex\n"
        "Transformer-based models in all cases, and often by a large margin.\n")
QUOTE = "LTSF-Linear outperforms existing complex Transformer-based models in all cases"
CHECKER = tool(name="tool:citations")


class LevelFour(unittest.TestCase):
    def setUp(self):
        self.db, self.alpha, _ = world()
        paper = literature.register_paper(self.db, self.alpha, RECORD, tool(name="tool:openalex"))
        out = literature.add_document(self.db, project_id=self.alpha, paper_id=paper, text=TEXT,
                                      version="arxiv:2205.13504v3", extractor="pdftotext 24.02", access="open",
                                      prov=tool(name="tool:ingest"))
        self.claim = store.insert(self.db, "claim", {"project_id": self.alpha, "experiment_id": None,
                                                     "text": "LTSF-Linear beats Transformer baselines."},
                                  agent("agent:librarian"))
        self.link = literature.cite(self.db, project_id=self.alpha, claim_id=self.claim,
                                    passage_id=out["passage_ids"][1], quote=QUOTE, prov=CHECKER)

    def row(self, level, method, outcome="pass"):
        return {"project_id": self.alpha, "claim_passage_id": self.link, "level": level, "outcome": outcome,
                "method": method, "details_json": "{}"}

    def levels(self):
        return literature.citation_status(self.db, project_id=self.alpha, claim_id=self.claim)[0]["levels"]

    def test_the_database_refuses_a_level_four_pass_that_is_not_a_judgment(self):
        before = self.levels()
        for method in ("exact-substring", "registry-record", "version-match", "a-new-check"):
            for outcome in ("pass", "fail"):
                with (self.subTest(method=method, outcome=outcome),
                      self.assertRaisesRegex(sqlite3.IntegrityError, "level 4")):
                    store.insert(self.db, "citation_check", self.row(4, method, outcome), CHECKER)
        self.assertEqual(self.levels(), before)
        self.assertNotEqual(before[4], "pass")
        self.assertFalse(literature.citation_status(self.db, project_id=self.alpha, claim_id=self.claim)[0]["verified"])

    def test_the_two_judgments_and_the_other_levels_are_recorded_as_before(self):
        store.insert(self.db, "citation_check", self.row(4, "model-judgment"), CHECKER)
        self.assertEqual(self.levels()[4], "proposed")
        store.insert(self.db, "citation_check", self.row(3, "exact-substring"), CHECKER)
        store.insert(self.db, "citation_check", self.row(4, "human-judgment"), HUMAN)
        self.assertEqual(self.levels()[4], "pass")
        with self.assertRaises(sqlite3.IntegrityError):     # 005: a human judgment is a human's
            store.insert(self.db, "citation_check", self.row(4, "human-judgment"), CHECKER)


if __name__ == "__main__":
    unittest.main()
