"""The counts of a review are records (decisions G9 and G10).

`literature report` counts what the tables hold and writes one row per count, in a tool's name,
with the hash of the state they were counted from. Code counts; no model does. A count is current
while it belongs to the newest report of its review and nothing the report read has changed. The
papers, decisions and answers are made up.
"""

import sqlite3
import unittest
from unittest import mock

import yaml
from _util import HUMAN, agent, tool
from test_leads import RESOLVER, clients
from test_literature import REVIEW, World, record
from test_literature_gate import Review
from test_manuscript import raw_insert

from auditpapers import extractor, leads, store
from auditpapers import literature as lit
from auditpapers import literature_report as report
from auditpapers.provenance import PermissionDenied, Provenance

RELEASED = "We release the code at a public repository"


class Counted(Review):
    def counts(self):
        return dict(report.counts(self.db, self.a, self.pid))

    def searches(self):
        return [row["id"] for row in self.db.query("SELECT id FROM search_run ORDER BY id")]

    def answer(self, paper, value=None, prov=HUMAN):
        if value is None:
            return extractor.owner_answer(self.db, self.a, self.pid, paper, "code_released", prov=prov)
        return extractor.owner_answer(self.db, self.a, self.pid, paper, "code_released", prov=prov, value=value,
                                      passage=3, quote=RELEASED)

    def write(self, prov=HUMAN):
        return report.report(self.db, self.a, self.pid, prov)

    def rows(self):
        return self.db.query("SELECT * FROM review_count ORDER BY id")

    def unsigned(self):
        """A second version of the review, recorded and not signed."""
        (self.dir / "protocol.yaml").write_text(yaml.safe_dump(dict(REVIEW, version="0.2.0")), encoding="utf-8")
        return lit.register_protocol(self.db, self.a, self.proto(signed=False), HUMAN)


class TheCounts(Counted):
    def test_a_count_that_is_not_a_whole_number_is_refused_before_any_row(self):
        """Sweep S-148: PostgreSQL rounds a fraction on the way in, so the refusal is the code's."""
        for value in (2.5, 2.0, True, "3"):
            with self.subTest(value=value), \
                    mock.patch.object(report, "counts", return_value=[("included", value)]), \
                    self.assertRaisesRegex(report.ReportError, "not a whole number"):
                self.write()
        self.assertEqual(self.rows(), [])

    def test_what_each_search_returned_is_the_registry_s_number_with_the_records_kept_beside_it(self):
        self.search([record()], n_returned=40)                 # the same query again: one record of forty kept
        first, second = self.searches()
        found = self.counts()
        self.assertEqual((found[f"returned:{first}"], found[f"kept:{first}"]), (3, 3))
        self.assertEqual((found[f"returned:{second}"], found[f"kept:{second}"]), (40, 1))

    def test_a_paper_two_searches_found_is_one_paper(self):
        self.search([record()])
        self.assertEqual((self.counts()["papers"], self.counts()["from_leads"]), (3, 0))

    def test_decided_at_each_stage_and_an_unsure_is_not_decided(self):
        self.decide(self.zeng, "include")
        self.decide(self.nie, "unsure")
        found = self.counts()
        self.assertEqual((found["decided:title_abstract"], found["decided:full_text"]), (1, 0))
        self.decide(self.nie, "exclude")
        self.assertEqual(self.counts()["decided:title_abstract"], 2)

    def test_a_decision_past_the_stage_that_decided_is_not_counted(self):
        self.decide(self.zeng, "exclude")
        self.text(self.zeng)
        self.decide(self.zeng, "include", stage="full_text")         # not read: he excluded it by its abstract
        found = self.counts()
        self.assertEqual((found["decided:full_text"], found["included"], found["excluded:title_abstract:E1"]), (0, 0, 1))

    def test_excluded_under_each_criterion_at_each_stage_with_a_zero_for_one_never_used(self):
        self.everything_decided()
        self.text(self.lima)
        self.decide(self.lima, "exclude", stage="full_text", criterion="E2")
        found = self.counts()
        self.assertEqual({name: value for name, value in found.items() if name.startswith("excluded:")},
                         {"excluded:title_abstract:E1": 1, "excluded:title_abstract:E2": 0,
                          "excluded:full_text:E1": 0, "excluded:full_text:E2": 1})

    def test_not_retrieved_and_included_and_the_numbers_add_up(self):
        self.everything_decided()
        found = self.counts()
        self.assertEqual((found["papers"], found["not_retrieved"], found["included"]), (3, 1, 1))
        # found = decided by the abstract; those included there = decided on the text + never retrieved
        self.assertEqual(found["decided:title_abstract"], 3)
        self.assertEqual(found["decided:title_abstract"] - found["excluded:title_abstract:E1"],
                         found["decided:full_text"] + found["not_retrieved"])

    def test_a_proposal_of_an_agent_is_counted_nowhere(self):
        before = self.counts()
        self.decide(self.zeng, "include", prov=agent("agent:screener"))
        self.decide(self.nie, "exclude", prov=agent("agent:screener"))
        self.assertEqual(self.counts(), before)

    def test_the_names_come_in_a_fixed_order(self):
        (search,) = self.searches()
        self.assertEqual([name for name, _ in report.counts(self.db, self.a, self.pid)], [
            f"returned:{search}", f"kept:{search}", "papers", "from_leads", "decided:title_abstract",
            "excluded:title_abstract:E1", "excluded:title_abstract:E2", "decided:full_text", "excluded:full_text:E1",
            "excluded:full_text:E2", "not_retrieved", "included", "field:code_released:yes", "field:code_released:no",
            "field:code_released:not_reported", "field:code_released:no_answer"])

    def test_a_boolean_field_among_the_included_papers(self):
        self.everything_decided()

        def field():
            return [self.counts()[f"field:code_released:{name}"] for name in ("yes", "no", "not_reported", "no_answer")]

        self.assertEqual(field(), [0, 0, 0, 1])
        self.answer(self.zeng, True)
        self.assertEqual(field(), [1, 0, 0, 0])
        self.answer(self.zeng, False)                                  # his latest answer is the one counted
        self.assertEqual(field(), [0, 1, 0, 0])
        self.answer(self.zeng)
        self.assertEqual(field(), [0, 0, 1, 0])

    def test_a_proposal_of_the_extractor_is_no_answer_until_the_owner_confirms_it(self):
        self.everything_decided()
        passage = self.db.one("SELECT ps.id FROM passage ps JOIN document d ON d.id = ps.document_id "
                              "WHERE d.paper_id = ? AND ps.ordinal = 3", (self.zeng,))["id"]
        proposed = lit.extract(self.db, project_id=self.a, protocol_id=self.pid, paper_id=self.zeng,
                               field="code_released", value=True, passage_id=passage, quote=RELEASED,
                               prov=agent("agent:extractor"))
        self.assertEqual((self.counts()["field:code_released:yes"], self.counts()["field:code_released:no_answer"]),
                         (0, 1))
        extractor.confirm(self.db, self.a, self.pid, proposed, prov=HUMAN)
        self.assertEqual(self.counts()["field:code_released:yes"], 1)

    def test_an_answer_for_a_paper_that_is_not_included_is_not_counted(self):
        self.everything_decided()
        self.text(self.nie)
        self.answer(self.nie, True)                                    # he excluded Nie by its abstract
        self.assertEqual((self.counts()["field:code_released:yes"], self.counts()["field:code_released:no_answer"]),
                         (0, 1))

    def test_a_field_that_is_not_boolean_gives_no_count(self):
        self.assertFalse([name for name in self.counts() if name.startswith(("field:dataset", "field:mse"))])


class OneStage(Counted):
    STAGES = ("title_abstract",)

    def test_a_review_with_one_stage_has_no_count_of_the_full_text(self):
        self.decide(self.zeng, "include")
        found = self.counts()
        self.assertFalse([name for name in found if "full_text" in name])
        self.assertEqual((found["included"], found["not_retrieved"]), (1, 0))


class ByALead(World):
    def test_a_paper_that_came_by_a_lead_and_by_no_search(self):
        out = self.search([record(doi="10.5555/patch", arxiv_id="2211.14730v2", openalex_id="W2",
                                  title="A Time Series is Worth 64 Words", authors=["Yuqi Nie"], year=2022)])
        lead = leads.add(self.db, self.a, channel="owner", given="https://arxiv.org/abs/2205.13504", prov=HUMAN)
        leads.resolve(self.db, self.a, lead, clients=clients()[0], prov=tool(name=RESOLVER))
        found = dict(report.counts(self.db, self.a, out["protocol_id"]))
        self.assertEqual((found["papers"], found["from_leads"], found[f"kept:{out['search_run_id']}"]), (2, 1, 1))


class TheReport(Counted):
    def test_one_row_per_count_in_the_tool_s_name_with_one_report_and_one_state(self):
        self.everything_decided()
        out = self.write()
        rows = self.rows()
        self.assertTrue(out["written"])
        self.assertEqual([(row["name"], row["value"]) for row in rows], report.counts(self.db, self.a, self.pid))
        self.assertEqual([(item["id"], item["name"], item["value"]) for item in out["counts"]],
                         [(row["id"], row["name"], row["value"]) for row in rows])
        self.assertEqual({row["actor"] for row in rows}, {"tool:review-report"})
        self.assertEqual({row["report"] for row in rows}, {out["report"]})
        self.assertEqual({row["state_sha256"] for row in rows},
                         {out["state_sha256"], report.state_sha256(self.db, self.a, self.pid)})
        self.assertEqual({row["source"] for row in rows}, {f"review:{self.pid} asked by human:owner"})
        self.assertTrue(all(isinstance(row["value"], int) for row in rows))

    def test_only_a_person_orders_a_report(self):
        for prov in (agent("agent:librarian"), tool(name="tool:literature")):
            with self.assertRaises(report.ReportError) as raised:
                self.write(prov)
            self.assertIn("the owner orders a report", str(raised.exception))
        self.assertEqual(self.rows(), [])

    def test_a_version_that_is_not_signed_has_no_report(self):
        with self.assertRaises(report.ReportError) as raised:
            report.report(self.db, self.a, self.unsigned(), HUMAN)
        self.assertIn("is not signed", str(raised.exception))
        self.assertEqual(self.rows(), [])

    def test_no_one_writes_a_count_through_the_store_but_the_report_tool(self):
        row = {"project_id": self.a, "protocol_id": self.pid, "report": "rep_x", "name": "papers", "value": 3,
               "state_sha256": "a" * 64}
        with self.assertRaises(PermissionDenied):
            store.insert(self.db, "review_count", row, agent("agent:librarian"))
        for prov in (HUMAN, tool(name="tool:literature")):         # the store lets them; the table does not
            with self.assertRaises(sqlite3.IntegrityError):
                store.insert(self.db, "review_count", row, prov)
        self.assertEqual(self.rows(), [])
        store.insert(self.db, "review_count", row, Provenance(report.ACTOR, "tests", run_ref="run_test"))
        self.assertEqual(len(self.rows()), 1)

    def test_reporting_again_with_nothing_changed_writes_nothing_and_returns_the_same_report(self):
        first = self.write()
        again = self.write()
        self.assertEqual((again["written"], again["report"], again["counts"]), (False, first["report"], first["counts"]))
        self.assertEqual(len(self.rows()), len(first["counts"]))

    def test_after_a_decision_the_former_counts_are_not_current_before_and_after_a_new_report(self):
        first = {item["name"]: item["id"] for item in self.write()["counts"]}
        self.assertTrue(report.current(self.db, self.a, first["papers"]))
        self.assertIsNone(report.count_problem(self.db, self.a, first["papers"]))
        self.decide(self.zeng, "include")
        said = "the review changed since this count: run `literature report` again"
        self.assertFalse(report.current(self.db, self.a, first["papers"]))
        self.assertIn(said, report.count_problem(self.db, self.a, first["papers"]))
        second = {item["name"]: item["id"] for item in self.write()["counts"]}
        self.assertNotEqual(first["papers"], second["papers"])
        self.assertFalse(report.current(self.db, self.a, first["papers"]))
        self.assertEqual(report.count_problem(self.db, self.a, first["papers"]),         # of a former report
                         f"the count {first['papers']} (papers) is of a former report: the newest report holds it as "
                         f"{second['papers']}; say the statement again with that count")
        self.assertIsNone(report.count_problem(self.db, self.a, second["papers"]))
        self.assertEqual(report.newest(self.db, self.a, self.pid)["report"],
                         self.db.one("SELECT report FROM review_count WHERE id = ?", (second["papers"],))["report"])

    def test_a_count_of_another_project_or_an_unknown_one_is_no_count_of_this_project(self):
        count_id = self.write()["counts"][0]["id"]
        for project, wanted in ((self.b, count_id), (self.a, "rct_nothing")):
            self.assertIn("is not a count of this project", report.count_problem(self.db, project, wanted))
            self.assertFalse(report.current(self.db, project, wanted))

    def test_the_state_follows_each_thing_the_counts_read(self):
        def state():
            return report.state_sha256(self.db, self.a, self.pid)

        seen = [state()]

        def changed(what):
            seen.append(state())
            self.assertNotEqual(seen[-1], seen[-2], what)

        self.decide(self.zeng, "include")
        changed("a decision of his")
        self.text(self.zeng)
        changed("a text stored for a paper that waited for it")
        self.decide(self.zeng, "include", stage="full_text")
        changed("a decision on the full text")
        self.search([record()], n_returned=7)
        changed("a search")
        self.answer(self.zeng, True)
        changed("an answer of his for a boolean field")
        self.answer(self.zeng, True)
        changed("the same answer given again is another row of his")

    def test_the_state_follows_neither_a_proposal_nor_an_answer_for_another_kind_of_field(self):
        self.everything_decided()
        before = report.state_sha256(self.db, self.a, self.pid)
        self.decide(self.lima, "exclude", prov=agent("agent:screener"))
        passage = self.db.one("SELECT ps.id FROM passage ps JOIN document d ON d.id = ps.document_id "
                              "WHERE d.paper_id = ? AND ps.ordinal = 3", (self.zeng,))["id"]
        lit.extract(self.db, project_id=self.a, protocol_id=self.pid, paper_id=self.zeng, field="code_released",
                    value=True, passage_id=passage, quote=RELEASED, prov=agent("agent:extractor"))
        lit.extract(self.db, project_id=self.a, protocol_id=self.pid, paper_id=self.zeng, field="dataset", prov=HUMAN)
        self.assertEqual(report.state_sha256(self.db, self.a, self.pid), before)

    def test_what_a_count_is_in_words(self):
        self.everything_decided()
        ids = {item["name"]: item["id"] for item in self.write()["counts"]}
        (search,) = self.searches()
        said = {name: report.about(self.db, self.a, count_id) for name, count_id in ids.items()}
        name = "ltsf-linear-baselines"
        self.assertEqual(said["included"], f"the papers included in the review {name}")
        self.assertEqual(said["not_retrieved"], f"the papers of the review {name} included by title and abstract "
                                                "whose text was never retrieved")
        self.assertEqual(said["papers"], f"the distinct papers of the review {name}")
        self.assertEqual(said["from_leads"], f"the papers of the review {name} that no search of it found")
        self.assertEqual(said["decided:full_text"], f"the papers the owner included or excluded at full_text in the "
                                                    f"review {name}")
        self.assertEqual(said["excluded:title_abstract:E1"], f"the papers excluded under E1 at title_abstract in the "
                                                             f"review {name}")
        self.assertEqual(said[f"returned:{search}"], f"the records the openalex search {search} of the review {name} "
                                                     "returned")
        self.assertEqual(said[f"kept:{search}"], f"the records of the openalex search {search} of the review {name} "
                                                 "kept as papers")
        self.assertEqual(said["field:code_released:not_reported"], f"the included papers of the review {name} that do "
                                                                   "not report code_released, by the owner's answer")
        self.assertEqual(said["field:code_released:no_answer"], f"the included papers of the review {name} with no "
                                                                "answer of the owner for code_released")
        self.assertEqual(said["field:code_released:yes"], f"the included papers of the review {name} where "
                                                          "code_released is yes, by the owner's answer")


class TheDatabase(Counted):
    def row(self, **changes):
        base = {"id": f"rct_{len(self.rows()):03d}x", "project_id": self.a, "protocol_id": self.pid, "report": "rep_1",
                "name": "papers", "value": 3, "state_sha256": "a" * 64, "actor": "tool:review-report",
                "source": "tests", "run_ref": None, "created_at": "2026-12-22T00:00:00.000Z"}
        return {**base, **changes}

    def refused(self, said, **changes):
        with self.assertRaises(sqlite3.IntegrityError) as raised:
            raw_insert(self.db, "review_count", self.row(**changes))
        self.assertIn(said, str(raised.exception))

    def test_a_count_cannot_be_changed_or_removed(self):
        raw_insert(self.db, "review_count", self.row())
        for sql in ("UPDATE review_count SET value = 4", "DELETE FROM review_count"):
            with self.assertRaises(sqlite3.IntegrityError) as raised:
                self.db.execute(sql)
            self.assertIn("review_count is append-only", str(raised.exception))
        self.assertEqual([row["value"] for row in self.rows()], [3])

    def test_each_rule_of_the_table_is_kept_by_the_database(self):
        raw_insert(self.db, "review_count", self.row())
        self.refused("CHECK constraint failed", name="other", actor="human:owner")
        self.refused("CHECK constraint failed", name="other", actor="tool:literature")
        self.refused("CHECK constraint failed", name="other", value=-1)
        self.refused("a count is a whole number", name="other", value=1.5)
        self.refused("a count is a whole number", name="other", value="three")
        self.refused("CHECK constraint failed", name="other", report="rep_9", state_sha256="a" * 63)
        self.refused("UNIQUE constraint failed", name="papers")                # the same name twice in a report
        self.refused("a count belongs to a signed version of a review of its project",      # a review of another project
                     name="other", report="rep_2", project_id=self.b)
        self.refused("the counts of one report belong to one review and were counted from one state",
                     name="other", state_sha256="b" * 64)
        self.assertEqual(len(self.rows()), 1)

    def test_a_count_belongs_to_a_signed_version_of_a_review(self):
        self.refused("a count belongs to a signed version of a review of its project", protocol_id=self.unsigned())

    def test_no_row_is_added_to_a_report_once_a_newer_one_exists(self):
        raw_insert(self.db, "review_count", self.row())
        raw_insert(self.db, "review_count", self.row(report="rep_2"))
        self.refused("a report is written once: a newer report of this review exists", name="other")   # to rep_1
        raw_insert(self.db, "review_count", self.row(report="rep_2", name="other"))
        self.assertEqual(len(self.rows()), 3)

    def test_the_two_dialects_have_the_same_guards_for_019_and_the_files_are_the_ones_named(self):
        from auditpapers.db import SQL_DIR
        names = {path.relative_to(SQL_DIR).as_posix() for path in SQL_DIR.rglob("019_*.sql")}
        self.assertEqual(names, {"core/019_review_product.sql", "sqlite/019_review_product_guards.sql",
                                 "postgres/019_review_product_guards.sql"})
        texts = {name.split("/")[0]: (SQL_DIR / name).read_text(encoding="utf-8") for name in names}
        for said in ("a count belongs to a signed version of a review of its project",
                     "the counts of one report belong to one review and were counted from one state",
                     "a report is written once: a newer report of this review exists",
                     "a citation, or a count of the newest report of its review"):
            self.assertEqual((texts["sqlite"].count(said), texts["postgres"].count(said)), (1, 1), said)
        self.assertIn("review_count_no_update", texts["sqlite"])
        self.assertIn("review_count_no_delete", texts["sqlite"])
        self.assertIn("BEFORE UPDATE OR DELETE ON review_count", texts["postgres"])
        self.assertIn("BEFORE TRUNCATE ON review_count", texts["postgres"])


if __name__ == "__main__":
    unittest.main()
