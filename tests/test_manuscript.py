"""The records of a manuscript (ADR-060): the outline, the statements and the bindings that tie a statement to evidence.

A section is drafted only under the outline the owner approved at gate 1. A statement that holds a
result macro or a citation is recorded only with a binding for each key, to a record of the same
project that may be bound now; a key means the same record in every current statement. A corrected
record marks the statements bound to it stale. The numbers are made up.
"""
import sqlite3
import unittest
from unittest import mock

from _runs import a_run
from _util import HUMAN, agent, tool, world
from test_literature import TEXT, record

from auditpapers import approvals, invalidation, manuscript, store
from auditpapers import literature as lit
from auditpapers.db import SQL_DIR
from auditpapers.provenance import PermissionDenied, Provenance, check_write

WRITER = agent("agent:writer")
OUTLINE = {
    "sections": [
        {"key": "introduction", "title": "Introduction", "role": "introduction", "says": "Why the question matters."},
        {"key": "methods", "title": "Methods", "role": "methods", "says": "The data, the models and the tests."},
        {"key": "results", "title": "Results", "role": "results", "says": "What the runs gave."},
        {"key": "discussion", "title": "Discussion", "role": "discussion", "says": "What it means."},
    ],
    "open": ["the research question, in the owner's words"],
}
QUOTE = "LTSF-Linear outperforms existing complex"


def a_metric(db, project, value=0.38, name="mse", **run):
    run_id = a_run(db, project, **run)
    artifact = store.insert(db, "artifact", {"project_id": project, "run_id": run_id, "kind": "predictions",
                                             "uri": f"{run_id}-{name}.parquet", "sha256": "a" * 64, "format": "parquet",
                                             "bytes": 1}, tool())
    return store.insert(db, "metric", {"project_id": project, "run_id": run_id, "predictions_artifact_id": artifact,
                                       "name": name, "value": value, "scale": "standardized", "n_obs": 10,
                                       "formula_ref": "metrics.mse", "formula_sha256": "b" * 64}, tool())


def a_test(db, project, test="hypothesis_test", result=None):
    result = {"p_value": 0.01, "adjusted_p_value": 0.03, "alpha": 0.05,
              "result": {"statistic": 2.5, "mean_difference": -0.01, "n": 50}} if result is None else result
    return store.insert(db, "analysis", {"project_id": project, "kind": "exploratory", "test": test,
                                         "design_json": {}, "result_json": result, "protocol_sha256": "9" * 64,
                                         "deviation": "made up for a test"}, tool())


def a_claim(db, project, assessment="supported", **more):
    return store.insert(db, "claim", {"project_id": project, "text": "A claim.", "assessment": assessment, **more},
                        tool())


def approve(db, approval_id):
    approvals.decide(db, approval_id, verdict="approved", prov=HUMAN, review_seconds=1.0)


class World(unittest.TestCase):
    def setUp(self):
        self.db, self.alpha, self.beta = world()
        self.addCleanup(self.db.close)
        self.paper = manuscript.create(self.db, self.alpha, "article", HUMAN)
        approve(self.db, manuscript.record_outline(self.db, self.alpha, self.paper, OUTLINE, HUMAN)["approval"])
        self.metric = a_metric(self.db, self.alpha)

    def state(self, text, bindings=(), prov=HUMAN, section="results", paper=None, **more):
        return manuscript.add_statement(self.db, self.alpha, paper or self.paper, section, text, list(bindings), prov,
                                        **more)

    def bound(self, key="m1", record=None, kind="metric", field=None):
        found = {"key": key, "kind": kind, "record": record or self.metric}
        return found if field is None else {**found, "field": field}

    def count(self, table):
        return self.db.one(f"SELECT COUNT(*) AS n FROM {table}")["n"]  # nosec B608

    def refused(self, said, text, bindings=(), **more):
        before = (self.count("statement"), self.count("binding"), self.count("dependency"))
        with self.assertRaises(manuscript.ManuscriptError) as raised:
            self.state(text, bindings, **more)
        self.assertIn(said, str(raised.exception))
        self.assertEqual((self.count("statement"), self.count("binding"), self.count("dependency")), before)

    def citation(self, judged_by="human", doi="10.1609/aaai.v37i9.26317", arxiv="2205.13504v3", quote=QUOTE):
        paper = lit.register_paper(self.db, self.alpha, record(doi=doi, arxiv_id=arxiv, openalex_id=None,
                                                               title=f"A paper {arxiv}"), tool(name="tool:openalex"))
        found = lit.add_document(self.db, project_id=self.alpha, paper_id=paper, text=TEXT, version=f"arxiv:{arxiv}",
                                 extractor="pdftotext 24.02", access="open", prov=tool(name="tool:ingest"))
        passage = next(row for row in (self.db.one("SELECT id, text FROM passage WHERE id = ?", (pid,))
                                       for pid in found["passage_ids"]) if quote in row["text"].replace("\n", " "))
        claim = store.insert(self.db, "claim", {"project_id": self.alpha, "text": "Linear models win."},
                             agent("agent:librarian"))
        link = lit.cite(self.db, project_id=self.alpha, claim_id=claim, passage_id=passage["id"], quote=quote,
                        prov=tool(name="tool:literature"))
        if judged_by == "human":
            lit.check(self.db, project_id=self.alpha, claim_passage_id=link, level=4, outcome="pass",
                      method="human-judgment", prov=HUMAN)
        elif judged_by == "model":
            lit.check(self.db, project_id=self.alpha, claim_passage_id=link, level=4, outcome="pass",
                      method="model-judgment", prov=tool(name="tool:challenger"))
        return link


class TheOutline(World):
    def test_nothing_is_drafted_before_the_owner_approves_an_outline(self):
        draft = manuscript.create(self.db, self.alpha, "draft", HUMAN)
        found = manuscript.record_outline(self.db, self.alpha, draft, OUTLINE, HUMAN)
        request = approvals.get(self.db, found["approval"])
        self.assertEqual((request["gate"], request["subject_type"], request["subject_id"], request["state"]),
                         (1, "manuscript_outline", found["outline"], "waiting"))
        self.assertEqual(found["new_sections"], ["introduction", "methods", "results", "discussion"])
        with self.assertRaises(manuscript.ManuscriptError) as raised:
            self.state("A sentence.", paper=draft)
        self.assertIn("approved outline", str(raised.exception))
        approve(self.db, found["approval"])
        self.state("A sentence.", paper=draft)

    def test_the_outline_approved_last_orders_the_sections(self):
        first = self.state("In the results.")["statement"]
        second = self.state("In the methods.", section="methods")["statement"]
        self.assertEqual([row["id"] for row in manuscript.statements(self.db, self.alpha, self.paper)], [second, first])
        moved = {"sections": [OUTLINE["sections"][2], OUTLINE["sections"][1]], "open": []}
        found = manuscript.record_outline(self.db, self.alpha, self.paper, moved, HUMAN)
        self.assertEqual(manuscript.outline(self.db, self.alpha, self.paper)["version"], 1)
        approve(self.db, found["approval"])
        current = manuscript.outline(self.db, self.alpha, self.paper)
        self.assertEqual((current["version"], [s["key"] for s in current["sections"]]), (2, ["results", "methods"]))
        self.assertEqual([row["id"] for row in manuscript.statements(self.db, self.alpha, self.paper)], [first, second])

    def test_a_statement_in_a_section_the_approved_outline_no_longer_has_keeps_the_build_from_running(self):
        kept = self.state("Discussed.", section="discussion")["statement"]
        approve(self.db, manuscript.record_outline(self.db, self.alpha, self.paper,
                                                   {"sections": OUTLINE["sections"][:3], "open": []},
                                                   HUMAN)["approval"])
        row = next(row for row in manuscript.statements(self.db, self.alpha, self.paper) if row["id"] == kept)
        self.assertFalse(row["in_outline"])
        self.assertTrue(any("no longer has the section 'discussion'" in problem
                            for problem in manuscript.problems(self.db, self.alpha, self.paper)))
        with self.assertRaises(manuscript.ManuscriptError):
            self.state("Another one.", section="discussion")

    def test_an_approval_counts_for_the_outline_it_was_given_for_only(self):
        draft = manuscript.create(self.db, self.alpha, "draft", HUMAN)
        found = manuscript.record_outline(self.db, self.alpha, draft, OUTLINE, HUMAN)
        approvals.decide(self.db, found["approval"], verdict="rejected", prov=HUMAN, review_seconds=1.0,
                         rationale="not yet")
        self.assertIsNone(manuscript.outline(self.db, self.alpha, draft))

    def test_a_section_keeps_its_role(self):
        changed = {"sections": [{**OUTLINE["sections"][0], "role": "results"}], "open": []}
        with self.assertRaises(manuscript.ManuscriptError) as raised:
            manuscript.record_outline(self.db, self.alpha, self.paper, changed, HUMAN)
        self.assertIn("its role stays", str(raised.exception))

    def test_what_an_outline_must_say(self):
        section = OUTLINE["sections"][0]
        for body, said in (
                ([], "a mapping"), ({"sections": [], "open": []}, "lists its sections"),
                ({"sections": [section], "open": [""]}, "'open'"),
                ({"sections": [section, section], "open": []}, "used twice"),
                ({"sections": [{**section, "key": "a key"}], "open": []}, "not a key"),
                ({"sections": [{**section, "key": "results\n"}], "open": []}, "not a key"),
                ({"sections": [{**section, "role": "appendix"}], "open": []}, "the role is one of"),
                ({"sections": [{**section, "says": " "}], "open": []}, "say what the section"),
                ({"sections": [{**section, "title": r"Results \res{m1}"}], "open": []}, "no result"),
                ({"sections": [{**section, "title": r"Results \input{x}"}], "open": []}, "\\input"),
                ({"sections": [{**section, "extra": 1}], "open": []}, "no field 'extra'"),
                ({**OUTLINE, "author": "x"}, "no field 'author'")):
            with self.subTest(body=body), self.assertRaises(manuscript.ManuscriptError) as raised:
                manuscript.record_outline(self.db, self.alpha, self.paper, body, HUMAN)
            self.assertIn(said, str(raised.exception))

    def test_unknown_fields_of_different_types_are_named_not_a_crash(self):
        """Final review R-0091: a YAML key that is a number beside one that is a word ended in TypeError."""
        section = OUTLINE["sections"][0]
        for body in ({**OUTLINE, 1: "x", "note": "y"}, {"sections": [{**section, 1: "x", "note": "y"}], "open": []}):
            with self.subTest(body=body), self.assertRaises(manuscript.ManuscriptError) as raised:
                manuscript.record_outline(self.db, self.alpha, self.paper, body, HUMAN)
            self.assertIn("no field '1'", str(raised.exception))
            self.assertIn("no field 'note'", str(raised.exception))

    def test_an_agent_opens_no_manuscript_and_writes_no_outline(self):
        with self.assertRaises(manuscript.ManuscriptError):
            manuscript.create(self.db, self.alpha, "mine", WRITER)
        with self.assertRaises(manuscript.ManuscriptError):
            manuscript.record_outline(self.db, self.alpha, self.paper, OUTLINE, WRITER)


class Recorded(World):
    def test_a_statement_with_its_binding_is_recorded_with_who_wrote_it(self):
        found = self.state(r"The model reaches \res{m1} on Series.", [self.bound()], prov=WRITER)
        row = self.db.one("SELECT text, actor, stale, position FROM statement WHERE id = ?", (found["statement"],))
        self.assertEqual((row["actor"], row["stale"], row["position"]), ("agent:writer", 0, 1))
        kept = self.db.one("SELECT key, kind, record_id, actor FROM binding WHERE statement_id = ?",
                           (found["statement"],))
        self.assertEqual((kept["key"], kept["kind"], kept["record_id"], kept["actor"]),
                         ("m1", "metric", self.metric, "tool:manuscript"))
        person = self.state(r"Again \res{m1}.", [self.bound()])
        self.assertEqual(self.db.one("SELECT actor FROM binding WHERE id = ?", (person["bindings"][0],))["actor"],
                         "human:owner")

    def test_a_statement_with_no_fact_in_it_needs_no_binding(self):
        self.assertEqual(self.state("The next section describes the data.")["bindings"], [])

    def test_statements_are_kept_in_the_order_they_were_added_in_each_section(self):
        first = self.state("First.")["statement"]
        second = self.state("Second.")["statement"]
        other = self.state("Elsewhere.", section="methods")["statement"]
        rows = manuscript.statements(self.db, self.alpha, self.paper)
        self.assertEqual([(row["id"], row["position"]) for row in rows], [(other, 1), (first, 1), (second, 2)])

    def test_a_key_of_a_current_statement_may_be_used_again_and_is_bound_again(self):
        self.state(r"It reaches \res{m1}.", [self.bound()])
        again = self.state(r"As said, \res{m1}.")
        self.assertEqual(manuscript.bindings(self.db, self.alpha, again["statement"])["m1"]["record"], self.metric)
        self.assertEqual(len(again["bindings"]), 1)

    def test_a_statement_may_be_bound_to_a_test_with_the_number_it_prints(self):
        test = a_test(self.db, self.alpha)
        found = self.state(r"The test gives \res{p1}.", [self.bound("p1", test, "analysis", "adjusted_p_value")])
        self.assertEqual(manuscript.bindings(self.db, self.alpha, found["statement"])["p1"]["field"],
                         "adjusted_p_value")

    def test_a_statement_may_rest_on_a_judged_claim_without_naming_it(self):
        claim = a_claim(self.db, self.alpha)
        found = self.state("The linear model does better than the baseline.", [self.bound("c1", claim, "claim")])
        self.assertEqual(manuscript.bindings(self.db, self.alpha, found["statement"])["c1"]["kind"], "claim")
        self.assertEqual(self.db.one("SELECT depends_on_type, depends_on_id FROM dependency WHERE dependent_id = ?",
                                     (found["statement"],)), {"depends_on_type": "claim", "depends_on_id": claim})

    def test_a_verified_citation_is_recorded_and_may_be_cited_again(self):
        link = self.citation()
        self.state(r"As shown before \citep[see][p.~3]{zeng2023}.", [self.bound("zeng2023", link, "citation")])
        again = self.state(r"Linear models do well \citep{zeng2023}.")
        self.assertEqual(manuscript.bindings(self.db, self.alpha, again["statement"])["zeng2023"]["record"], link)
        self.assertEqual(self.db.one("SELECT depends_on_type FROM dependency WHERE dependent_id = ?",
                                     (again["statement"],))["depends_on_type"], "claim_passage")


class Refused(World):
    def test_a_result_macro_with_no_binding(self):
        self.refused(r"\res{m1} has no binding", r"It reaches \res{m1}.")

    def test_a_citation_with_no_binding(self):
        self.refused(r"the citation 'smith2020' has no binding", r"As shown before \cite{smith2020}.")

    def test_a_binding_the_text_does_not_use(self):
        self.refused("'m2' is bound and not used in the text", r"It reaches \res{m1}.",
                     [self.bound(), self.bound("m2")])

    def test_a_record_that_does_not_exist_or_is_of_another_project(self):
        self.refused("is not a metric of this project", r"It reaches \res{m1}.", [self.bound(record="met_nothing")])
        other = a_metric(self.db, self.beta)
        self.refused("is not a metric of this project", r"It reaches \res{m1}.", [self.bound(record=other)])

    def test_a_metric_that_was_corrected(self):
        invalidation.correct_metric(self.db, self.alpha, self.metric, 0.40, "recomputed", tool())
        self.refused("is not current", r"It reaches \res{m1}.", [self.bound()])

    def test_the_test_metric_of_a_tuning_run(self):
        tuned = a_metric(self.db, self.alpha, plan_key="tune-" + "1" * 64)
        self.refused("of a tuning run", r"It reaches \res{m1}.", [self.bound(record=tuned)])

    def test_a_claim_that_is_stale_or_not_judged(self):
        for row, said in (({"assessment": "proposed"}, "was not judged"),
                          ({"assessment": "supported", "stale": 1, "stale_reason": "x"}, "is stale")):
            claim = a_claim(self.db, self.alpha, **row)
            self.refused(said, "It holds.", [self.bound("c1", claim, "claim")])

    def test_a_test_needs_the_number_it_prints_and_must_be_a_test_of_a_hypothesis(self):
        test = a_test(self.db, self.alpha)
        self.refused("name the field", r"It gives \res{p1}.", [self.bound("p1", test, "analysis")])
        self.refused("name the field", r"It gives \res{p1}.", [self.bound("p1", test, "analysis", "power")])
        failed = a_test(self.db, self.alpha, result={"p_value": None, "error": "no variance", "alpha": 0.05})
        self.refused("could not be computed", r"It gives \res{p1}.", [self.bound("p1", failed, "analysis", "p_value")])
        other = a_test(self.db, self.alpha, test="error_analysis")
        self.refused("not a recorded test of a hypothesis", r"It gives \res{p1}.",
                     [self.bound("p1", other, "analysis", "p_value")])
        self.refused("names no field", r"It reaches \res{m1}.", [self.bound(field="p_value")])

    def test_a_key_used_against_the_kind_of_its_record(self):
        claim = a_claim(self.db, self.alpha)
        self.refused("prints a number", r"See \res{c1}.", [self.bound("c1", claim, "claim")])
        self.refused("bound to a passage of a paper, not to a metric", r"As shown \cite{m1}.", [self.bound()])
        link = self.citation()
        self.refused("prints a number", r"It reaches \res{k1}.", [self.bound("k1", link, "citation")])

    def test_a_key_that_names_another_record_in_a_current_statement(self):
        self.state(r"It reaches \res{m1}.", [self.bound()])
        other = a_metric(self.db, self.alpha, name="mae")
        self.refused("'m1' names metric", r"And \res{m1}.", [self.bound(record=other)])

    def test_a_citation_that_is_not_verified_by_a_person(self):
        for judged_by in ("model", None):
            link = self.citation(judged_by=judged_by, arxiv=f"2205.1350{4 if judged_by else 5}v3",
                                 doi=f"10.1609/x.{judged_by}")
            self.refused("is not verified", r"As shown \cite{k1}.", [self.bound("k1", link, "citation")])

    def test_the_judgment_written_last_settles_a_citation_whatever_the_clock_of_its_provenance_says(self):
        # The literature and the synthesis read the rows in the order they were written (their ids).
        # A provenance made before another one and used after it carries an earlier `created_at`:
        # the manuscript reads the same order, or it would bind a citation the owner failed last.
        link = self.citation(judged_by=None)
        early = Provenance("human:owner", "tests")                          # made first, used last
        late = Provenance("human:owner", "tests", at="2999-01-01T00:00:00.000Z")
        lit.check(self.db, project_id=self.alpha, claim_passage_id=link, level=4, outcome="pass",
                  method="human-judgment", prov=late)
        lit.check(self.db, project_id=self.alpha, claim_passage_id=link, level=4, outcome="fail",
                  method="human-judgment", prov=early)
        rows = self.db.query("SELECT outcome, created_at FROM citation_check WHERE claim_passage_id = ? AND level = 4 "
                             "ORDER BY id", (link,))
        self.assertEqual([row["outcome"] for row in rows], ["pass", "fail"])
        self.assertGreater(rows[0]["created_at"], rows[1]["created_at"])
        claim = self.db.one("SELECT claim_id FROM claim_passage WHERE id = ?", (link,))["claim_id"]
        status = lit.citation_status(self.db, project_id=self.alpha, claim_id=claim)[0]
        self.assertEqual((status["levels"][4], status["verified"]), ("fail", False))
        self.assertFalse(manuscript.citation_verified(self.db, self.alpha, link))
        self.refused("is not verified", r"As shown \cite{k1}.", [self.bound("k1", link, "citation")])
        # And the other way round: the owner's last word passes it, for both readers.
        lit.check(self.db, project_id=self.alpha, claim_passage_id=link, level=4, outcome="pass",
                  method="human-judgment", prov=early)
        self.assertTrue(lit.citation_status(self.db, project_id=self.alpha, claim_id=claim)[0]["verified"])
        self.assertTrue(manuscript.citation_verified(self.db, self.alpha, link))

    def test_a_citation_key_names_one_paper_and_a_paper_has_one_key(self):
        first = self.citation()
        second = self.citation(doi="10.1609/other", arxiv="2301.00001v1")
        self.state(r"Shown \cite{a}.", [self.bound("a", first, "citation")])
        self.refused("names another paper", r"Also \cite{a}.", [self.bound("a", second, "citation")])
        self.refused("is cited as 'a'", r"Also \cite{b}.", [self.bound("b", first, "citation")])

    def test_a_kind_or_a_key_or_a_binding_that_is_not_one(self):
        self.refused("is not a kind of record", r"It reaches \res{m1}.", [self.bound(kind="rumour")])
        self.refused("a result is written", r"It reaches \res{m 1}.", [self.bound("m 1")])
        self.refused("is not a key a binding", "It holds.", [self.bound("m 1", kind="claim")])
        self.refused("'m1' is bound twice", r"It reaches \res{m1}.", [self.bound(), self.bound()])
        self.refused("a binding is a mapping", r"It reaches \res{m1}.", ["m1"])
        with self.assertRaises(manuscript.ManuscriptError):
            self.state(None)

    def test_text_the_build_would_refuse(self):
        for text, said in ((r"It reaches \res {m1}.", "a result is written"),
                           (r"As \textcite{smith2020} shows.", "not one of the citation commands"),
                           (r"See \footcite{smith2020}.", "not one of the citation commands"),
                           (r"\end{document} and more.", "\\end"),
                           (r"\aiuse{nothing}.", "\\aiuse"),
                           (r"\verb|0.384| by hand.", "\\verb"),
                           ("The error is 0.384 by hand.", "M001"),
                           ("A % comment.", "unescaped %"),
                           ("   ", "empty")):
            with self.subTest(text=text):
                self.refused(said, text)

    def test_a_section_the_outline_does_not_have_or_a_manuscript_of_another_project(self):
        self.refused("no section 'appendix'", "A sentence.", section="appendix")
        with self.assertRaises(manuscript.ManuscriptError):
            manuscript.add_statement(self.db, self.beta, self.paper, "results", "A sentence.", [], HUMAN)


class TheWriter(World):
    def test_the_writer_writes_in_the_methods_and_the_results_only(self):
        for section in ("methods", "results"):
            self.state("A sentence.", prov=WRITER, section=section)
        for section in ("introduction", "discussion"):
            with self.subTest(section=section):
                self.refused("is the owner's", "A sentence.", prov=WRITER, section=section)

    def test_the_writer_revises_and_withdraws_only_what_an_agent_wrote(self):
        mine = self.state("The owner's sentence.")["statement"]
        self.refused("an agent revises only what an agent wrote", "Changed.", prov=WRITER, supersedes=mine)
        with self.assertRaises(manuscript.ManuscriptError):
            manuscript.withdraw(self.db, self.alpha, self.paper, mine, "not needed", WRITER)
        its = self.state("The writer's sentence.", prov=WRITER)["statement"]
        self.state("The writer's new wording.", prov=WRITER, supersedes=its)
        self.state("The owner rewrites the writer.", supersedes=mine)


class Revised(World):
    def test_a_revision_is_a_new_statement_in_the_place_of_the_old_one(self):
        first = self.state("First wording.")["statement"]
        self.state("Another sentence.")
        second = self.state("Second wording.", supersedes=first)["statement"]
        current = manuscript.statements(self.db, self.alpha, self.paper)
        self.assertEqual([row["text"] for row in current], ["Second wording.", "Another sentence."])
        self.assertEqual(current[0]["id"], second)
        self.assertEqual(self.db.one("SELECT text FROM statement WHERE id = ?", (first,))["text"], "First wording.")
        self.assertEqual([row["text"] for row in manuscript.chain(self.db, self.alpha, second)],
                         ["First wording.", "Second wording."])

    def test_a_wording_is_revised_once_and_its_latest_wording_again(self):
        first = self.state("First wording.")["statement"]
        second = self.state("Second wording.", supersedes=first)["statement"]
        self.refused("already revised", "Third wording.", supersedes=first)
        self.state("Third wording.", supersedes=second)

    def test_only_a_statement_of_the_same_section_is_revised(self):
        first = self.state("First wording.", section="methods")["statement"]
        self.refused("is not a statement of the section 'results'", "Elsewhere.", supersedes=first)
        self.refused("is not a statement of the section", "Nothing.", supersedes="stm_nothing")

    def test_a_revision_may_bind_a_key_again_to_the_record_that_replaced_its_own(self):
        old = self.state(r"It reaches \res{m1}.", [self.bound()])["statement"]
        replaced = invalidation.correct_metric(self.db, self.alpha, self.metric, 0.40, "recomputed", tool())
        new = self.db.one("SELECT id FROM metric WHERE supersedes_id = ?", (self.metric,))["id"]
        self.assertTrue(replaced)
        self.state(r"It reaches \res{m1}.", [self.bound(record=new)], supersedes=old)

    def test_a_withdrawn_statement_leaves_the_manuscript_with_its_reason(self):
        first = self.state("To go.")["statement"]
        kept = self.state("To stay.")["statement"]
        withdrawal = manuscript.withdraw(self.db, self.alpha, self.paper, first, "said twice", HUMAN)
        self.assertEqual([row["id"] for row in manuscript.statements(self.db, self.alpha, self.paper)], [kept])
        self.assertEqual(self.db.one("SELECT withdrawn, text FROM statement WHERE id = ?", (withdrawal,)),
                         {"withdrawn": 1, "text": "said twice"})
        with self.assertRaises(manuscript.ManuscriptError):
            manuscript.withdraw(self.db, self.alpha, self.paper, first, "again", HUMAN)
        with self.assertRaises(manuscript.ManuscriptError):
            manuscript.withdraw(self.db, self.alpha, self.paper, kept, " ", HUMAN)


class Stale(World):
    def test_a_corrected_metric_marks_the_statements_bound_to_it(self):
        bound = self.state(r"It reaches \res{m1}.", [self.bound()])["statement"]
        again = self.state(r"As said, \res{m1}.")["statement"]
        free = self.state("A sentence with no fact.")["statement"]
        invalidation.correct_metric(self.db, self.alpha, self.metric, 0.40, "recomputed", tool())
        rows = {row["id"]: row for row in manuscript.statements(self.db, self.alpha, self.paper)}
        self.assertEqual((rows[bound]["stale"], rows[again]["stale"], rows[free]["stale"]), (1, 1, 0))
        self.assertIn("recomputed", rows[bound]["stale_reason"])
        self.assertEqual({row["statement"] for row in manuscript.to_revise(self.db, self.alpha, self.paper)},
                         {bound, again})

    def test_a_key_bound_before_is_checked_against_how_the_text_uses_it(self):
        self.state(r"It reaches \res{m1}.", [self.bound()])
        self.refused("bound to a passage of a paper, not to a metric", r"As shown \cite{m1}.")

    def test_a_key_whose_record_was_corrected_is_not_used_again_without_a_new_binding(self):
        self.state(r"It reaches \res{m1}.", [self.bound()])
        invalidation.correct_metric(self.db, self.alpha, self.metric, 0.40, "recomputed", tool())
        self.refused("bind it again", r"Written after the correction, \res{m1}.")

    def test_a_statement_resting_on_a_claim_is_stale_when_the_metric_of_the_claim_is_corrected(self):
        claim = a_claim(self.db, self.alpha)
        store.insert(self.db, "claim_evidence", {"project_id": self.alpha, "claim_id": claim,
                                                 "metric_id": self.metric, "relation": "supports"}, tool())
        bound = self.state("The linear model does better.", [self.bound("c1", claim, "claim")])["statement"]
        invalidation.correct_metric(self.db, self.alpha, self.metric, 0.40, "recomputed", tool())
        self.assertEqual(self.db.one("SELECT stale FROM statement WHERE id = ?", (bound,))["stale"], 1)
        self.refused("is stale", "Again it does better.", [self.bound("c1", claim, "claim")])

    def test_a_statement_and_its_rows_are_recorded_together_or_not_at_all(self):
        real = store.insert

        def failing(db, table, row, prov, **more):
            if table == "dependency":
                raise RuntimeError("the disk is full")
            return real(db, table, row, prov, **more)
        with mock.patch.object(store, "insert", failing), self.assertRaises(RuntimeError):
            self.state(r"It reaches \res{m1}.", [self.bound()])
        self.assertEqual((self.count("statement"), self.count("binding")), (0, 0))


class TheWholeManuscript(World):
    def test_a_manuscript_with_nothing_wrong_has_no_problem(self):
        self.state(r"It reaches \res{m1}.", [self.bound()])
        self.state(r"Again \res{m1}.", [self.bound()])
        self.assertEqual(manuscript.problems(self.db, self.alpha, self.paper), [])

    def test_rows_written_around_the_rules_are_found_before_a_build(self):
        draft = self.state("A sentence.")["statement"]
        written = store.insert(self.db, "statement", {
            "project_id": self.alpha, "manuscript_id": self.paper,
            "section_id": self.db.one("SELECT section_id FROM statement WHERE id = ?", (draft,))["section_id"],
            "position": 9, "text": r"It reaches \res{m9} by hand 0.5."}, WRITER)
        found = manuscript.problems(self.db, self.alpha, self.paper)
        self.assertTrue(any(written in problem and "'m9' has no binding" in problem for problem in found))
        self.assertTrue(any(written in problem and "M001" in problem for problem in found))

    def test_a_stale_statement_and_an_empty_manuscript(self):
        empty = manuscript.create(self.db, self.alpha, "empty", HUMAN)
        self.assertEqual(manuscript.problems(self.db, self.alpha, empty), ["no outline of the manuscript is approved"])
        self.state(r"It reaches \res{m1}.", [self.bound()])
        invalidation.correct_metric(self.db, self.alpha, self.metric, 0.40, "recomputed", tool())
        self.assertTrue(any("is stale" in problem for problem in manuscript.problems(self.db, self.alpha, self.paper)))


def raw_insert(db, table, row):
    db.execute(f"INSERT INTO {table} ({', '.join(row)}) VALUES ({', '.join('?' for _ in row)})",  # nosec B608
               list(row.values()))


class TheDatabase(World):
    """What the database keeps by itself, for a write that does not go through manuscript.py."""

    PROV = (("source", "tests"), ("run_ref", "run_test"), ("created_at", "2026-12-15T00:00:00Z"))

    def ids(self):
        written = self.state(r"It reaches \res{m1}.", [self.bound()])
        section = self.db.one("SELECT section_id FROM statement WHERE id = ?", (written["statement"],))["section_id"]
        return written, section

    def test_records_cannot_be_changed_or_removed(self):
        written, section = self.ids()
        alone = self.state("No binding.")["statement"]
        outline_id = self.db.one("SELECT id FROM manuscript_outline")["id"]
        for sql, row in (("UPDATE manuscript SET name = 'x' WHERE id = ?", self.paper),
                         ("DELETE FROM manuscript WHERE id = ?", manuscript.create(self.db, self.alpha, "e", HUMAN)),
                         ("UPDATE manuscript_outline SET body_json = '{}' WHERE id = ?", outline_id),
                         ("DELETE FROM manuscript_outline WHERE id = ?", outline_id),
                         ("UPDATE manuscript_section SET role = 'results' WHERE id = ?", section),
                         ("DELETE FROM manuscript_section WHERE id = ?", section),
                         ("DELETE FROM statement WHERE id = ?", alone),
                         ("UPDATE binding SET record_id = 'x' WHERE id = ?", written["bindings"][0]),
                         ("DELETE FROM binding WHERE id = ?", written["bindings"][0])):
            with self.subTest(sql=sql), self.assertRaises(sqlite3.DatabaseError):
                self.db.execute(sql, (row,))

    def test_only_the_staleness_of_a_statement_changes_and_only_once(self):
        written, _ = self.ids()
        found = written["statement"]
        for column in ("id", "project_id", "manuscript_id", "section_id", "position", "text", "supersedes_id",
                       "withdrawn", "actor", "source", "run_ref", "created_at"):
            with self.subTest(column=column), self.assertRaises(sqlite3.DatabaseError):
                self.db.execute(f"UPDATE statement SET {column} = {column} WHERE id = ?", (found,))  # nosec B608
        self.db.execute("UPDATE statement SET stale = 1, stale_reason = 'a reason' WHERE id = ?", (found,))
        for sql in ("UPDATE statement SET stale = 0, stale_reason = NULL WHERE id = ?",
                    "UPDATE statement SET stale_reason = 'another' WHERE id = ?"):
            with self.subTest(sql=sql), self.assertRaises(sqlite3.DatabaseError):
                self.db.execute(sql, (found,))

    def test_each_rule_of_the_tables_is_kept_by_the_database(self):
        written, section = self.ids()
        other = manuscript.create(self.db, self.alpha, "other", HUMAN)
        found = manuscript.record_outline(self.db, self.alpha, other, OUTLINE, HUMAN)
        approve(self.db, found["approval"])
        foreign = self.db.one("SELECT id FROM manuscript_section WHERE manuscript_id = ? AND key = 'results'",
                              (other,))["id"]
        intro = self.db.one("SELECT id FROM manuscript_section WHERE manuscript_id = ? AND key = 'introduction'",
                            (self.paper,))["id"]
        first = self.state("First wording.", section="methods")["statement"]
        methods = self.db.one("SELECT section_id FROM statement WHERE id = ?", (first,))["section_id"]
        claim = a_claim(self.db, self.alpha, "proposed")
        corrected = a_metric(self.db, self.alpha, name="mae")
        invalidation.correct_metric(self.db, self.alpha, corrected, 0.5, "recomputed", tool())
        test = a_test(self.db, self.alpha)
        base = {
            "statement": {"id": "stm_x", "project_id": self.alpha, "manuscript_id": self.paper, "section_id": section,
                          "position": 9, "text": "A sentence.", "supersedes_id": None, "withdrawn": 0, "stale": 0,
                          "stale_reason": None, "actor": "human:owner", **dict(self.PROV)},
            "binding": {"id": "bnd_x", "project_id": self.alpha, "manuscript_id": self.paper,
                        "statement_id": written["statement"], "key": "m2", "kind": "metric",
                        "record_id": self.metric, "field": None, "actor": "tool:manuscript", **dict(self.PROV)},
        }
        cases = [
            ("statement", {"actor": "tool:manuscript"}), ("statement", {"actor": "Agent:writer"}),
            ("statement", {"position": 0}), ("statement", {"text": "   "}),
            ("statement", {"section_id": foreign}), ("statement", {"section_id": "sec_nothing"}),
            ("statement", {"supersedes_id": first}), ("statement", {"position": 1, "supersedes_id": first}),
            ("statement", {"position": 1}),
            ("statement", {"withdrawn": 1}), ("statement", {"stale": 1}),
            ("statement", {"actor": "agent:writer", "section_id": intro}),
            ("statement", {"actor": "agent:writer", "section_id": methods, "position": 1, "supersedes_id": first}),
            ("binding", {"key": "m1"}), ("binding", {"kind": "rumour"}), ("binding", {"record_id": "met_nothing"}),
            ("binding", {"record_id": corrected}), ("binding", {"record_id": a_metric(self.db, self.beta)}),
            ("binding", {"kind": "claim", "record_id": claim}), ("binding", {"field": "p_value"}),
            ("binding", {"kind": "analysis", "record_id": test}),
            ("binding", {"kind": "citation", "record_id": "cps_nothing"}),
            ("binding", {"actor": "agent:writer"}), ("binding", {"manuscript_id": other}),
            ("binding", {"statement_id": "stm_nothing"}),
        ]
        for table, change in cases:
            with self.subTest(table=table, change=change), self.assertRaises(sqlite3.IntegrityError):
                raw_insert(self.db, table, {**base[table], **change})
        for table, row in base.items():  # the rows the cases start from are themselves accepted
            raw_insert(self.db, table, row)
        raw_insert(self.db, "binding", {**base["binding"], "id": "bnd_y", "key": "p1", "kind": "analysis",
                                        "record_id": test, "field": "p_value"})

    def test_an_agent_writes_no_manuscript_outline_section_or_binding(self):
        self.ids()
        unique = {"manuscript": {"name": "copy"}, "manuscript_outline": {"version": 99},
                  "manuscript_section": {"key": "copy"}, "binding": {"key": "copy"}}
        for table, change in unique.items():
            row = {**self.db.one(f"SELECT * FROM {table} LIMIT 1"), "id": f"x_{table}", **change}  # nosec B608
            raw_insert(self.db, table, {**row, "id": f"y_{table}", "actor": "tool:manuscript",
                                        **{k: f"{v}2" if isinstance(v, str) else v + 1 for k, v in change.items()}})
            with self.subTest(table=table), self.assertRaises(sqlite3.IntegrityError) as raised:
                raw_insert(self.db, table, {**row, "actor": "agent:writer"})
            self.assertIn("CHECK constraint failed", str(raised.exception))

    def test_the_two_dialects_have_the_same_guards(self):
        import re
        names = {folder: set(re.findall(r"CREATE TRIGGER (\w+)", (SQL_DIR / folder / "013_manuscript_guards.sql")
                                        .read_text(encoding="utf-8")))
                 for folder in ("sqlite", "postgres")}
        renamed = {"manuscript_no_update": "manuscript_append_only", "manuscript_no_delete": "manuscript_append_only",
                   "manuscript_outline_no_update": "manuscript_outline_append_only",
                   "manuscript_outline_no_delete": "manuscript_outline_append_only",
                   "manuscript_section_no_update": "manuscript_section_append_only",
                   "manuscript_section_no_delete": "manuscript_section_append_only",
                   "binding_no_update": "binding_append_only", "binding_no_delete": "binding_append_only",
                   "manuscript_build_binding_no_update": "manuscript_build_binding_append_only",
                   "manuscript_build_binding_no_delete": "manuscript_build_binding_append_only"}
        self.assertEqual({renamed.get(name, name) for name in names["sqlite"]},
                         {name for name in names["postgres"] if not name.endswith("_no_truncate")})
        files = {folder: sorted(file.name for file in (SQL_DIR / folder).glob("013_*.sql"))
                 for folder in ("core", "sqlite", "postgres")}
        self.assertEqual(files, {"core": ["013_manuscript.sql"], "sqlite": ["013_manuscript_guards.sql"],
                                 "postgres": ["013_manuscript_guards.sql"]})


class Rights(unittest.TestCase):
    def test_the_writer_writes_statements_and_their_cost_and_nothing_else(self):
        for table in ("statement", "cost_entry"):
            check_write("agent:writer", table)
        for table in ("binding", "dependency", "manuscript", "manuscript_outline", "manuscript_section", "metric",
                      "claim", "analysis", "passage", "approval", "decision", "manuscript_build",
                      "manuscript_build_binding"):
            with self.subTest(table=table), self.assertRaises(PermissionDenied):
                check_write("agent:writer", table)

    def test_the_tool_of_the_manuscript_writes_its_records(self):
        for table in ("manuscript", "manuscript_outline", "manuscript_section", "statement", "binding",
                      "manuscript_build", "manuscript_build_binding", "dependency"):
            check_write(Provenance("tool:manuscript", "tests", run_ref="r").actor, table)


if __name__ == "__main__":
    unittest.main()
