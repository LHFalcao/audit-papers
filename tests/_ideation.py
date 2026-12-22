"""A new-method article with a review whose statements can be judged: what the tests of ideation share.

No test of its own. The review and its papers are those of `test_synthesis.build`; a statement is
written by a scripted synthesizer and its citations are judged by the owner, as in the tests of
gate 6.
"""
import yaml
from test_article_position import Article
from test_literature import REVIEW
from test_synthesis import NIE_MSE, ZENG_MSE, build, provider, statement

from auditpapers import approvals, ideas, protocol, synthesis
from auditpapers import literature as lit
from auditpapers.provenance import Provenance

OWNER = Provenance("human:owner", "tests")
IDEATOR = Provenance("agent:ideator", "tests", run_ref="ida_test")
ZENG = "Zeng2023 reports an MSE of 0.375 on ETTh1."
BOTH = "Zeng2023 and Nie2022 report close errors on ETTh1."
NIE = "Nie2022 reports an MSE of 0.370 on ETTh1."
CONTRIBUTION = "A patch decomposition lowers the error on long horizons"
REFUTED_IF = "The error on horizons above 336 is not lower than that of the linear baseline"


class Ideation(Article):
    """An article of a new method; `a_review` gives it a signed review with two included papers."""

    def new_method(self, **changes):
        return self.charter(article_type="new_method", **changes)

    def a_review(self, body=REVIEW, name="review"):
        folder = self.root / name
        folder.mkdir()
        (folder / "protocol.yaml").write_text(yaml.safe_dump(body), encoding="utf-8")
        self.pid, self.zeng, self.nie = build(self.db, self.project_id,
                                              protocol.sign(folder, "human:owner", "review_protocol"))
        return self.pid

    def synthesize(self, *statements_):
        """The statements of a new synthesis of the review, by a scripted model: their ids."""
        count = self.db.one("SELECT COUNT(*) AS n FROM claim")["n"]
        out = synthesis.synthesize(self.db, self.project_id, self.pid, run_ref=f"run_{count}", home=self.home,
                                   providers=[provider({"statements": list(statements_)})])
        return [row["claim_id"] for row in out["recorded"]]

    def links(self, claim):
        return [row["claim_passage_id"]
                for row in lit.citation_status(self.db, project_id=self.project_id, claim_id=claim)]

    def judge(self, link, supports=True):
        return synthesis.judge(self.db, self.project_id, link, supports=supports, prov=OWNER)

    def usable(self):
        """One synthesis of three statements: the first with every citation judged in support, the second
        with a citation the owner refused, the third with a citation nobody judged."""
        first, second, third = self.synthesize(statement(ZENG, ZENG_MSE), statement(BOTH, ZENG_MSE, NIE_MSE),
                                               statement(NIE, NIE_MSE))
        self.judge(self.links(first)[0])
        self.judge(self.links(second)[0])
        self.judge(self.links(second)[1], supports=False)
        return first, second, third

    def idea(self, contribution=CONTRIBUTION, refuted_if=REFUTED_IF, rests_on=(), prov=OWNER):
        return ideas.record(self.db, self.project_id, prov, contribution=contribution, refuted_if=refuted_if,
                            rests_on=rests_on)

    def decide(self, approval_id, verdict="approved", reason=None):
        return approvals.decide(self.db, approval_id, verdict=verdict, prov=OWNER, review_seconds=None,
                                rationale=reason)
