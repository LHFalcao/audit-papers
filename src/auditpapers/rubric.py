"""Reproduction rubric.

Hierarchical, written per paper before anything runs, inspired by PaperBench
(arXiv:2504.01848). The section weights (implementation 40%, execution 20%,
results 40%) are a local choice. Two rules keep the number honest:

  - central result cells are not compensated: if one fails, the reproduction
    cannot be classified as reproduced, whatever the total score;
  - a leaf without a judgement makes the result inconclusive, and a leaf
    judged only by the automatic judge keeps the result provisional until a
    human has reviewed it. A judgement whose scores are absent or None is no
    judgement.

The classification is not yet the verdict on a reproduction. The pilot's rubric
marks only the cells of the studied model central; a leaf whose failure makes
the pilot's result inconclusive (`pilot._classification`: the leak check, the
train-only scaling, the cells of the reference) is weighed here like any other,
so a run with a detected leak can still total 'reproduced'. Which leaves gate
the result is the owner's to decide (review-lint-P4); nothing in src imports
this module yet.

STATUS: tested on the pilot's rubric with made-up judgements
(`tests/test_rubric.py`); never on a real case.
"""

from __future__ import annotations

from pathlib import Path

import yaml

SECTIONS = ("implementation", "execution", "results")
DEFAULT_WEIGHTS = {"implementation": 0.4, "execution": 0.2, "results": 0.4}


def load(path: str | Path) -> dict:
    """Read a rubric file and check it; return it with its ``weights`` set (a copy of the default if absent).

    Raises ValueError if the weights do not cover the three sections and sum to 1, a section is empty,
    an item id repeats, or an item weight is not positive.
    """
    rubric = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    weights = rubric.get("weights", dict(DEFAULT_WEIGHTS))
    if set(weights) != set(SECTIONS) or abs(sum(weights.values()) - 1.0) > 1e-9:
        raise ValueError("rubric weights must cover the three sections and sum to 1")
    seen = set()
    for section in SECTIONS:
        leaves = rubric.get(section) or []
        if not leaves:
            raise ValueError(f"rubric section '{section}' is empty")
        for leaf in leaves:
            if leaf["id"] in seen:
                raise ValueError(f"duplicate rubric item: {leaf['id']}")
            seen.add(leaf["id"])
            if leaf.get("weight", 1) <= 0:
                raise ValueError(f"rubric item {leaf['id']} needs a positive weight")
    rubric["weights"] = weights
    return rubric


def results_from_targets(targets: list[dict]) -> dict[str, dict]:
    """Judgements for result cells, computed from the pre-registered tolerances."""
    return {t["cell_id"]: {"judge_score": 1.0 if t["within"] else 0.0, "judge": "tool:tolerance",
                           "note": f"obtained {t['obtained']:.4f}, published {t['published']}"} for t in targets}


def score(rubric: dict, judgements: dict[str, dict], *, threshold: float = 0.8) -> dict:
    """Aggregate leaf judgements.

    A judgement is ``{"judge_score": 0..1, "human_score": 0..1 or absent, "note": ...}``.
    The human score wins when present; a disagreement with the judge is listed. A leaf with
    neither score, or with both None, is missing.
    """
    sections, missing, unreviewed, disagreements, central_failed = {}, [], [], [], []
    for name in SECTIONS:
        total_weight = weighted = 0.0
        for leaf in rubric[name]:
            weight = float(leaf.get("weight", 1))
            judgement = judgements.get(leaf["id"]) or {}
            total_weight += weight
            judge, human = judgement.get("judge_score"), judgement.get("human_score")
            if judge is None and human is None:
                missing.append(leaf["id"])
                continue
            if human is None:
                unreviewed.append(leaf["id"])
            elif judge is not None and abs(judge - human) > 1e-9:
                disagreements.append({"id": leaf["id"], "judge": judge, "human": human})
            value = human if human is not None else judge
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"score of {leaf['id']} must be between 0 and 1")
            weighted += weight * value
            if leaf.get("central") and value < 1.0:
                central_failed.append(leaf["id"])
        sections[name] = weighted / total_weight if total_weight else 0.0
    total = sum(rubric["weights"][name] * sections[name] for name in SECTIONS)
    central = [leaf["id"] for name in SECTIONS for leaf in rubric[name] if leaf.get("central")]
    if missing:
        classification = "inconclusive"
    elif central and len(central_failed) == len(central):
        classification = "not reproduced"
    elif central_failed or total < threshold:
        classification = "partial"          # a failed central cell is never compensated by the rest
    else:
        classification = "reproduced"
    return {
        "sections": sections, "total": total, "classification": classification,
        "provisional": bool(unreviewed), "missing": missing, "unreviewed_by_human": unreviewed,
        "disagreements": disagreements, "central_failed": central_failed, "threshold": threshold,
    }
