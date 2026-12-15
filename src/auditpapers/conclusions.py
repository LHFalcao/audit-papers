"""Gate 4: conclusions arrive with counter-arguments.

The devil's-advocate profile is deterministic code. For every claim of an
experiment it looks for reasons to doubt it (few seeds, no gain over the naive
baseline, no confirmatory test, no ablation, synthetic data, code not tied to
a commit) and grades the claim as supported, weak or refuted. A conclusion
cannot be sent for approval without that list attached.

A claim says its kind (ADR-038). A reproduction claim is judged against the
tolerance registered for its cell and against the baseline's own tolerance; a
mechanism claim against the baseline, the confirmatory test and the ablation.
A claim with no kind was written before the kinds: it is judged as it was then.

A study keeps every cell in one experiment and stores its naive reference and a baseline
trained elsewhere under the same model role. Told the study's roles (``study``), the judge
sets a claim against the reference and the ablation of the claim's own cell, in the final
runs only; a baseline of the study that is not its reference says nothing here. A
reproduction is set against the target the study registers for that model and metric in
that cell, and falls when a reference of the cell misses a target of its own. The
confirmatory tests it hears are those of the hypotheses about the claimed model in that
cell, on the claim's metric, and one counts for the claim when it rejected equal error in
the model's favour.
"""

from __future__ import annotations

import json

import numpy as np

from . import approvals, audit, claim_lint, metrics, store
from .db import Database
from .hashing import sha256_json
from .provenance import Provenance

ACTOR = "tool:advocate"
STUDY_TEST = "hypothesis_test"      # the analysis rows `hypotheses` writes, one per hypothesis and cell


def _favours(said: dict, result: dict, model: str) -> bool:
    """A recorded test of a hypothesis rejected equal error with the lower loss on the side of `model`.

    The difference recorded is the mean loss of the first model minus that of the second.
    """
    difference = (result.get("result") or {}).get("mean_difference")
    if not result.get("reject_h0") or not isinstance(difference, (int, float)):
        return False
    return difference < 0 if said["models"][0] == model else difference > 0


def _registered_targets(db: Database, project_id: str, experiment_id: str) -> dict[str, dict]:
    """The targets of the experiment's protocol, by cell."""
    row = db.one("SELECT p.body_json FROM experiment e JOIN protocol p ON p.id = e.protocol_id "
                 "WHERE e.id = ? AND e.project_id = ? AND p.project_id = ?", (experiment_id, project_id, project_id))
    body = json.loads(row["body_json"]) if row else {}
    return {t["cell_id"]: t for t in body.get("targets", []) if isinstance(t, dict) and t.get("cell_id")}


def _study_targets(body: dict, cell: str | None, model: str, metric: str) -> tuple[dict | None, list[dict]]:
    """Of a study's targets: the one of this model and metric in this cell, and all of the cell."""
    mine, here = None, []
    for target in body.get("targets") or []:
        try:
            where = f"{target['cell']['dataset']}-{target['cell']['lookback']}-{target['cell']['horizon']}"
        except (KeyError, TypeError):
            continue
        if where != cell:
            continue
        here.append(target)
        if (target.get("model"), target.get("metric")) == (model, metric):
            mine = target
    return mine, here


def _missed(target: dict, values: list[float]) -> str | None:
    """What is said of a baseline whose current value is outside its own registered tolerance."""
    mean = float(np.mean(values))
    if metrics.within_tolerance(mean, target["published"], target["tolerance"]):
        return None
    return (f"{target['model']} missed its registered tolerance on {target['metric']} "
            f"({mean:.4f} against {target['published']}, "
            f"{metrics.describe_tolerance(target['published'], target['tolerance'])}): "
            "this target cannot be interpreted")


def _baselines_missed(db: Database, project_id: str, experiment_id: str, targets: dict[str, dict]) -> list[str]:
    """Baselines whose current value is outside their own registered tolerance.

    The baseline is the check of the pipeline: when it misses, no number of the model can
    be read against a published one.
    """
    found: dict[tuple[str, str], list[float]] = {}
    for row in db.query(
        "SELECT mo.name AS model, m.name AS metric, m.value FROM metric m JOIN run r ON r.id = m.run_id "
        "JOIN model mo ON mo.id = r.model_id WHERE m.project_id = ? AND r.experiment_id = ? "
        "AND mo.role = 'baseline' AND m.status = 'current'", (project_id, experiment_id),
    ):
        found.setdefault((row["model"], row["metric"]), []).append(row["value"])
    missed = []
    for target in targets.values():
        values = found.get((target.get("model"), target.get("metric")))
        if values and not metrics.within_tolerance(float(np.mean(values)), target["published"], target["tolerance"]):
            missed.append(f"{target['model']} missed its registered tolerance on {target['metric']} "
                          f"({float(np.mean(values)):.4f} against {target['published']}, "
                          f"{metrics.describe_tolerance(target['published'], target['tolerance'])}): "
                          "this target cannot be interpreted")
    return missed


def _known(rows: list[dict]) -> dict:
    """What the evidence of a claim says of it, for the self-containment check: only what all of it agrees on."""
    def one(values: set):
        return next(iter(values)) if len(values) == 1 else None

    horizons = set()
    for row in rows:
        try:
            horizons.add(json.loads(row["config_json"] or "{}").get("horizon"))
        except (ValueError, AttributeError):
            horizons.add(None)
    horizon = one(horizons)
    return {"model": one({row["model_name"] for row in rows}), "dataset": one({row["dataset_name"] for row in rows}),
            "horizon": horizon if isinstance(horizon, int) and not isinstance(horizon, bool) else None,
            "metrics": sorted({row["metric_name"] for row in rows})}


def _agent_code(rows: list[dict]) -> dict:
    """The models of a claim's evidence whose runs say their code was written by an agent, with its hash."""
    found = {}
    for row in rows:
        try:
            said = json.loads(row["config_json"] or "{}")
        except (ValueError, TypeError):
            continue
        if isinstance(said, dict) and said.get("origin") == "agent":
            found[row["model_name"]] = str(said.get("code_sha256") or "unknown")
    return found


def _cell_of(config_json: str | None) -> str | None:
    """The cell a run of a study was made for, as the study names it; None for any other run."""
    try:
        said = json.loads(config_json or "{}")
        return f"{said['dataset']}-{said['lookback']}-{said['horizon']}"
    except (ValueError, KeyError, TypeError):
        return None


def _others(db: Database, project_id: str, experiment_id: str, metric: str, stored_role: str, *,
            study: dict | None, cell: str | None, claimed: str) -> list[dict]:
    """The current values of `metric` that a claim is set against: the naive baseline's
    (``stored_role`` 'baseline') or the ablation's ('ablation').

    Without ``study``: every model of that role in the experiment, as the pilot has it. With it:
    the final runs of the claim's own cell, of the models whose role in the study is `reference`
    (for the baseline) or that are the ablation of the claimed model.
    """
    rows = db.query(
        "SELECT mo.name, m.value, r.config_json FROM metric m JOIN run r ON r.id = m.run_id "
        "JOIN model mo ON mo.id = r.model_id WHERE m.project_id = ? AND r.experiment_id = ? "
        "AND mo.role = ? AND m.name = ? AND m.status = 'current' ORDER BY m.created_at, m.id",
        (project_id, experiment_id, stored_role, metric))
    if study is None:
        return [{"name": row["name"], "value": row["value"]} for row in rows]
    roles, ablation_of = study.get("roles") or {}, study.get("ablation_of") or {}
    kept = []
    for row in rows:
        try:
            final = json.loads(row["config_json"] or "{}").get("kind") == "final"
        except ValueError:
            final = False
        wanted = (roles.get(row["name"]) == "reference" if stored_role == "baseline"
                  else roles.get(row["name"]) == "ablation" and ablation_of.get(row["name"]) == claimed)
        if final and wanted and cell is not None and _cell_of(row["config_json"]) == cell:
            kept.append({"name": row["name"], "value": row["value"]})
    return kept


def study_of(db: Database, experiment_id: str) -> str | None:
    """The study whose grid this experiment is, or None: the one its runs carry in their configuration."""
    for row in db.query("SELECT config_json FROM run WHERE experiment_id = ? ORDER BY created_at, id",
                        (experiment_id,)):
        try:
            study = json.loads(row["config_json"] or "{}").get("study")
        except (ValueError, AttributeError):
            continue
        if study:
            return str(study)
    return None


def challenge(db: Database, project_id: str, experiment_id: str, run_ref: str, *,
              study: dict | None = None) -> list[dict]:
    """Assess every non-stale claim of the experiment. Updates each claim's assessment.

    ``study``: ``{"roles": {model: role in the study}, "ablation_of": {ablation: model}}`` when
    the experiment is the grid of a study; then a claim is judged within its own cell.
    """
    prov = Provenance(ACTOR, f"experiment:{experiment_id}", run_ref=run_ref)
    analyses = db.query("SELECT kind, test, design_json, result_json FROM analysis WHERE project_id = ? "
                        "AND experiment_id = ? ORDER BY created_at, id", (project_id, experiment_id))
    confirmatory = [json.loads(a["result_json"]) for a in analyses if a["kind"] == "confirmatory"]
    tested = [(json.loads(a["design_json"] or "{}"), json.loads(a["result_json"])) for a in analyses
              if a["kind"] == "confirmatory" and a["test"] == STUDY_TEST]
    targets = _registered_targets(db, project_id, experiment_id)
    protocol_row = db.one("SELECT p.body_json FROM experiment e JOIN protocol p ON p.id = e.protocol_id "
                          "WHERE e.id = ? AND e.project_id = ? AND p.project_id = ?",
                          (experiment_id, project_id, project_id))
    study_body = json.loads(protocol_row["body_json"]) if protocol_row and study is not None else {}
    baselines_missed = _baselines_missed(db, project_id, experiment_id, targets)
    results = []
    for claim in db.query("SELECT id, text, kind, cell_id FROM claim WHERE project_id = ? AND experiment_id = ? AND stale = 0 "
                          "ORDER BY created_at, id", (project_id, experiment_id)):
        rows = db.query(
            "SELECT * FROM v_claim_lineage WHERE claim_id = ? AND project_id = ? AND metric_status = 'current'",
            (claim["id"], project_id),
        )
        arguments: list[dict] = []
        refuted = False
        # ADR-038. A reproduction claim says the published value was obtained: the baseline,
        # the confirmatory test and the ablation say nothing against that, they speak to
        # the mechanism. A claim with no kind carries both statements and hears them all.
        mechanism_arguments = claim["kind"] != "reproduction"

        def add(level: str, text: str, bucket=arguments) -> None:
            bucket.append({"level": level, "text": text})

        if not rows:
            add("refutes", "no current metric supports this claim")
            refuted = True
        else:
            head = rows[0]
            values = [r["metric_value"] for r in rows]
            seeds = sorted({r["seed"] for r in rows})
            if head["dataset_kind"] != "real":
                add("refutes", "the data is synthetic: the number says nothing about the paper")
                refuted = True
            elif claim["kind"] == "reproduction":
                missed_here = baselines_missed
                if study is None:
                    target = targets.get(claim["cell_id"])
                else:
                    target, of_the_cell = _study_targets(study_body, claim["cell_id"], head["model_name"],
                                                         head["metric_name"])
                    missed_here = []
                    for other in of_the_cell:
                        if (study.get("roles") or {}).get(other.get("model")) != "reference":
                            continue
                        theirs = [row["value"] for row in _others(
                            db, project_id, experiment_id, other["metric"], "baseline", study=study,
                            cell=claim["cell_id"], claimed=head["model_name"]) if row["name"] == other["model"]]
                        said = _missed(other, theirs) if theirs else None
                        if said:
                            missed_here.append(said)
                if target is None or target.get("metric") != head["metric_name"]:
                    add("weakens", "no registered target for this claim: the value was not compared with a tolerance")
                else:
                    mean = float(np.mean(values))
                    if not metrics.within_tolerance(mean, target["published"], target["tolerance"]):
                        add("refutes", f"outside the registered tolerance: {mean:.4f} against {target['published']}, "
                                       f"{metrics.describe_tolerance(target['published'], target['tolerance'])}")
                        refuted = True
                if head["model_role"] == "paper":
                    for text in missed_here:
                        add("refutes", text)
                        refuted = True
            if head["model_role"] == "paper":
                if len(seeds) < 3:
                    add("weakens", f"backed by {len(seeds)} seed(s); fewer than three do not show variability")
                elif np.mean(values) and np.std(values) / abs(np.mean(values)) > 0.02:
                    add("weakens", f"spread across seeds is {100 * np.std(values) / abs(np.mean(values)):.1f}% of the mean")
            if head["model_role"] == "paper" and mechanism_arguments:
                baseline = _others(db, project_id, experiment_id, head["metric_name"], "baseline",
                                   study=study, cell=claim["cell_id"], claimed=head["model_name"])
                if not baseline:
                    add("weakens", "no naive baseline was run in the same experiment")
                else:
                    best_baseline = min(b["value"] for b in baseline)
                    gain = (best_baseline - float(np.mean(values))) / best_baseline if best_baseline else 0.0
                    if gain <= 0:
                        add("refutes", f"does not beat the naive baseline ({np.mean(values):.4f} against {best_baseline:.4f})")
                        refuted = True
                    elif gain < 0.05:
                        add("weakens", f"gain of only {100 * gain:.1f}% over the naive baseline")
                if study is not None:
                    model = head["model_name"]
                    about = [(said, result) for said, result in tested
                             if said.get("cell") == claim["cell_id"] and model in (said.get("models") or [])
                             and said.get("metric") == head["metric_name"]]
                    if not about:
                        add("weakens", f"no confirmatory test of a hypothesis about {model} in this cell is recorded")
                    elif not any(_favours(said, result, model) for said, result in about):
                        add("weakens", f"no confirmatory test in this cell rejected equal error in favour of {model}")
                elif not confirmatory:
                    add("weakens", "no confirmatory statistical analysis is recorded for this experiment")
                elif not any(c.get("reject_h0") for c in confirmatory):
                    add("weakens", "the confirmatory test did not reject equal error against the baseline")
                ablation = _others(db, project_id, experiment_id, head["metric_name"], "ablation",
                                   study=study, cell=claim["cell_id"], claimed=head["model_name"])
                if not ablation:
                    add("weakens", "no ablation was recorded: it is unknown which component accounts for the result")
                else:
                    ablated = float(np.mean([a["value"] for a in ablation]))
                    full = float(np.mean(values))
                    if ablated <= full * 1.01:
                        # Against a mechanism claim this is the evidence that contradicts it.
                        level = "refutes" if claim["kind"] == "mechanism" else "weakens"
                        refuted = refuted or level == "refutes"
                        add(level, f"the ablation {ablation[0]['name']} reaches {ablated:.4f} against {full:.4f}: "
                                       "the removed component does not explain the result")
            if any(r["code_dirty"] for r in rows):
                add("weakens", "the code is not tied to a clean commit, only to the source-tree hash")
            if not head["protocol_signed"]:
                add("weakens", "the protocol was not signed when the experiment ran")
        # ADR-058: what code written by an agent produces is not confirmatory evidence. Said of the
        # claim's own model only; it weakens and never refutes.
        for name, code in sorted(_agent_code(rows).items()):
            add("weakens", f"the code of {name} was written by an agent (file {code[:12]}...): what it "
                           "produces is not confirmatory evidence")
        # The claim must read correctly without its source: a finding weakens, it never refutes.
        for finding in claim_lint.check(claim["text"], **_known(rows)):
            add("weakens", f"does not read on its own ({finding.rule}): {finding.message}")
        assessment = "refuted" if refuted else ("weak" if any(a["level"] == "weakens" for a in arguments) else "supported")
        with db.tx():
            db.execute("UPDATE claim SET assessment = ? WHERE id = ?", (assessment, claim["id"]))
            audit.append(db, actor=ACTOR, action="claim:assessed", subject_type="claim", subject_id=claim["id"],
                         project_id=project_id, details={"assessment": assessment, "arguments": len(arguments),
                                                         "run_ref": run_ref})
            store.insert(db, "observation", {
                "project_id": project_id, "observed_at": prov.at,
                "text": f"counter-arguments for {claim['id']} ({assessment}): " + " | ".join(a["text"] for a in arguments),
            }, prov)
        results.append({"claim_id": claim["id"], "text": claim["text"], "assessment": assessment,
                        "counterarguments": arguments})
    return results


def arguments_of(db: Database, project_id: str, claim_id: str) -> str:
    """The arguments against a claim, as the judge last recorded them."""
    row = db.one("SELECT text FROM observation WHERE project_id = ? AND text LIKE ? ORDER BY created_at DESC, id DESC "
                 "LIMIT 1", (project_id, f"counter-arguments for {claim_id} (%"))
    return row["text"].split("): ", 1)[1] if row and "): " in row["text"] else ""


def shown(db: Database, approval: dict) -> dict:
    """What a gate 4 request is about, read from the database as it is now.

    The request keeps a hash of its claims and their texts. ``same`` says whether the claims that
    stand now give that hash, in either order a request is made in.
    """
    project_id, experiment_id = approval["project_id"], approval["subject_id"]
    rows = db.query("SELECT id, text, kind, cell_id, assessment, created_at FROM claim WHERE project_id = ? "
                    "AND experiment_id = ? AND stale = 0 ORDER BY id", (project_id, experiment_id))
    orders = (rows, sorted(rows, key=lambda row: (row["created_at"], row["id"])))
    same = any(sha256_json([[row["id"], row["text"]] for row in order]) == approval["bundle"].get("code")
               for order in orders)
    return {"same": same, "claims": [
        {"claim_id": row["id"], "text": row["text"], "kind": row["kind"], "cell": row["cell_id"],
         "assessment": row["assessment"], "counterarguments": arguments_of(db, project_id, row["id"])}
        for row in rows]}


def request_gate(
    db: Database, project_id: str, experiment_id: str, challenges: list[dict], protocol_sha256: str, run_ref: str,
    source: str | None = None,
) -> str:
    """Send the conclusions to gate 4. Refused when a claim comes without its counter-arguments.

    ``source`` names what the conclusions follow from, when it is not the experiment alone
    (the flow of an agents' experiment names the execution: `execution:<approval id>`).
    """
    if not challenges:
        raise ValueError("no conclusions to approve")
    missing = [c["claim_id"] for c in challenges if "counterarguments" not in c or c.get("assessment") is None]
    if missing:
        raise ValueError(f"claims without a counter-argument review: {missing}")
    evidence = db.query(
        "SELECT metric_id, metric_value FROM v_claim_lineage WHERE project_id = ? AND experiment_id = ? "
        "ORDER BY metric_id", (project_id, experiment_id),
    )
    prov = Provenance(ACTOR, source or f"experiment:{experiment_id}", run_ref=run_ref)
    return approvals.request(
        db, project_id=project_id, gate=4, action="approve_conclusions", subject_type="experiment",
        subject_id=experiment_id,
        bundle={
            "code": sha256_json([[c["claim_id"], c["text"]] for c in challenges]),
            "data": sha256_json([[e["metric_id"], e["metric_value"]] for e in evidence]),
            "config": sha256_json([[c["claim_id"], c["assessment"], c["counterarguments"]] for c in challenges]),
        },
        max_budget_usd=0.0, protocol_sha256=protocol_sha256, prov=prov,
    )
