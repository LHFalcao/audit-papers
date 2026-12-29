"""Gate 4: conclusions arrive with counter-arguments.

The devil's-advocate profile is deterministic code. For every claim of an
experiment it looks for reasons to doubt it (few seeds, no gain over the naive
baseline, no confirmatory test, no ablation, synthetic data, code not tied to
a commit) and grades the claim as supported, weak or refuted. A conclusion
cannot be sent for approval without that list attached.

A claim says its kind (ADR-038). A reproduction claim is judged against the
tolerance registered for its cell and against the baseline's own tolerance; a
mechanism claim against the baseline, the confirmatory test and the ablation.
A claim with no kind hears both the reproduction and the mechanism arguments.

A study keeps every cell in one experiment and stores its naive reference and a baseline
trained elsewhere under the same model role. Told the study's roles (``study``), the judge
sets a claim against the reference and the ablation of the claim's own cell, in the final
runs only; a baseline of the study that is not its reference says nothing here. A run is
placed in its cell by the key of the planned run it answers, as the tables and the tests
place it, so a run trained elsewhere (whose configuration is the job it was sent) is read
like a run made here; a planned run answered twice is read by the run that answers it (the
first completed of its key), the one the tables, the tests and the claims read. The number
it reads for a model is the study's aggregate over the seeds, the one its results table
prints (`results_table.center`: the mean or the median), and each ablation of the claimed
model is judged on its own number, by the rule that `explained` holds. A reproduction is set
against the target the study registers for that model and metric in that cell; it falls
when a reference of the cell misses a target of its own, and is weak when a reference with a
target in the cell has no value there (the check of the pipeline was not made). The confirmatory tests it hears are
those of the hypotheses about the claimed model in that cell, on the claim's metric, and
one counts for the claim when it rejected equal error in the model's favour. What the leak
checks found in what a claim is read from refutes it, in the words `conclude` tells it.

STATUS: the study's aggregate, two ablations of one model, a reference with a target and no
run, and the leak texts are tested on made-up numbers (`tests/test_conclusions_study.py`)
and through `study conclude` on a generated series (`tests/test_conclude.py`); runs trained
elsewhere, and a planned run answered twice, on made-up numbers and through `study conclude`
with returns the tests write (`tests/test_conclusions_returned.py`), never with a real job.
Without ``study`` (the pilot, an agents' experiment) the judge reads the plain mean of the
runs. The thresholds that decide a grade are named: `ABLATION_RULE` (1%, see `explained`),
`MIN_SEEDS`, `MAX_SPREAD` and `MIN_GAIN`. The spread rule (a population standard deviation
over `MAX_SPREAD`, 2%, of the mean weakens) is tested at its threshold; it is not the sample
standard deviation a study's claim gives, and which one it should be is the owner's to decide.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from . import approvals, audit, claim_lint, design, invalidation, metrics, results_table, store
from .db import Database
from .hashing import sha256_json
from .provenance import Provenance
from .results import first_completed_by_key

ACTOR = "tool:advocate"
ARGUMENTS_AS_TEXT = "text"      # in the bundle of a gate 4 request: its arguments were hashed as recorded text
STUDY_TEST = "hypothesis_test"      # the analysis rows `hypotheses` writes, one per hypothesis and cell
UNJUDGED = "proposed"               # what a claim's assessment is until the judge has read it
ABLATION_RULE = ("the removed component explains the result when the error of the ablation is more than 1% "
                 "above the model's")
MIN_SEEDS = 3          # fewer seeds than this weaken a claim on the model under study: no variability is shown
MAX_SPREAD = 0.02      # a population standard deviation over this share of the mean weakens it
MIN_GAIN = 0.05        # a gain over the best naive baseline below this share of the baseline weakens it


def explained(full: float, ablated: float) -> bool:
    """Whether removing the component explains the result (`ABLATION_RULE`): the judge sets a mechanism
    claim against it, and `conclude` records it in the analysis row of the ablation."""
    return ablated > full * 1.01


def _favours(said: dict, result: dict, model: str) -> bool:
    """A recorded test of a hypothesis rejected equal error with the lower loss on the side of `model`.

    The difference recorded is the mean loss of the first model minus that of the second.
    """
    difference = (result.get("result") or {}).get("mean_difference")
    if not result.get("reject_h0") or not isinstance(difference, (int, float)):
        return False
    return difference < 0 if said["models"][0] == model else difference > 0


def _protocol_body(db: Database, project_id: str, experiment_id: str) -> dict:
    """The body of the experiment's protocol; empty when the experiment has no protocol row."""
    row = db.one("SELECT p.body_json FROM experiment e JOIN protocol p ON p.id = e.protocol_id "
                 "WHERE e.id = ? AND e.project_id = ? AND p.project_id = ?", (experiment_id, project_id, project_id))
    return json.loads(row["body_json"]) if row else {}


def _registered_targets(body: dict) -> dict[str, dict]:
    """The targets of a protocol that names them by ``cell_id`` (the pilot's), by cell."""
    return {t["cell_id"]: t for t in body.get("targets", []) if isinstance(t, dict) and t.get("cell_id")}


def _study_targets(body: dict, cell: str | None, model: str, metric: str) -> tuple[dict | None, list[dict]]:
    """Of a study's targets: the one of this model and metric in this cell, and all of the cell."""
    mine, here = None, []
    for target in body.get("targets") or []:
        try:
            said = target["cell"]
            where = design.id_of_cell(said["dataset"], said["lookback"], said["horizon"])
        except (KeyError, TypeError):
            continue
        if where != cell:
            continue
        here.append(target)
        if (target.get("model"), target.get("metric")) == (model, metric):
            mine = target
    return mine, here


def _missed_text(target: dict, value: float) -> str | None:
    """What is said of a reference or baseline whose current value is outside its own registered
    tolerance; None when it is within."""
    if metrics.within_tolerance(value, target["published"], target["tolerance"]):
        return None
    return (f"{target['model']} missed its registered tolerance on {target['metric']} "
            f"({value:.4f} against {target['published']}, "
            f"{metrics.describe_tolerance(target['published'], target['tolerance'])}): "
            "this target cannot be interpreted")


def _missed(target: dict, values: list[float], aggregate: str) -> str | None:
    """What is said of a reference of a study whose current value, the study's aggregate of its runs, is
    outside its own registered tolerance."""
    return _missed_text(target, results_table.center(values, aggregate))


def _by_name(rows: list[dict]) -> dict[str, list[float]]:
    """The values of each model among ``rows``, in the order the models first appear."""
    found: dict[str, list[float]] = {}
    for row in rows:
        found.setdefault(row["name"], []).append(row["value"])
    return found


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
        said = _missed_text(target, float(np.mean(values))) if values else None
        if said:
            missed.append(said)
    return missed


def _said(config_json: str | None) -> dict:
    """What the configuration of a run says of the planned run it answers, read alike for a run made here
    and for one trained elsewhere.

    A run made here keeps the study, the kind of run, the cell and the origin of its code at the top of
    its configuration (`gridrun.run`). A run trained elsewhere keeps the job it was sent (`deeprun.record`):
    the study and the kind are in ``job.plan``, the cell in ``job.cell``, and nothing says an agent wrote it.
    """
    try:
        said = json.loads(config_json or "{}")
    except (ValueError, TypeError):
        return {}
    if not isinstance(said, dict):
        return {}
    job = said.get("job")
    if not isinstance(job, dict):
        return said
    plan = job["plan"] if isinstance(job.get("plan"), dict) else {}
    cell = job["cell"] if isinstance(job.get("cell"), dict) else {}
    return {"study": plan.get("study"), "kind": plan.get("kind"), "dataset": cell.get("dataset"),
            "lookback": cell.get("lookback", job.get("lookback")), "horizon": cell.get("horizon", job.get("horizon")),
            "seed": job.get("seed")}


def _known(rows: list[dict]) -> dict:
    """What the evidence of a claim says of it, for the self-containment check: only what all of it agrees on."""
    def one(values: set):
        return next(iter(values)) if len(values) == 1 else None

    horizon = one({_said(row["config_json"]).get("horizon") for row in rows})
    return {"model": one({row["model_name"] for row in rows}), "dataset": one({row["dataset_name"] for row in rows}),
            "horizon": horizon if isinstance(horizon, int) and not isinstance(horizon, bool) else None,
            "metrics": sorted({row["metric_name"] for row in rows})}


def _agent_code(rows: list[dict]) -> dict:
    """The models of a claim's evidence whose runs say their code was written by an agent, with its hash."""
    found = {}
    for row in rows:
        said = _said(row["config_json"])
        if said.get("origin") == "agent":
            found[row["model_name"]] = str(said.get("code_sha256") or "unknown")
    return found


def _cell_of(config_json: str | None) -> str | None:
    """The cell a run of a study was made for, as its configuration names it; None for any other run."""
    said = _said(config_json)
    parts = [said.get(name) for name in ("dataset", "lookback", "horizon")]
    return None if any(part is None for part in parts) else design.id_of_cell(*parts)


def _planned_runs(body: dict) -> dict[str, tuple[str, str]]:
    """The kind and the cell of every run a study plans, by the key of the run (`design.runs`,
    `design.tuning`). Empty for a protocol that plans no run."""
    if not all(name in body for name in ("id", "datasets", "task", "models", "seeds")):
        return {}
    found = {run.key: ("tuning", run.cell.id) for run in design.tuning(body)}
    found.update((run.key, ("final", run.cell.id)) for run in design.runs(body))
    return found


def _others(db: Database, project_id: str, experiment_id: str, metric: str, stored_role: str, *,
            study: dict | None, cell: str | None, claimed: str,
            planned: dict[str, tuple[str, str]] | None = None) -> list[dict]:
    """The current values of `metric` that a claim is set against: the naive baseline's
    (``stored_role`` 'baseline') or the ablation's ('ablation').

    Without ``study``: every model of that role in the experiment, as the pilot has it. With it:
    the final runs of the claim's own cell, of the models whose role in the study is `reference`
    (for the baseline) or that are the ablation of the claimed model. A run is placed by the
    planned run it answers (``planned``, by key), as the tables and the tests place it, whether it
    was made here or trained elsewhere; a run with no planned key, by what its configuration says.
    A planned run answered more than once is read by the run that answers it, as the tables, the
    tests and the claims read it (`results.first_completed_by_key`): the first completed
    run of its key in this experiment. A later one is not read. The role of a model of a study is
    the one the study gives it now (``study["roles"]``), not the one of the model's row, which is
    written once and keeps the role of the version of the protocol that first ran the model.
    """
    rows = db.query(
        "SELECT mo.name, mo.role, m.value, r.id AS run_id, r.config_json, r.plan_key FROM metric m "
        "JOIN run r ON r.id = m.run_id JOIN model mo ON mo.id = r.model_id WHERE m.project_id = ? "
        "AND r.experiment_id = ? AND m.name = ? AND m.status = 'current' ORDER BY m.created_at, m.id",
        (project_id, experiment_id, metric))
    if study is None:
        return [{"name": row["name"], "value": row["value"]} for row in rows if row["role"] == stored_role]
    answers = first_completed_by_key(db, project_id, experiment_id)
    roles, ablation_of = study.get("roles") or {}, study.get("ablation_of") or {}
    kept = []
    for row in rows:
        if row["plan_key"] is not None and answers.get(row["plan_key"]) != row["run_id"]:
            continue
        kind, where = (planned or {}).get(row["plan_key"]) or (_said(row["config_json"]).get("kind"),
                                                               _cell_of(row["config_json"]))
        wanted = (roles.get(row["name"]) == "reference" if stored_role == "baseline"
                  else roles.get(row["name"]) == "ablation" and ablation_of.get(row["name"]) == claimed)
        if kind == "final" and wanted and cell is not None and where == cell:
            kept.append({"name": row["name"], "value": row["value"]})
    return kept


def study_named(config_json: str | None) -> str | None:
    """The study the configuration of a run names, or None: read alike for a run made here and for one
    trained elsewhere (`_said`)."""
    study = _said(config_json).get("study")
    return str(study) if study else None


def study_of(db: Database, experiment_id: str) -> str | None:
    """The study whose grid this experiment is, or None: the one its runs carry in their configuration,
    a run made here or one trained elsewhere."""
    for row in db.query("SELECT config_json FROM run WHERE experiment_id = ? ORDER BY created_at, id",
                        (experiment_id,)):
        study = study_named(row["config_json"])
        if study:
            return study
    return None


def _argument(level: str, text: str) -> dict:
    """One argument of the judge: its level ('refutes' or 'weakens') and its words."""
    return {"level": level, "text": text}


@dataclass(frozen=True)
class _Reading:
    """What the judge reads once per call, the same for every claim of the experiment.

    ``study`` is what `challenge` was told of a study (None for the pilot or an agents' experiment)
    and ``body`` the study's protocol ({} without a study); ``planned`` places each run of a study in
    its cell. ``targets`` and ``baselines_missed`` are the pilot's: the targets of its protocol by
    cell and what is said of each baseline that misses its own ({} and [] with a study, which reads
    its targets in ``body``). ``confirmatory`` holds the results of the experiment's confirmatory
    analyses and ``tested`` the study's tests of hypotheses, each with its design.
    """

    db: Database
    project_id: str
    experiment_id: str
    study: dict | None
    body: dict
    planned: dict[str, tuple[str, str]]
    targets: dict[str, dict]
    baselines_missed: list[str]
    confirmatory: list[dict]
    tested: list[tuple[dict, dict]]

    @property
    def aggregate(self) -> str:
        """The study's aggregate over the seeds; the mean when none is said."""
        return (self.study or {}).get("aggregate") or "mean_over_seeds"

    @property
    def roles(self) -> dict[str, str]:
        """The role of each model in the study; empty without a study."""
        return (self.study or {}).get("roles") or {}

    def centre(self, values: list[float]) -> float:
        """The number of a model's runs: the study's aggregate, or the mean as the pilot reads it."""
        return results_table.center(values, self.aggregate) if self.study is not None else float(np.mean(values))

    def others(self, metric: str, stored_role: str, claim: dict, head: dict) -> list[dict]:
        """The values a claim is set against on ``metric``: the naive baseline's or the ablation's (`_others`)."""
        return _others(self.db, self.project_id, self.experiment_id, metric, stored_role, study=self.study,
                       cell=claim["cell_id"], claimed=head["model_name"], planned=self.planned)


def _references_missed(reading: _Reading, claim: dict, head: dict, of_the_cell: list[dict]) -> tuple[list[str], list[str]]:
    """Of the study's targets in a claim's cell, those of a reference: what is said of each that misses
    its own tolerance, and of each that has no current value here (the check was not made)."""
    missed, unchecked = [], []
    for other in of_the_cell:
        if reading.roles.get(other.get("model")) != "reference":
            continue
        theirs = [row["value"] for row in reading.others(other["metric"], "baseline", claim, head)
                  if row["name"] == other["model"]]
        if not theirs:
            # The owner registered this check of the pipeline and it was not made.
            unchecked.append(f"{other['model']} has a registered target on {other['metric']} in "
                             "this cell and no current value here: the check of the pipeline "
                             "was not made")
            continue
        said = _missed(other, theirs, reading.aggregate)
        if said:
            missed.append(said)
    return missed, unchecked


def _reproduction_arguments(reading: _Reading, claim: dict, head: dict, values: list[float],
                            studied: bool) -> list[dict]:
    """Against a reproduction claim: its number set against the target registered for it; then, for the
    model under study, each reference (a study's) or baseline (the pilot's) that misses its own target
    refutes it, and each reference of the cell with a target and no value weakens it."""
    if reading.study is None:
        target = reading.targets.get(claim["cell_id"])
        missed, unchecked = reading.baselines_missed, []
    else:
        target, of_the_cell = _study_targets(reading.body, claim["cell_id"], head["model_name"], head["metric_name"])
        missed, unchecked = _references_missed(reading, claim, head, of_the_cell)
    arguments = []
    if target is None or target.get("metric") != head["metric_name"]:
        arguments.append(_argument("weakens", "no registered target for this claim: the value was not compared "
                                              "with a tolerance"))
    else:
        value = reading.centre(values)
        if not metrics.within_tolerance(value, target["published"], target["tolerance"]):
            arguments.append(_argument("refutes", f"outside the registered tolerance: {value:.4f} against "
                                                  f"{target['published']}, "
                                                  f"{metrics.describe_tolerance(target['published'], target['tolerance'])}"))
    if studied:
        arguments += [_argument("refutes", text) for text in missed]
        arguments += [_argument("weakens", text) for text in unchecked]
    return arguments


def _seed_arguments(values: list[float], seeds: list) -> list[dict]:
    """Against a claim on the model under study: too few seeds, or a spread across them over 2% of the mean."""
    if len(seeds) < MIN_SEEDS:
        return [_argument("weakens", f"backed by {len(seeds)} seed(s); fewer than three do not show variability")]
    if np.mean(values) and np.std(values) / abs(np.mean(values)) > MAX_SPREAD:
        return [_argument("weakens", f"spread across seeds is {100 * np.std(values) / abs(np.mean(values)):.1f}% "
                                     "of the mean")]
    return []


def _baseline_arguments(reading: _Reading, claim: dict, head: dict, values: list[float]) -> list[dict]:
    """Against a mechanism claim: no naive baseline, or too small a gain over the best one."""
    baseline = reading.others(head["metric_name"], "baseline", claim, head)
    if not baseline:
        return [_argument("weakens", "no naive baseline was run in the same experiment")]
    # A study reads each reference by the number its table prints; the pilot, every value.
    best_baseline = (min(reading.centre(theirs) for theirs in _by_name(baseline).values())
                     if reading.study is not None else min(b["value"] for b in baseline))
    full = reading.centre(values)
    gain = (best_baseline - full) / best_baseline if best_baseline else 0.0
    if gain <= 0:
        return [_argument("refutes", f"does not beat the naive baseline ({full:.4f} against {best_baseline:.4f})")]
    if gain < MIN_GAIN:
        return [_argument("weakens", f"gain of only {100 * gain:.1f}% over the naive baseline")]
    return []


def _confirmatory_arguments(reading: _Reading, claim: dict, head: dict) -> list[dict]:
    """Against a mechanism claim: no confirmatory test, or none that rejected equal error. A study hears the
    tests of the hypotheses about the claimed model in the claim's cell and on its metric; the pilot, every
    confirmatory analysis of the experiment."""
    if reading.study is not None:
        model = head["model_name"]
        about = [(said, result) for said, result in reading.tested
                 if said.get("cell") == claim["cell_id"] and model in (said.get("models") or [])
                 and said.get("metric") == head["metric_name"]]
        if not about:
            return [_argument("weakens", f"no confirmatory test of a hypothesis about {model} in this cell is recorded")]
        if not any(_favours(said, result, model) for said, result in about):
            return [_argument("weakens", f"no confirmatory test in this cell rejected equal error in favour of {model}")]
        return []
    if not reading.confirmatory:
        return [_argument("weakens", "no confirmatory statistical analysis is recorded for this experiment")]
    if not any(c.get("reject_h0") for c in reading.confirmatory):
        return [_argument("weakens", "the confirmatory test did not reject equal error against the baseline")]
    return []


def _ablation_arguments(reading: _Reading, claim: dict, head: dict, values: list[float]) -> list[dict]:
    """Against a mechanism claim: no ablation, or an ablation whose error the removed component does not
    explain (`explained`). Each ablation is read on its own number: one that does as well as the model is
    not hidden by another that does worse. Against a claim of kind mechanism such an ablation is the
    evidence that contradicts it and refutes; against a claim with no kind it weakens."""
    ablation = reading.others(head["metric_name"], "ablation", claim, head)
    if not ablation:
        return [_argument("weakens", "no ablation was recorded: it is unknown which component accounts for the result")]
    full = reading.centre(values)
    level = "refutes" if claim["kind"] == "mechanism" else "weakens"
    arguments = []
    for name, theirs in _by_name(ablation).items():
        ablated = reading.centre(theirs)
        if not explained(full, ablated):
            arguments.append(_argument(level, f"the ablation {name} reaches {ablated:.4f} against {full:.4f}: "
                                              "the removed component does not explain the result"))
    return arguments


def _code_and_signature_arguments(rows: list[dict]) -> list[dict]:
    """Against any claim with evidence: code not tied to a clean commit, a protocol not signed when it ran."""
    arguments = []
    if any(r["code_dirty"] for r in rows):
        arguments.append(_argument("weakens", "the code is not tied to a clean commit, only to the source-tree hash"))
    if not rows[0]["protocol_signed"]:
        arguments.append(_argument("weakens", "the protocol was not signed when the experiment ran"))
    return arguments


def _arguments(reading: _Reading, claim: dict, rows: list[dict]) -> list[dict]:
    """Every argument against one claim, read from its current lineage ``rows``, in the order the judge
    records them: what its evidence is (none, synthetic data, a reproduction set against its target), the
    seeds, the baseline, the confirmatory test and the ablation, the code and the signature, then what the
    leak checks found, code written by an agent and whether it reads on its own."""
    if not rows:
        arguments = [_argument("refutes", "no current metric supports this claim")]
    else:
        # A claim's evidence is the rows of one model on one metric of one dataset (every writer of
        # `claim_evidence` writes it so): the model, role, dataset kind, metric and signature are read
        # from the first row, and the values of all the rows are pooled.
        head = rows[0]
        values = [r["metric_value"] for r in rows]
        seeds = sorted({r["seed"] for r in rows})
        # Whether the claim is about the model under study. A study says so itself: the model's
        # row keeps the role of the protocol version that first ran it, which may be another.
        said_role = reading.roles.get(head["model_name"])
        studied = said_role == "studied" if said_role else head["model_role"] == "paper"
        arguments = []
        if head["dataset_kind"] != "real":
            arguments.append(_argument("refutes", "the data is synthetic: the number says nothing about the paper"))
        elif claim["kind"] == "reproduction":
            arguments += _reproduction_arguments(reading, claim, head, values, studied)
        if studied:
            arguments += _seed_arguments(values, seeds)
        # ADR-038. A reproduction claim says the published value was obtained: the baseline,
        # the confirmatory test and the ablation say nothing against that, they speak to
        # the mechanism. A claim with no kind carries both statements and hears them all.
        if studied and claim["kind"] != "reproduction":
            arguments += _baseline_arguments(reading, claim, head, values)
            arguments += _confirmatory_arguments(reading, claim, head)
            arguments += _ablation_arguments(reading, claim, head, values)
        arguments += _code_and_signature_arguments(rows)
    # P-09 and ADR-043: what the leak checks found in a run a claim is read from refutes it.
    leaks = (reading.study or {}).get("leaks") or {}
    arguments += [_argument("refutes", text) for text in leaks.get(claim["id"]) or []]
    # ADR-058: what code written by an agent produces is not confirmatory evidence. Said of the
    # claim's own model only; it weakens and never refutes.
    for name, code in sorted(_agent_code(rows).items()):
        arguments.append(_argument("weakens", f"the code of {name} was written by an agent (file {code[:12]}...): "
                                              "what it produces is not confirmatory evidence"))
    # The claim must read correctly without its source: a finding weakens, it never refutes.
    for finding in claim_lint.check(claim["text"], **_known(rows)):
        arguments.append(_argument("weakens", f"does not read on its own ({finding.rule}): {finding.message}"))
    return arguments


def _grade(arguments: list[dict]) -> str:
    """A claim is refuted by any argument that refutes, weak by any that weakens, supported otherwise."""
    if any(a["level"] == "refutes" for a in arguments):
        return "refuted"
    return "weak" if any(a["level"] == "weakens" for a in arguments) else "supported"


def challenge(db: Database, project_id: str, experiment_id: str, run_ref: str, *,
              study: dict | None = None) -> list[dict]:
    """Assess every non-stale claim of the experiment. Updates each claim's assessment; when a grade
    the judge gave changes, whatever depends on the claim (a statement of a manuscript, a report) is
    marked stale with it.

    ``study``: ``{"roles": {model: role in the study}, "ablation_of": {ablation: model},
    "aggregate": the study's aggregate over seeds, "leaks": {claim id: [what the leak checks
    found in what it is read from]}}`` when the experiment is the grid of a study; then a claim
    is judged within its own cell, on the number its table prints (the mean when no aggregate
    is said), and every leak text refutes the claim it is told for.

    Returns one dict per claim: ``claim_id``, ``text``, ``assessment`` and ``counterarguments``, the
    judge's list of ``{level, text}`` as it gave them (the levels are recorded nowhere; read the
    arguments back with `arguments_of`).
    """
    analyses = db.query("SELECT kind, test, design_json, result_json FROM analysis WHERE project_id = ? "
                        "AND experiment_id = ? ORDER BY created_at, id", (project_id, experiment_id))
    body = _protocol_body(db, project_id, experiment_id)
    # The pilot names its targets by `cell_id`; a study by its cell, read claim by claim (`_study_targets`).
    targets = _registered_targets(body) if study is None else {}
    reading = _Reading(
        db=db, project_id=project_id, experiment_id=experiment_id, study=study,
        body=body if study is not None else {},
        planned=_planned_runs(body) if study is not None else {},
        targets=targets,
        baselines_missed=_baselines_missed(db, project_id, experiment_id, targets) if study is None else [],
        confirmatory=[json.loads(a["result_json"]) for a in analyses if a["kind"] == "confirmatory"],
        tested=[(json.loads(a["design_json"] or "{}"), json.loads(a["result_json"])) for a in analyses
                if a["kind"] == "confirmatory" and a["test"] == STUDY_TEST])
    prov = Provenance(ACTOR, f"experiment:{experiment_id}", run_ref=run_ref)
    results = []
    for claim in db.query("SELECT id, text, kind, cell_id, assessment FROM claim WHERE project_id = ? "
                          "AND experiment_id = ? AND stale = 0 ORDER BY created_at, id", (project_id, experiment_id)):
        rows = db.query(
            "SELECT * FROM v_claim_lineage WHERE claim_id = ? AND project_id = ? AND metric_status = 'current'",
            (claim["id"], project_id),
        )
        arguments = _arguments(reading, claim, rows)
        assessment = _grade(arguments)
        with db.tx():
            db.execute("UPDATE claim SET assessment = ? WHERE id = ?", (assessment, claim["id"]))
            audit.append(db, actor=ACTOR, action="claim:assessed", subject_type="claim", subject_id=claim["id"],
                         project_id=project_id, details={"assessment": assessment, "arguments": len(arguments),
                                                         "run_ref": run_ref})
            store.insert(db, "observation", {
                "project_id": project_id, "observed_at": prov.at,
                "text": f"counter-arguments for {claim['id']} ({assessment}): " + " | ".join(a["text"] for a in arguments),
            }, prov)
            # ADR-060: what was written on the claim's former grade (a statement of a manuscript) no longer
            # holds as it was written. The claim itself is not stale: it was judged on current rows.
            # Only statements and the builds made from them are reached: a report that lists the claim
            # (the pilot's) prints no grade.
            # A first grade changes nothing written on a grade: a statement binds only a judged claim, and
            # the pilot writes its report, which depends on its claims, before the judge reads them.
            if claim["assessment"] not in (UNJUDGED, assessment):
                invalidation.propagate(db, project_id, "claim", claim["id"],
                                       f"the judge of gate 4 changed the assessment of claim {claim['id']} from "
                                       f"{claim['assessment']} to {assessment}", prov,
                                       only=invalidation.MANUSCRIPT_TEXT)
        results.append({"claim_id": claim["id"], "text": claim["text"], "assessment": assessment,
                        "counterarguments": arguments})
    return results


def arguments_of(db: Database, project_id: str, claim_id: str) -> str:
    """The arguments against a claim, as the judge last recorded them: their texts joined by ' | ',
    without their levels, which are recorded nowhere. This is the form `shown`, `conclude` and every
    hash of a request use. Only the judge's own rows are read (`ACTOR`): an observation of the same
    words written by anyone else is not its record."""
    row = db.one("SELECT text FROM observation WHERE project_id = ? AND actor = ? AND text LIKE ? "
                 "ORDER BY created_at DESC, id DESC LIMIT 1",
                 (project_id, ACTOR, f"counter-arguments for {claim_id} (%"))
    return row["text"].split("): ", 1)[1] if row and "): " in row["text"] else ""


def evidence_hash(db: Database, project_id: str, experiment_id: str) -> str:
    """The hash of the metric rows behind the claims of an experiment, as a gate 4 request keeps it
    (``data`` of its bundle): the one place it is computed, at the request and at the decision.

    It covers every claim written in the experiment, stale ones included, by metric id and value. A
    metric row never changes, so the hash moves when a claim with new evidence is written; a
    correction of a metric is seen first through the claim it makes stale (the ``code`` hash of the
    request)."""
    evidence = db.query(
        "SELECT metric_id, metric_value FROM v_claim_lineage WHERE project_id = ? AND experiment_id = ? "
        "ORDER BY metric_id", (project_id, experiment_id),
    )
    return sha256_json([[e["metric_id"], e["metric_value"]] for e in evidence])


def judged_hash(db: Database, project_id: str, claims: list[dict]) -> str:
    """The hash of the judge's verdicts and arguments on ``claims`` (each with ``claim_id`` and
    ``assessment``), as a gate 4 request keeps it (``config`` of its bundle). The arguments are hashed
    in one form whatever the caller holds: the text the judge recorded (`arguments_of`)."""
    return sha256_json([[c["claim_id"], c["assessment"], arguments_of(db, project_id, c["claim_id"])] for c in claims])


def shown(db: Database, approval: dict) -> dict:
    """What a gate 4 request is about, read from the database as it is now.

    The request keeps three hashes: of its claims and their texts, of the metrics behind them, and
    of the judge's verdicts and arguments. ``changed`` names every part that is no longer what the
    database holds, in the words `approvals.decide` refuses an approval with: the claims or their
    texts (in either order a request is made in), the judge's verdicts or arguments (`judged_hash`),
    the metrics behind them (`evidence_hash`). ``same`` says that nothing changed: the inbox shows
    the conclusions as changed whenever an approval would be refused for it. The verdicts and
    arguments are compared only for a request that says it hashed the arguments as the recorded text
    (``arguments: text`` in its bundle, or the source of `conclude.submit`): an earlier request
    hashed a list with levels the database does not keep, and cannot be hashed again. They are
    compared only while the claims are the ones of the request, too: their hash is taken over the
    list of claims, so across another list (a claim added, or one gone stale; a claim's text never
    changes) it differs whatever the judge did, and it is not named as a second change.
    """
    project_id, experiment_id = approval["project_id"], approval["subject_id"]
    bundle = approval["bundle"]
    rows = db.query("SELECT id, text, kind, cell_id, assessment, created_at FROM claim WHERE project_id = ? "
                    "AND experiment_id = ? AND stale = 0 ORDER BY id", (project_id, experiment_id))
    orders = (rows, sorted(rows, key=lambda row: (row["created_at"], row["id"])))
    changed = []
    if not any(sha256_json([[row["id"], row["text"]] for row in order]) == bundle.get("code") for order in orders):
        changed.append("the claims that stand or their texts")
    as_text = bundle.get("arguments") == ARGUMENTS_AS_TEXT or (approval.get("source") or "").startswith("protocol:")
    # Over another list of claims the hash of the verdicts differs whatever the judge did: it is read
    # only while the claims are the request's.
    if as_text and not changed and not any(
            judged_hash(db, project_id, [{"claim_id": row["id"], "assessment": row["assessment"]} for row in order])
            == bundle.get("config") for order in orders):
        changed.append("the judge's verdicts or arguments")
    if evidence_hash(db, project_id, experiment_id) != bundle.get("data"):
        changed.append("the metrics behind them")
    return {"same": not changed, "changed": changed, "claims": [
        {"claim_id": row["id"], "text": row["text"], "kind": row["kind"], "cell": row["cell_id"],
         "assessment": row["assessment"], "counterarguments": arguments_of(db, project_id, row["id"])}
        for row in rows]}


def refusal(db: Database, approval: dict) -> str | None:
    """What changed under a request on an experiment's conclusions (gate 4) since it was made, or None.

    `shown` is the one reader of the three hashes the request keeps (the claims that stand and
    their texts, the judge's verdicts and arguments, the metrics behind them): what it calls
    changed is what `approvals.decide` refuses the approval for, in its words, so the inbox and
    the refusal cannot name different parts. Every request made by ``request_gate`` hashes the
    arguments as the text the judge recorded, so a verdict that changed alone is caught here for
    both shapes a caller holds them in. A request of an earlier release that hashed the judge's
    list with its levels cannot be hashed again (the database keeps no levels): for it only a
    newer request catches a verdict that changed alone.
    """
    changed = shown(db, approval)["changed"]
    if not changed:
        return None
    return f"the conclusions changed after the request ({' and '.join(changed)}); ask again"


def request_gate(
    db: Database, project_id: str, experiment_id: str, challenges: list[dict], protocol_sha256: str, run_ref: str,
    source: str | None = None,
) -> str:
    """Send the conclusions to gate 4. Refused when a claim comes without its counter-arguments,
    or with the assessment of a claim the judge has not read yet (`UNJUDGED`): a claim read from
    the table before `challenge` ran would otherwise be hashed and shown as judged.

    ``source`` names what the conclusions follow from, when it is not the experiment alone
    (the flow of an agents' experiment names the execution: `execution:<approval id>`). The
    arguments are hashed as the text the judge recorded (`judged_hash`), whether the caller holds
    them as that text or as the judge's list: the same conclusions give the same request, and the
    hash can be made again at the decision. The bundle says so (``arguments: text``).
    """
    if not challenges:
        raise ValueError("no conclusions to approve")
    missing = [c["claim_id"] for c in challenges if "counterarguments" not in c or c.get("assessment") is None]
    if missing:
        raise ValueError(f"claims without a counter-argument review: {missing}")
    unjudged = [c["claim_id"] for c in challenges if c["assessment"] == UNJUDGED]
    if unjudged:
        raise ValueError(f"claims not assessed by the judge: {unjudged}")
    prov = Provenance(ACTOR, source or f"experiment:{experiment_id}", run_ref=run_ref)
    return approvals.request(
        db, project_id=project_id, gate=4, action="approve_conclusions", subject_type="experiment",
        subject_id=experiment_id,
        bundle={
            "code": sha256_json([[c["claim_id"], c["text"]] for c in challenges]),
            "data": evidence_hash(db, project_id, experiment_id),
            "config": judged_hash(db, project_id, challenges),
            "arguments": ARGUMENTS_AS_TEXT,
        },
        max_budget_usd=0.0, protocol_sha256=protocol_sha256, prov=prov,
    )
