"""The pilot's one-page report. Every number carries a pointer to its evidence."""

from __future__ import annotations

from .metrics import describe_tolerance
from .store import project_name

_CLASS_TEXT = {
    "reproduced": "every central cell fell within the pre-registered tolerance.",
    "partial": "some of the central cells fell within the pre-registered tolerance.",
    "not reproduced": "no central cell fell within the pre-registered tolerance.",
    "inconclusive": "this run does not allow a conclusion about the paper (see deviations and limitations).",
}


def _fmt(value: float) -> str:
    return f"{value:.4f}"


def _p(value: float) -> str:
    return "p < 1e-300" if value == 0 else f"p = {value:.3g}"


def pilot_report(outcome, body: dict, dataset_name: str, lookback: int, horizon: int) -> str:
    code = outcome.code
    commit = code["commit"] or "no commit"
    lines = [
        f"# Pilot report: {body['id']}",
        "",
        (f"Run `{outcome.pipeline_id}` · data: **{outcome.data_kind}** ({dataset_name}) · "
        f"lookback {lookback} · horizon {horizon}"),
        "",
        "## Scientific result",
        "",
        f"**Classification: {outcome.classification}** — {_CLASS_TEXT[outcome.classification]}",
        "",
        "| Cell | Published | Obtained | Std across seeds (population) | Min to max | Tolerance | Within? | Claim |",
        "|---|---:|---:|---:|---:|---:|:---:|---|",
    ]
    for t in outcome.targets:
        tolerance = describe_tolerance(t["published"], t["tolerance"])
        central = " (central)" if t["central"] else ""
        lines.append(
            f"| {t['cell_id']}{central} | {_fmt(t['published'])} | {_fmt(t['obtained'])} | "
            f"{_fmt(t['std'])} (n={t['n_runs']}) | {_fmt(t['min'])} to {_fmt(t['max'])} | {tolerance} | "
            f"{('yes' if t['within'] else 'no') if t['comparable'] else 'not comparable'} | "
            f"`{t['claim_id'] or 'not recorded'}` |"
        )
    mechanism = [f"`{t['mechanism_claim_id']}` ({t['cell_id']})" for t in outcome.targets if t["mechanism_claim_id"]]
    if mechanism:
        lines += ["", "The claims of the table are reproduction claims. Mechanism claims, judged against the "
                      "ablation: " + ", ".join(mechanism) + "."]
    lines += ["", "## Statistical analysis", ""]
    analysis = outcome.analysis or {}
    if "error" in analysis:
        lines.append(f"Test {analysis.get('test')} could not be computed: {analysis['error']}.")
    elif analysis:
        result = analysis["result"]
        lines.append(
            f"Diebold–Mariano, DLinear (seed {analysis.get('seed')}) against Repeat, loss per forecast origin: "
            f"statistic {_fmt(result['statistic'])}, {_p(result['p_value'])}, n = {result['n']} origins, "
            f"dependence up to lag {result['h'] - 1}. **{analysis['kind'].capitalize()}** analysis"
            + (f": {analysis['deviation']}." if analysis.get("deviation") else ".")
        )
    if outcome.extras:
        lines += ["", "## Exploratory analyses (outside the protocol)", "",
                  ("Extra runs: the evidence of no claim. The mechanism claims above are judged against the Linear "
                   "runs and depend on them. *Linear* is DLinear without the trend decomposition; "
                   "*SeasonalNaive* repeats the last day."), "",
                  "| Model | MSE (mean) | MSE (std) | MAE (mean) | Runs |", "|---|---:|---:|---:|---:|"]
        for name, item in outcome.extras.items():
            # A protocol may list one metric only: the column of the other is not a number.
            mse, mae = item.get("mse") or {}, item.get("mae") or {}
            nan = float("nan")
            lines.append(f"| {name} | {_fmt(mse.get('mean', nan))} | {_fmt(mse.get('std', nan))} | "
                         f"{_fmt(mae.get('mean', nan))} | {(mse or mae)['n_runs']} |")
    lines += ["", "## Temporal leakage", ""]
    if outcome.leak.get("passed"):
        lines.append("The detector found nothing. Checks: " + ", ".join(outcome.leak["checks_run"]) + ".")
    else:
        lines.append("**The detector reported leakage.** No claim was recorded from this run.")
        for finding in outcome.leak.get("findings", []):
            lines.append(f"- `{finding['check']}`: {finding['message']}")
    lines += ["", "## System result", ""]
    lines.append(
        "**Accepted**: the run completed, predictions were saved and validated, metrics were recomputed from the "
        "files and the evidence chain is intact." if outcome.system_ok else "**Not accepted**: see the notes below."
    )
    for note in outcome.system_notes:
        lines.append(f"- {note}")
    lines += ["", "## Limitations and deviations", ""]
    for item in outcome.deviations:
        lines.append(f"- Deviation in this run: {item}")
    for item in body.get("deviations_from_paper", []):
        lines.append(f"- Deviation from the paper, stated in the protocol: {item}")
    if not outcome.deviations and not body.get("deviations_from_paper"):
        lines.append("- None recorded.")
    lines += [
        "",
        "## Evidence",
        "",
        f"- Protocol: sha256 `{outcome.protocol_sha256}` (signed: {'yes' if outcome.protocol_signed else 'no'})",
        f"- Dataset: sha256 `{outcome.dataset_sha256}`",
        (f"- Code: {commit}{' (dirty working tree)' if code['dirty'] else ''} · "
        f"source-tree hash `{code['tree_sha256']}`"),
        "",
        "| Run | Model | Seed | MSE | MAE | Predictions (sha256) |",
        "|---|---|---:|---:|---:|---|",
    ]
    for run in outcome.runs:
        m = run["metrics"]
        lines.append(
            f"| `{run['run_id']}` | {run['model']}{' (exploratory)' if run['exploratory'] else ''} | "
            f"{run['seed']} | {_fmt(m.get('mse', float('nan')))} | "
            f"{_fmt(m.get('mae', float('nan')))} | `{run['predictions_sha256'][:16]}…` |"
        )
    lines += [
        "",
        "To see the full chain behind a claim, and to re-check it against the files:",
        "",
        "```",
        f"auditpapers lineage show <claim id> --project {project_name(body)}",
        f"auditpapers lineage verify <claim id> --project {project_name(body)}",
        "```",
        "",
    ]
    return "\n".join(lines)
