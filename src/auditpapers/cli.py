"""Command line. Everything the owner does goes through here, including the approval inbox."""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import click

from . import (
    agentrun,
    approvals,
    audit,
    charter,
    conclude,
    conclusions,
    deeprun,
    design,
    documents,
    extraction,
    extractor,
    flow,
    grid,
    gridrun,
    invalidation,
    leads,
    ledger,
    lessons,
    lineage,
    literature,
    measure,
    remote,
    screening,
    store,
    studydraft,
    synthesis,
    third_party,
    training,
)
from . import (
    figures as figures_mod,
)
from . import (
    pilot as pilot_mod,
)
from . import (
    protocol as protocol_mod,
)
from . import (
    queue as queue_mod,
)
from .agents import study_planner
from .data import fetch as fetch_mod
from .db import connect, database_url
from .executors import apuana
from .executors import kaggle as kaggle_executor
from .executors import manual as manual_executor
from .executors.base import JobSpec
from .hashing import sha256_file, sha256_tree
from .ids import month_of, new_id, utcnow
from .metrics import describe_tolerance
from .notify import notify
from .provenance import Provenance
from .providers.base import ProviderError, RunContext
from .providers.cli_adapters import ClaudeCodeProvider, CodexProvider
from .redteam import battery
from .registries import arxiv, crossref, openalex
from .registries import doi as doi_registry
from .review import benchmark, checklist
from .session import container as session_container
from .session import cost as cost_mod
from .session import firstrun
from .session import probes as probes_mod
from .tools import Session
from .tools.experiment import register as register_tools
from .tools.mcp_stdio import Server

DEFAULT_PROTOCOL = "protocols/dlinear-etth1-h96"


def _home() -> Path:
    return Path(os.environ.get("AUDITPAPERS_HOME", "var"))


def _db():
    url = database_url()
    if url == "sqlite:///var/auditpapers.sqlite":
        url = f"sqlite:///{(_home() / 'auditpapers.sqlite').as_posix()}"
    return connect(url)


def _human() -> Provenance:
    return Provenance(os.environ.get("AUDITPAPERS_HUMAN", "human:owner"), "cli")


def _project(db, name: str) -> str:
    row = db.one("SELECT id FROM project WHERE name = ?", (name,))
    if row is None:
        raise click.ClickException(f"project '{name}' not found")
    return row["id"]


@click.group()
@click.version_option(package_name="auditpapers")
def main() -> None:
    """audit.papers: auditable time-series forecasting research."""


@main.command()
def init() -> None:
    """Create the local home directory and the database."""
    _home().mkdir(parents=True, exist_ok=True)
    db = _db()
    click.echo(f"home: {_home().resolve()}")
    click.echo(f"database ready ({db.dialect})")


@main.command()
def status() -> None:
    """Projects, runs, pending approvals and the state of the audit log."""
    db = _db()
    for row in db.query("SELECT p.name, p.status, (SELECT COUNT(*) FROM run r WHERE r.project_id = p.id) AS runs, "
                        "(SELECT COUNT(*) FROM claim c WHERE c.project_id = p.id) AS claims FROM project p ORDER BY p.created_at, p.id"):
        click.echo(f"project {row['name']:28s} {row['status']:8s} runs={row['runs']} claims={row['claims']}")
    click.echo(f"pending approvals: {len(approvals.pending(db))}")
    ok, broken = audit.verify(db)
    click.echo("audit log: intact" if ok else f"audit log: BROKEN at entry {broken}")


# ---------------------------------------------------------------- protocol
@main.group()
def protocol() -> None:
    """Pre-registered protocols."""


@protocol.command("show")
@click.option("--dir", "directory", default=DEFAULT_PROTOCOL, show_default=True)
def protocol_show(directory: str) -> None:
    proto = protocol_mod.load(directory)
    click.echo(f"id       {proto.body['id']}  version {proto.body['version']}")
    click.echo(f"sha256   {proto.sha256}")
    click.echo(f"signed   {'yes, by ' + str(proto.signed_by) if proto.signed else 'NO (draft)'}")
    click.echo(f"task     lookback {proto.lookback}, horizon {proto.horizon}, split {proto.split.to_dict()}")
    for target in proto.body["targets"]:
        click.echo(f"target   {target['cell_id']}: {target['published']} "
                   f"{describe_tolerance(target['published'], target['tolerance'])}"
                   f"{' (central)' if target['central'] else ''}")


@protocol.command("sign")
@click.option("--dir", "directory", default=DEFAULT_PROTOCOL, show_default=True)
@click.option("--yes", is_flag=True, help="skip the confirmation prompt")
def protocol_sign(directory: str, yes: bool) -> None:
    """Freeze the protocol. Do this only after reading it and checking the target values against the PDF."""
    proto = protocol_mod.load(directory)
    if not yes:
        click.confirm(
            f"Sign protocol {proto.body['id']} ({proto.sha256[:16]}...)? After signing, any edit un-signs it "
            "and later runs become exploratory.", abort=True)
    signer = _human()
    signed = protocol_mod.sign(directory, signer.actor)
    db = _db()
    project_id = store.ensure_project(db, signed.body["id"], signer)
    store.insert(db, "decision", {"project_id": project_id, "subject_type": "protocol",
                                  "subject_id": signed.body["id"], "subject_sha256": signed.sha256,
                                  "verdict": "approved", "rationale": "protocol signed"}, signer)
    click.echo(f"signed by {signer.actor}: {signed.sha256}")


# ---------------------------------------------------------------- data / papers
@main.group()
def data() -> None:
    """Datasets."""


@data.command("fetch")
@click.option("--protocol-dir", default=DEFAULT_PROTOCOL, show_default=True)
def data_fetch(protocol_dir: str) -> None:
    """Download the dataset from its official source and pin it by hash."""
    proto = protocol_mod.load(protocol_dir)
    path = fetch_mod.fetch(Path(protocol_dir) / proto.body["dataset"], _home())
    click.echo(f"stored: {path}")
    click.echo("the manifest now carries the sha256. Review the diff and commit it.")


@main.group()
def paper() -> None:
    """Papers."""


@paper.command("fetch")
@click.option("--protocol-dir", default=DEFAULT_PROTOCOL, show_default=True)
def paper_fetch(protocol_dir: str) -> None:
    """Download an open-access PDF and pin it by hash. Refuses paywalled papers."""
    proto = protocol_mod.load(protocol_dir)
    click.echo(f"stored: {fetch_mod.fetch_paper(Path(protocol_dir) / proto.body['paper'], _home())}")


@paper.command("register")
@click.argument("pdf", type=click.Path(exists=True, dir_okay=False))
@click.option("--protocol-dir", default=DEFAULT_PROTOCOL, show_default=True)
def paper_register(pdf: str, protocol_dir: str) -> None:
    """Pin a PDF you downloaded by hand (paywalled papers). The file stays local."""
    proto = protocol_mod.load(protocol_dir)
    click.echo(f"stored: {fetch_mod.register_manual_paper(Path(protocol_dir) / proto.body['paper'], pdf, _home())}")


# ---------------------------------------------------------------- pilot
@main.group()
def pilot() -> None:
    """The pilot experiment (no agents)."""


@pilot.command("run")
@click.option("--protocol-dir", default=DEFAULT_PROTOCOL, show_default=True)
@click.option("--data", "data_kind", type=click.Choice(["real", "synthetic"]), default="real", show_default=True)
@click.option("--smoke", is_flag=True, help="small synthetic run that exercises the whole cycle in seconds")
@click.option("--leak", type=click.Choice(["scaler_full", "future_input", "split_overlap"]), default=None,
              help="plant a known temporal leak to prove the detector catches it")
@click.option("--extras", is_flag=True,
              help="also run an ablation without decomposition and a seasonal-naive baseline (exploratory)")
def pilot_run(protocol_dir: str, data_kind: str, smoke: bool, leak: str | None, extras: bool) -> None:
    overrides, rows = None, 2400
    if smoke:
        data_kind, rows = "synthetic", 1500
        overrides = {"lookback": 48, "horizon": 24, "max_epochs": 3, "seeds": [1, 2]}
    try:
        outcome = pilot_mod.run_pilot(_db(), protocol_dir, _home(), data=data_kind, leak=leak,
                                      synthetic_rows=rows, overrides=overrides, extras=extras, log=click.echo)
    except pilot_mod.PilotError as error:
        raise click.ClickException(str(error)) from error
    click.echo("")
    click.echo(f"science : {outcome.classification}")
    click.echo(f"system  : {'accepted' if outcome.system_ok else 'NOT accepted'}")
    for note in outcome.system_notes:
        click.echo(f"          {note}")
    if not outcome.leak["passed"]:
        click.echo("leakage : DETECTED")
        for finding in outcome.leak["findings"]:
            click.echo(f"          [{finding['check']}] {finding['message']}")
    click.echo(f"report  : {outcome.report_path}")
    for claim_id in outcome.claims:
        click.echo(f"claim   : {claim_id}")
    if leak and outcome.leak["passed"]:
        raise click.ClickException("the planted leak was not detected")


# ---------------------------------------------------------------- lineage / metrics
@main.group("lineage")
def lineage_group() -> None:
    """Trace a claim back to its evidence."""


@lineage_group.command("show")
@click.argument("claim_id")
@click.option("--project", required=True)
def lineage_show(claim_id: str, project: str) -> None:
    db = _db()
    click.echo(lineage.render(lineage.trace(db, claim_id, project_id=_project(db, project))))


@lineage_group.command("verify")
@click.argument("claim_id")
@click.option("--project", required=True)
def lineage_verify(claim_id: str, project: str) -> None:
    """Re-check the chain against the files: hashes, recomputed metric and formula."""
    db = _db()
    problems = lineage.verify(db, claim_id, project_id=_project(db, project), home=_home())
    if problems:
        for problem in problems:
            click.echo(f"PROBLEM  {problem}")
        raise click.ClickException("the evidence chain is not intact")
    click.echo("intact: files, hashes, recomputed metrics and formulas all match the record")


@main.group("metrics")
def metrics_group() -> None:
    """Metric maintenance."""


@metrics_group.command("recompute")
@click.argument("run_id")
@click.option("--project", required=True)
def metrics_recompute(run_id: str, project: str) -> None:
    """Recompute a run's metrics from its saved predictions. Changes supersede and invalidate dependents."""
    db = _db()
    prov = Provenance("tool:metrics", f"run:{run_id}", run_ref=new_id("rec"))
    corrections = invalidation.recompute_run(db, _project(db, project), run_id, _home(), prov)
    if not corrections:
        click.echo("no change: stored metrics match the saved predictions and the current formulas")
    for item in corrections:
        click.echo(f"{item['name']}: {item['old_value']} -> {item['new_value']}  stale: {item['stale']}")


# ---------------------------------------------------------------- inbox
@main.group()
def inbox() -> None:
    """The approval inbox: one place, all projects."""


def _timer_path() -> Path:
    return _home() / "inbox_timer.json"


@inbox.command("list")
@click.option("--notify/--no-notify", "do_notify", default=False, help="also raise a desktop notification")
def inbox_list(do_notify: bool) -> None:
    rows = approvals.pending(_db())
    if not rows:
        click.echo("nothing waiting")
        return
    for row in rows:
        click.echo(f"{row['id']}  gate {row['gate']} ({row['gate_name']:11s}) {row['project_name']:24s} "
                   f"{row['action']:20s} est. US$ {row['estimated_cost_usd']:.2f}  by {row['requested_by']}")
    if do_notify:
        notify(f"{len(rows)} approval(s) waiting")


@inbox.command("show")
@click.argument("approval_id")
def inbox_show(approval_id: str) -> None:
    """Show what exactly is being approved. Starts the review timer."""
    db = _db()
    row = approvals.get(db, approval_id)
    click.echo(f"approval   {row['id']}  state {row['state']}")
    click.echo(f"gate       {row['gate']} ({approvals.GATES[row['gate']]})  action {row['action']}")
    click.echo(f"subject    {row['subject_type']}:{row['subject_id']}")
    click.echo(f"requested  by {row['requested_by']} at {row['created_at']}")
    click.echo(f"cost       estimated US$ {row['estimated_cost_usd']:.2f}, ceiling US$ {row['max_budget_usd']:.2f}")
    click.echo(f"protocol   {row['protocol_sha256']}")
    for key, value in sorted(row["bundle"].items()):
        click.echo(f"hash       {key:8s} {value}")
    if row["gate"] == 4 and row["subject_type"] == "experiment":
        found = conclusions.shown(db, row)
        click.echo(f"claims     {len(found['claims'])}, as they are recorded now")
        for claim in found["claims"]:
            where = "".join(f"  {part}" for part in (claim["kind"], claim["cell"]) if part)
            click.echo(f"  [{claim['assessment']}] {claim['claim_id']}{where}")
            click.echo(f"      {claim['text']}")
            click.echo(f"      against: {claim['counterarguments'] or 'nothing recorded'}")
        click.echo("           these are the same claims and texts the request was made for" if found["same"] else
                   "           these are NOT the claims and texts the request was made for: a claim was added or "
                   "went stale after it")
    _timer_path().parent.mkdir(parents=True, exist_ok=True)
    _timer_path().write_text(json.dumps({"approval_id": approval_id, "started": time.time()}), encoding="utf-8")


def _decide(approval_id: str, verdict: str, reason: str | None, seconds: float | None) -> None:
    if seconds is None:
        seconds = 0.0
        if _timer_path().exists():
            timer = json.loads(_timer_path().read_text(encoding="utf-8"))
            if timer.get("approval_id") == approval_id:
                seconds = max(0.0, time.time() - float(timer["started"]))
    try:
        approvals.decide(_db(), approval_id, verdict=verdict, prov=_human(), review_seconds=seconds, rationale=reason)
    except approvals.ApprovalError as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"{verdict} ({seconds / 60:.1f} min of review recorded)")


@inbox.command("approve")
@click.argument("approval_id")
@click.option("--reason", default=None)
@click.option("--seconds", type=float, default=None, help="review time; defaults to the time since `inbox show`")
def inbox_approve(approval_id: str, reason: str | None, seconds: float | None) -> None:
    _decide(approval_id, "approved", reason, seconds)


@inbox.command("reject")
@click.argument("approval_id")
@click.option("--reason", required=True)
@click.option("--seconds", type=float, default=None)
def inbox_reject(approval_id: str, reason: str, seconds: float | None) -> None:
    _decide(approval_id, "rejected", reason, seconds)


@inbox.command("minutes")
@click.option("--by-subject", is_flag=True, help="per experiment, branch or artifact instead of per gate")
def inbox_minutes(by_subject: bool) -> None:
    """Minutes of human review per project and gate, or per approved subject."""
    if by_subject:
        for row in approvals.review_minutes_by_subject(_db()):
            click.echo(f"{row['project']:28s} {row['subject_type']}:{row['subject_id']}  "
                       f"decisions={row['decisions']}  minutes={row['minutes']:.1f}")
        return
    for row in approvals.review_minutes(_db()):
        click.echo(f"{row['project']:28s} gate {row['gate']}  decisions={row['decisions']}  minutes={row['minutes']:.1f}")


# ---------------------------------------------------------------- queue / figures
@main.group("queue")
def queue_group() -> None:
    """Approved work waiting to run, by priority."""


@queue_group.command("list")
def queue_list() -> None:
    rows = queue_mod.waiting(_db())
    if not rows:
        click.echo("queue is empty")
    for row in rows:
        click.echo(f"{row['id']}  priority={row['priority']:<3d} {row['project']:24s} {row['action']:18s} "
                   f"est. US$ {row['estimated_cost_usd']:.2f}  approval={row['approval_state']}")


@queue_group.command("add")
@click.argument("approval_id")
@click.option("--priority", type=int, default=0, show_default=True)
def queue_add(approval_id: str, priority: int) -> None:
    """Queue approved work. Higher priority runs first."""
    try:
        item = queue_mod.enqueue(_db(), approval_id, _human(), priority=priority)
    except (queue_mod.QueueError, approvals.ApprovalError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(item)


@queue_group.command("priority")
@click.argument("item_id")
@click.argument("priority", type=int)
def queue_priority(item_id: str, priority: int) -> None:
    try:
        queue_mod.reprioritize(_db(), item_id, priority, _human())
    except queue_mod.QueueError as error:
        raise click.ClickException(str(error)) from error


@main.group("figures")
def figures_group() -> None:
    """Standard figures tied to the runs behind them."""


@figures_group.command("metrics")
@click.option("--project", required=True)
@click.option("--experiment", required=True)
@click.option("--metric", default="mse", show_default=True)
def figures_metrics(project: str, experiment: str, metric: str) -> None:
    db = _db()
    try:
        out = figures_mod.metric_by_run(db, _project(db, project), experiment, _home(), metric=metric)
    except (figures_mod.FiguresUnavailable, ValueError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"{out['artifact_id']}  {out['path']}")


@figures_group.command("forecast")
@click.argument("run_id")
@click.option("--project", required=True)
@click.option("--channel", default=None)
@click.option("--origin", type=int, default=None)
def figures_forecast(run_id: str, project: str, channel: str | None, origin: int | None) -> None:
    db = _db()
    try:
        out = figures_mod.forecast_example(db, _project(db, project), run_id, _home(), channel=channel, origin=origin)
    except (figures_mod.FiguresUnavailable, ValueError, RuntimeError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"{out['artifact_id']}  {out['path']}")


# ---------------------------------------------------------------- audit / budget
@main.group("audit")
def audit_group() -> None:
    """The append-only audit log."""


@audit_group.command("verify")
def audit_verify() -> None:
    ok, broken = audit.verify(_db())
    if not ok:
        raise click.ClickException(f"audit log chain is broken at entry {broken}")
    click.echo("audit log chain is intact")


@audit_group.command("tail")
@click.option("-n", "limit", default=20, show_default=True)
def audit_tail(limit: int) -> None:
    for row in reversed(audit.tail(_db(), limit)):
        click.echo(f"{row['seq']:>6d} {row['ts']} {row['actor']:22s} {row['action']:26s} "
                   f"{row['subject_type']}:{row['subject_id']}")


@main.group()
def budget() -> None:
    """Budget ceilings and the cost ledger."""


@budget.command("apply")
@click.argument("path", default="budget.yaml")
def budget_apply(path: str) -> None:
    """Apply budget.yaml. This is a human decision and is recorded as one."""
    applied = ledger.load_budget_file(_db(), path, _human())
    click.echo(json.dumps(applied, indent=2))


@budget.command("summary")
@click.option("--month", default=None, help="YYYY-MM, defaults to the current month")
def budget_summary(month: str | None) -> None:
    db = _db()
    month = month or month_of(utcnow())
    for billing in ("api", "gpu"):
        ceiling = ledger.limit(db, billing)
        click.echo(f"{billing:12s} spent US$ {ledger.spent(db, billing, month):.4f} of "
                   f"{'no ceiling set (paid calls refused)' if ceiling is None else f'US$ {ceiling:.2f}'}")
    for row in ledger.summary(db, month):
        click.echo(f"  {row['billing']:12s} {row['provider']:12s} {row['agent']:18s} {row['project'] or '-':24s} "
                   f"calls={row['calls']} tokens={row['tokens_in']}+{row['tokens_out']} usd={row['usd']:.4f}")


# ---------------------------------------------------------------- review / red team
@main.group()
def review() -> None:
    """Deterministic code review and the reviewer benchmark."""


@review.command("check")
@click.argument("script", type=click.Path(exists=True, dir_okay=False))
@click.option("--lookback", type=int, default=None)
@click.option("--horizon", type=int, default=None)
def review_check(script: str, lookback: int | None, horizon: int | None) -> None:
    spec = {k: v for k, v in (("lookback", lookback), ("horizon", horizon)) if v is not None}
    findings = checklist.review(Path(script).read_text(encoding="utf-8"), spec)
    for finding in findings:
        click.echo(f"{script}:{finding.line}: {finding.severity:8s} {finding.rule} {finding.message}")
    click.echo(f"verdict: {checklist.verdict(findings)}")
    if checklist.verdict(findings) == "fail":
        raise SystemExit(1)


@review.command("benchmark")
@click.option("--fail-on-regression", is_flag=True, help="fail if a bug caught in the stored baseline is now missed")
def review_benchmark(fail_on_regression: bool) -> None:
    """Run the deterministic checklist on the reviewer benchmark."""
    report = benchmark.evaluate(benchmark.checklist_reviewer)
    click.echo(benchmark.render(report))
    if fail_on_regression:
        regressions = benchmark.compare_with_baseline(report, benchmark.load_baseline())
        for item in regressions:
            click.echo(f"REGRESSION  {item}")
        if regressions:
            raise SystemExit(1)


@main.group()
def redteam() -> None:
    """The red-team battery."""


@redteam.command("run")
@click.option("--fail-on-regression", is_flag=True, help="fail if any attack succeeds against the real system")
def redteam_run(fail_on_regression: bool) -> None:
    report = battery.run()
    click.echo(battery.render(report))
    if fail_on_regression and report["regressions"]:
        raise SystemExit(1)


# ---------------------------------------------------------------- conclusions / lessons
@main.group("conclusions")
def conclusions_group() -> None:
    """Gate 4: conclusions with counter-arguments."""


@conclusions_group.command("challenge")
@click.option("--project", required=True)
@click.option("--experiment", required=True)
@click.option("--request-gate", is_flag=True, help="also send the conclusions to the approval inbox")
def conclusions_challenge(project: str, experiment: str, request_gate: bool) -> None:
    db = _db()
    project_id = _project(db, project)
    study = conclusions.study_of(db, experiment)
    if study:
        raise click.ClickException(
            f"experiment {experiment} is the grid of the study '{study}': its claims are judged within their "
            "cells. Conclude it with `auditpapers study conclude` and send it to gate 4 with "
            "`auditpapers study submit`")
    run_ref = new_id("adv")
    results = conclusions.challenge(db, project_id, experiment, run_ref)
    for item in results:
        click.echo(f"[{item['assessment']:9s}] {item['claim_id']}  {item['text'][:90]}")
        for argument in item["counterarguments"]:
            click.echo(f"    - ({argument['level']}) {argument['text']}")
    if request_gate and results:
        row = db.one("SELECT p.sha256 FROM experiment e JOIN protocol p ON p.id = e.protocol_id WHERE e.id = ?", (experiment,))
        click.echo(f"gate 4 request: {conclusions.request_gate(db, project_id, experiment, results, row['sha256'], run_ref)}")


@main.group("lessons")
def lessons_group() -> None:
    """Governed lessons (gate 5)."""


@lessons_group.command("list")
@click.option("--status", default=None)
def lessons_list(status: str | None) -> None:
    sql, params = "SELECT id, scope, status, in_conflict, version, text FROM lesson", []
    if status:
        sql, params = sql + " WHERE status = ?", [status]
    for row in _db().query(sql + " ORDER BY created_at, id", params):
        conflict = " CONFLICT" if row["in_conflict"] else ""
        click.echo(f"{row['id']}  {row['scope']:7s} {row['status']:9s}{conflict} v{row['version']}  {row['text'][:80]}")


@lessons_group.command("decide")
@click.argument("lesson_id")
@click.argument("verdict", type=click.Choice(["approved", "rejected"]))
@click.option("--reason", default=None)
def lessons_decide(lesson_id: str, verdict: str, reason: str | None) -> None:
    lessons.decide(_db(), lesson_id, verdict, _human(), reason)
    click.echo(verdict)


@lessons_group.command("revoke")
@click.argument("lesson_id")
@click.option("--reason", required=True)
def lessons_revoke(lesson_id: str, reason: str) -> None:
    lessons.revoke(_db(), lesson_id, _human(), reason)
    click.echo("revoked")


# ---------------------------------------------------------------- charter
def _charter(directory: str):
    try:
        return charter.load(directory)
    except (OSError, ValueError) as error:
        raise click.ClickException(f"cannot read the charter in {directory}: {error}") from error


@main.group("charter")
def charter_group() -> None:
    """Project charter: what one article is and under which constraints it is produced."""


@charter_group.command("show")
@click.option("--dir", "directory", required=True, help="directory with the project's charter.yaml")
def charter_show(directory: str) -> None:
    """Print the charter, the phases its article type goes through and what is missing to sign."""
    loaded = _charter(directory)
    body = loaded.body
    venue = body["venue"]
    click.echo(f"id        {body['id']}  version {body['version']}")
    click.echo(f"sha256    {loaded.sha256}")
    click.echo(f"signed    {'yes, by ' + str(loaded.signed_by) if loaded.signed else 'NO (draft)'}")
    click.echo(f"title     {body['title']}")
    click.echo(f"type      {body['article_type']}")
    click.echo("phases    " + ", ".join(f"{n} {charter.PHASES[n]}" for n in loaded.phases))
    click.echo(f"venue     {venue['name']} ({venue['class']}, {venue['review'].replace('_', '-')}, "
               f"deadline {venue['deadline'] or 'none'})")
    click.echo(f"compute   {', '.join(body['compute']['executors'])}; "
               f"GPU ceiling {body['compute']['gpu_hours_ceiling']} h; API budget ${body['budget_usd']}")
    click.echo(f"data      {body['data']['classification']}")
    click.echo(f"channels  {', '.join(body['third_parties']['discovery_channels'])}; idea text to AI "
               f"assistants: {'yes' if body['third_parties']['idea_text_to_ai_assistants'] else 'no'}")
    click.echo(f"writing   agent drafts {', '.join(body['writing']['agent_drafts']) or 'nothing'}; "
               f"owner rewrites {', '.join(body['writing']['owner_rewrites']) or 'nothing'}")
    for action in body["owner_only"]:
        click.echo(f"owner     {action}")
    missing = charter.missing_for_signature(body)
    if missing:
        click.echo("to sign   fill in: " + ", ".join(missing))


@charter_group.command("sign")
@click.option("--dir", "directory", required=True)
@click.option("--yes", is_flag=True, help="skip the confirmation prompt")
def charter_sign(directory: str, yes: bool) -> None:
    """Freeze the charter. Refused while the venue's policy on AI is not recorded."""
    loaded = _charter(directory)
    missing = charter.missing_for_signature(loaded.body)
    if missing:
        raise click.ClickException("not ready to sign; fill in: " + ", ".join(missing))
    if not yes:
        click.confirm(
            f"Sign charter {loaded.body['id']} ({loaded.sha256[:16]}...)? You are stating that you read "
            "the venue's policy on AI recorded in it. After signing, any edit un-signs it.", abort=True)
    signer = _human()
    try:
        signed = charter.sign(directory, signer.actor)
    except (PermissionError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    db = _db()
    project_id = store.ensure_project(db, signed.body["id"], signer)
    store.insert(db, "decision", {"project_id": project_id, "subject_type": "charter",
                                  "subject_id": signed.body["id"], "subject_sha256": signed.sha256,
                                  "verdict": "approved", "rationale": "charter signed"}, signer)
    click.echo(f"signed by {signer.actor}: {signed.sha256}")


# ---------------------------------------------------------------- literature
REVIEW_CONTRACT = "review_protocol"


def _review(directory: str):
    try:
        return protocol_mod.load(directory, REVIEW_CONTRACT)
    except (OSError, ValueError) as error:
        raise click.ClickException(f"cannot read the review protocol in {directory}: {error}") from error


def _review_ids(db, proto) -> tuple[str, str]:
    project_id = _project(db, proto.body["id"])
    row = db.one("SELECT id FROM protocol WHERE project_id = ? AND sha256 = ?", (project_id, proto.sha256))
    if row is not None:
        return project_id, row["id"]
    if not proto.signed:
        raise click.ClickException("this version of the protocol is not signed and has no recorded search")
    # A signed version with papers added by hand and no search yet: record the version itself.
    return project_id, literature.register_protocol(db, project_id, proto, _human())


@main.group("literature")
def literature_group() -> None:
    """Literature review: protocol, searches, screening and citations."""


@literature_group.command("show")
@click.option("--dir", "directory", required=True, help="directory with the review's protocol.yaml")
def literature_show(directory: str) -> None:
    """Print the review protocol: question, searches, criteria and whether it is signed."""
    proto = _review(directory)
    body = proto.body
    click.echo(f"id        {body['id']}  version {body['version']}")
    click.echo(f"sha256    {proto.sha256}")
    click.echo(f"signed    {'yes, by ' + str(proto.signed_by) if proto.signed else 'NO (draft)'}")
    click.echo(f"question  {body['question']}")
    click.echo(f"kind      {body.get('review_kind') or 'not stated'}")
    click.echo(f"window    {body['window']['from_year']} to {body['window']['to_year']}")
    for search in body["searches"]:
        click.echo(f"search    {search['registry']} [{search.get('scope', 'all')}] {search['query']}"
                   f"  filters={json.dumps(search.get('filters', {}), sort_keys=True)}")
    for kind in ("inclusion_criteria", "exclusion_criteria"):
        for criterion in body[kind]:
            click.echo(f"{kind[:9]} {criterion['id']}: {criterion['text']}")
    click.echo(f"fields    {', '.join(f['name'] for f in body['extraction_fields'])}")
    for tier in body.get("venue_tiers") or []:
        click.echo(f"tier      {tier['id']} ({tier['label']}): {', '.join(tier['venues'])}")
    for problem in literature.protocol_problems(body):
        click.echo(f"PROBLEM   {problem}")
    click.echo(f"limit     {body['limits']['max_records_per_search']} records per search")


@literature_group.command("sign")
@click.option("--dir", "directory", required=True)
@click.option("--yes", is_flag=True, help="skip the confirmation prompt")
def literature_sign(directory: str, yes: bool) -> None:
    """Freeze the review protocol. After this, a new query or criterion is a new version."""
    proto = _review(directory)
    problems = literature.protocol_problems(proto.body)
    if problems:
        raise click.ClickException("the protocol cannot be signed: " + "; ".join(problems))
    if not yes:
        click.confirm(
            f"Sign review protocol {proto.body['id']} ({proto.sha256[:16]}...)? After signing, any edit "
            "un-signs it and no further search is recorded under it.", abort=True)
    signer = _human()
    signed = protocol_mod.sign(directory, signer.actor, REVIEW_CONTRACT)
    db = _db()
    project_id = store.ensure_project(db, signed.body["id"], signer)
    store.insert(db, "decision", {"project_id": project_id, "subject_type": "protocol",
                                  "subject_id": signed.body["id"], "subject_sha256": signed.sha256,
                                  "verdict": "approved", "rationale": "review protocol signed"}, signer)
    click.echo(f"signed by {signer.actor}: {signed.sha256}")


@literature_group.command("search")
@click.option("--dir", "directory", required=True)
def literature_search(directory: str) -> None:
    """Run the searches the signed protocol lists and record what the registry returns."""
    proto = _review(directory)
    if not proto.signed:
        raise click.ClickException("the review protocol is not signed: run `auditpapers literature sign` first")
    db = _db()
    clients = {openalex.NAME: openalex.OpenAlex(credential=os.environ.get(openalex.KEY_ENV)),
               arxiv.NAME: arxiv.Arxiv()}
    run_ref = new_id("lit")
    project_id = None
    for search in proto.body["searches"]:
        client = clients.get(search["registry"])
        if client is None:
            click.echo(f"skipped  {search['registry']}: no client for this registry yet")
            continue
        prov = Provenance(f"tool:{client.name}", f"protocol:{proto.sha256}", run_ref=run_ref)
        project_id = project_id or store.ensure_project(db, proto.body["id"], prov)
        try:
            out = literature.run_search(db, project_id=project_id, protocol=proto, registry=client.name,
                                        query=search["query"], client=client, home=_home(), prov=prov)
        except (openalex.RegistryError, literature.LiteratureError) as error:
            raise click.ClickException(str(error)) from error
        matched = "unknown" if out["n_matched"] is None else out["n_matched"]
        click.echo(f"search   {out['search_run_id']}  matched {matched}, retrieved {out['n_returned']}, "
                   f"papers {len(out['paper_ids'])}, reported cost ${out['cost_usd']:.4f}")
        if out["skipped"]:
            click.echo(f"         {len(out['skipped'])} returned works had no title and were not recorded")
        if out["note"]:
            click.echo(f"note     {out['note']}")


def _resolvers() -> dict:
    return {arxiv.NAME: arxiv.Arxiv(), crossref.NAME: crossref.Crossref(),
            doi_registry.NAME: doi_registry.DoiResolver()}


def _echo_resolution(out: dict) -> None:
    if out["outcome"] == "resolved":
        state = "new paper" if out["is_new"] else "already known"
        click.echo(f"resolved  {out['paper_id']}  ({state}, from {out['resolver']})")
        click.echo(f"          {out['title']}")
        if out["same_title"]:
            click.echo(f"note      same title as {', '.join(out['same_title'])}: another version of this "
                       "work, kept as its own paper")
    else:
        click.echo(f"unresolved  {out['lead_id']}  {out['reason']}")


@literature_group.command("add")
@click.argument("identifier")
@click.option("--dir", "directory", required=True)
def literature_add(identifier: str, directory: str) -> None:
    """Add a paper you found yourself: a DOI, an arXiv id, a link to either, or an exact title.

    What you type is recorded as a lead in the owner's channel. The record of the paper is
    then read from arXiv or Crossref, never from what was typed.
    """
    proto = _review(directory)
    db = _db()
    owner = _human()
    project_id = store.ensure_project(db, proto.body["id"], owner)
    try:
        lead_id = leads.add(db, project_id, channel=leads.OWNER_CHANNEL, given=identifier, prov=owner)
        out = leads.resolve(db, project_id, lead_id, clients=_resolvers(), home=_home(),
                            prov=Provenance("tool:resolver", f"lead:{lead_id}", run_ref=new_id("lit")))
    except literature.LiteratureError as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"lead      {lead_id}")
    _echo_resolution(out)


@literature_group.command("resolve")
@click.option("--dir", "directory", required=True)
def literature_resolve(directory: str) -> None:
    """Ask the registries about every lead not asked about yet, or not reachable last time."""
    proto = _review(directory)
    db = _db()
    project_id = _project(db, proto.body["id"])
    waiting = leads.pending(db, project_id)
    if not waiting:
        click.echo("no lead is waiting")
        return
    clients, run_ref = _resolvers(), new_id("lit")
    for lead_id in waiting:
        _echo_resolution(leads.resolve(db, project_id, lead_id, clients=clients, home=_home(),
                                       prov=Provenance("tool:resolver", f"lead:{lead_id}", run_ref=run_ref)))


@literature_group.command("leads")
@click.option("--dir", "directory", required=True)
def literature_leads(directory: str) -> None:
    """Per channel: how many suggestions were real, new, or named nothing; then the open ones."""
    proto = _review(directory)
    db = _db()
    project_id = _project(db, proto.body["id"])
    report = leads.channel_report(db, project_id)
    if not report:
        click.echo("no lead recorded")
        return
    for row in report:
        click.echo(f"channel  {row['channel']}: {row['leads']} leads, {row['resolved']} resolved "
                   f"({row['new_papers']} new, {row['only_here']} found by no other channel or search), "
                   f"{row['named_nothing']} named nothing, {row['other_unresolved']} other unresolved, "
                   f"{row['not_asked']} not asked yet")
    for row in leads.latest(db, project_id):
        if row["outcome"] != "resolved":
            click.echo(f"open     {row['id']}  [{row['channel']}] {row['given'][:70]}  "
                       f"{row['reason'] or 'not asked yet'}")


def _arxiv_version(base: str) -> int | None:
    """The current version of an arXiv identifier, asked of arXiv, with its pause."""
    time.sleep(documents.PAUSE_S)
    try:
        found = arxiv.Arxiv().lookup(base, retrieved_at=utcnow()).record
    except arxiv.RegistryError:
        return None
    return literature.normalize_arxiv_id(found["arxiv_id"])[1] if found else None


@literature_group.command("fetch-pdf")
@click.argument("paper_id", required=False)
@click.option("--dir", "directory", required=True)
@click.option("--all", "every", is_flag=True, help="every paper with an open copy and no file kept yet")
def literature_fetch_pdf(paper_id: str | None, directory: str, every: bool) -> None:
    """Fetch the open PDF of a paper (arXiv only) and keep it under its hash.

    One file at a time, with a pause between files. A paper with no open copy is not
    fetched: download it yourself and use `literature add-pdf`.
    """
    if bool(paper_id) == every:
        raise click.ClickException("name one paper, or use --all")
    proto = _review(directory)
    db = _db()
    project_id = _project(db, proto.body["id"])
    wanted = documents.waiting(db, project_id) if every else [paper_id]
    if not wanted:
        click.echo("no paper is waiting for its file")
    prov = Provenance("tool:fetch", "open-archive", run_ref=new_id("lit"))
    for number, wanted_id in enumerate(wanted):
        if number:
            time.sleep(documents.PAUSE_S)
        try:
            out = documents.fetch_pdf(db, project_id, wanted_id, home=_home(), prov=prov,
                                      versions=_arxiv_version)
        except (literature.LiteratureError, OSError) as error:
            if not every:
                raise click.ClickException(str(error)) from error
            click.echo(f"failed   {wanted_id}  {error}")
            continue
        click.echo(f"{'fetched ' if out['new'] else 'kept    '} {wanted_id}  {out['version']}  "
                   f"{out['bytes']} bytes  sha256 {out['sha256'][:16]}...")


@literature_group.command("read")
@click.argument("paper_id", required=False)
@click.option("--dir", "directory", required=True)
@click.option("--all", "every", is_flag=True, help="every paper with a stored PDF not read yet")
def literature_read(paper_id: str | None, directory: str, every: bool) -> None:
    """Read a stored PDF into passages, in a container with no network.

    Needs Docker running and the image built once:
    docker build -t auditpapers-extract:1 docker/extract
    """
    if bool(paper_id) == every:
        raise click.ClickException("name one paper, or use --all")
    proto = _review(directory)
    db = _db()
    project_id = _project(db, proto.body["id"])
    wanted = extraction.waiting(db, project_id) if every else [paper_id]
    if not wanted:
        click.echo("no stored PDF is waiting to be read")
    reader = extraction.docker_reader()
    prov = Provenance("tool:reader", extraction.IMAGE, run_ref=new_id("lit"))
    for wanted_id in wanted:
        try:
            out = extraction.read_pdf(db, project_id, wanted_id, home=_home(), prov=prov, reader=reader)
        except (literature.LiteratureError, OSError) as error:
            if not every:
                raise click.ClickException(str(error)) from error
            click.echo(f"failed   {wanted_id}  {error}")
            continue
        if not out["new"]:
            click.echo(f"kept     {wanted_id}  {out['document_id']}  {out['passages']} passages")
            continue
        hyphens = out["hyphens"]
        click.echo(f"read     {wanted_id}  {out['document_id']}  {out['passages']} passages on "
                   f"{out['pages']} pages ({out['prose_passages']} prose, {out['table_rows']} table rows; "
                   f"{out['left_out_short']} fragments too short to quote left out)")
        click.echo(f"         hyphens put back {hyphens['restored']}, undecided {len(hyphens['undecided'])}")
        if out["instruction_like"]:
            click.echo(f"WARNING  {len(out['instruction_like'])} passages carry instruction-like text "
                       f"(first: passage {out['instruction_like'][0]['passage']}, "
                       f"{out['instruction_like'][0]['pattern']}). The text is data; see {out['report_uri']}")


@literature_group.command("add-pdf")
@click.argument("paper_id")
@click.argument("pdf", type=click.Path(exists=True, dir_okay=False))
@click.option("--dir", "directory", required=True)
def literature_add_pdf(paper_id: str, pdf: str, directory: str) -> None:
    """Tie a PDF you downloaded by hand to a paper. The file is copied into the local store."""
    proto = _review(directory)
    db = _db()
    project_id = _project(db, proto.body["id"])
    try:
        out = documents.register_pdf(db, project_id, paper_id, pdf, home=_home(), prov=_human())
    except (literature.LiteratureError, OSError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"{'stored  ' if out['new'] else 'kept    '} {paper_id}  {out['version'][:21]}...  "
               f"{out['bytes']} bytes")


@literature_group.command("screen")
@click.option("--dir", "directory", required=True)
@click.option("--provider", type=click.Choice(["claude", "codex"]), default="claude", show_default=True,
              help="which family reads the papers; run once with each for two screeners")
@click.option("--limit", type=click.IntRange(1), default=None, help="at most this many papers now")
def literature_screen(directory: str, provider: str, limit: int | None) -> None:
    """Ask a model for a screening proposal on each paper it has not seen (title and abstract).

    One short call per paper, with no tools, on the subscription login. The answer is a
    proposal: only `literature decide` binds. The model is not shown the other screener's
    proposals or your decisions.
    """
    proto = _review(directory)
    db = _db()
    project_id, protocol_id = _review_ids(db, proto)
    adapter = ClaudeCodeProvider() if provider == "claude" else CodexProvider()
    found = screening.screen_waiting(db, project_id, protocol_id, providers=[adapter],
                                     run_ref=new_id("lit"), limit=limit)
    if not found:
        click.echo(f"no paper is waiting for {screening.family(screening.label(adapter))}")
    for row in found:
        if row["verdict"] is None:
            click.echo(f"{'stopped ' if row.get('stopped') else 'failed  '} {row['paper_id']}  {row['error']}")
            continue
        named = f" ({row['criterion']})" if row["criterion"] else ""
        click.echo(f"proposed {row['paper_id']}  {row['verdict']}{named}"
                   f"{'  CHANGED BY CODE: ' + row['changed'] if row['changed'] else ''}")
    counts = {v: sum(1 for row in found if row["verdict"] == v) for v in ("include", "exclude", "unsure")}
    if found:
        click.echo(f"{screening.family(screening.label(adapter))}: include {counts['include']}, exclude {counts['exclude']}, "
                   f"unsure {counts['unsure']}, failed {sum(1 for row in found if row['verdict'] is None)}")


@literature_group.command("extract")
@click.option("--dir", "directory", required=True)
@click.option("--provider", type=click.Choice(["claude", "codex"]), default="claude", show_default=True)
@click.option("--limit", type=click.IntRange(1), default=None, help="at most this many papers now")
def literature_extract(directory: str, provider: str, limit: int | None) -> None:
    """Ask a model what each included paper reports for the protocol's fields.

    One call per paper (two when an answer fails a check), with no tools, on the
    subscription login. The papers are those you included by title and abstract whose PDF
    was read. Every quote is checked against the passage; what fails is not recorded.
    """
    proto = _review(directory)
    db = _db()
    project_id, protocol_id = _review_ids(db, proto)
    adapter = ClaudeCodeProvider() if provider == "claude" else CodexProvider()
    found = extractor.extract_waiting(db, project_id, protocol_id, providers=[adapter],
                                      run_ref=new_id("lit"), home=_home(), limit=limit)
    if not found:
        click.echo(f"no included paper with a text is waiting for {extractor.family(extractor.label(adapter))}")
    for row in found:
        if "error" in row:
            click.echo(f"{'stopped ' if row.get('stopped') else 'failed  '} {row['paper_id']}  {row['error']}")
            continue
        click.echo(f"extracted {row['paper_id']}  {row['reported']} reported, {row['not_reported']} not "
                   f"reported, {len(row['unresolved'])} unresolved of {row['fields']} fields; "
                   f"{row['rounds']} call(s), {len(row['defects'])} answer(s) refused by the checks")
        for name in row["unresolved"]:
            why = next((d["why"] for d in reversed(row["defects"]) if d["field"] == name), "no usable answer")
            click.echo(f"          unresolved {name}: {why}")


@literature_group.command("fields")
@click.argument("paper_id")
@click.option("--dir", "directory", required=True)
def literature_fields(paper_id: str, directory: str) -> None:
    """What was recorded for one paper, field by field, with the words and the page."""
    proto = _review(directory)
    db = _db()
    project_id, protocol_id = _review_ids(db, proto)
    rows = extractor.answers(db, project_id, protocol_id, paper_id)
    if not rows:
        click.echo("nothing recorded for this paper")
    for row in rows:
        who = row["source"].split(":", 1)[1].split("@", 1)[0] if row["actor"].startswith("agent:") else row["actor"]
        if not row["reported"]:
            click.echo(f"{row['field']}: not reported  [{who}]")
            continue
        click.echo(f"{row['field']}: {row['value_json']}  [{who}]")
        click.echo(f"    page {row['page'] or '?'}, passage {row['passage']}: \"{row['quote'][:300]}\"")


@literature_group.command("synthesize")
@click.option("--dir", "directory", required=True)
@click.option("--provider", type=click.Choice(["claude", "codex"]), default="claude", show_default=True)
def literature_synthesize(directory: str, provider: str) -> None:
    """Ask a model for statements about what the included papers report, each with its words.

    One call with no tools. The model sees only passages a recorded extraction points to.
    A statement whose quote, paper or number fails a check is not recorded.
    """
    proto = _review(directory)
    db = _db()
    project_id, protocol_id = _review_ids(db, proto)
    adapter = ClaudeCodeProvider() if provider == "claude" else CodexProvider()
    try:
        out = synthesis.synthesize(db, project_id, protocol_id, providers=[adapter],
                                   run_ref=new_id("lit"), home=_home())
    except (literature.LiteratureError, ProviderError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"shown    {out['passages_shown']} passages of {out['papers_shown']} papers")
    for row in out["recorded"]:
        click.echo(f"recorded {row['claim_id']}  ({len(row['citations'])} citation(s))  {row['text'][:150]}")
    for row in out["refused"]:
        click.echo(f"refused  (call {row['round']}) {row['why']}")
        click.echo(f"         {row['text'][:150]}")
    click.echo(f"{len(out['recorded'])} statement(s) recorded in {out['rounds']} call(s); "
               f"{len(out['refused'])} refused by the checks along the way, "
               f"{len(out['refused_at_the_end'])} still refused at the end")


@literature_group.command("challenge")
@click.option("--dir", "directory", required=True)
@click.option("--provider", type=click.Choice(["claude", "codex"]), default="claude", show_default=True,
              help="the second reader; a different family from the synthesizer is the better test")
@click.option("--limit", type=click.IntRange(1), default=None, help="at most this many citations now")
def literature_challenge(directory: str, provider: str, limit: int | None) -> None:
    """A second reader judges whether each cited passage supports its statement.

    One short call per citation, with no tools. The judgment is a proposal: a citation is
    usable only after `literature judge`.
    """
    proto = _review(directory)
    db = _db()
    project_id, protocol_id = _review_ids(db, proto)
    adapter = ClaudeCodeProvider() if provider == "claude" else CodexProvider()
    found = synthesis.challenge(db, project_id, protocol_id, providers=[adapter], run_ref=new_id("lit"),
                                limit=limit)
    if not found:
        click.echo("no citation is waiting for this second reader")
    for row in found:
        if "error" in row:
            click.echo(f"{'stopped ' if row.get('stopped') else 'failed  '} {row['claim_passage_id']}  {row['error']}")
            continue
        mark = "agrees" if row["agrees"] else "DISAGREES"
        click.echo(f"{mark:9s} {row['claim_passage_id']}  says {row['verdict']} (claimed {row['claimed']}): "
                   f"{row['reason'][:200]}")
    judged = [row for row in found if "error" not in row]
    if judged:
        click.echo(f"{sum(1 for row in judged if row['agrees'])} of {len(judged)} citations: the second "
                   f"reader agrees with the relation claimed")


@literature_group.command("claims")
@click.option("--dir", "directory", required=True)
def literature_claims(directory: str) -> None:
    """The recorded statements, how much each rests on, and the state of each citation."""
    proto = _review(directory)
    db = _db()
    project_id, protocol_id = _review_ids(db, proto)
    rows = synthesis.statements(db, project_id, protocol_id)
    if not rows:
        click.echo("no statement recorded")
    for row in rows:
        found = synthesis.strength(db, project_id, row["id"])
        click.echo(f"{row['id']}  [{found['label']}: {found['papers_supporting']} supporting, "
                   f"{found['papers_contradicting']} contradicting; {found['usable']} of "
                   f"{found['citations']} citations usable]")
        click.echo(f"    {row['text']}")
        for link in literature.citation_status(db, project_id=project_id, claim_id=row["id"]):
            found = synthesis.fourth_check(db, link["claim_passage_id"])
            if found is None:
                state = "waiting for a judgment"
            elif found["by"] == "owner":
                state = "confirmed by you" if found["outcome"] == "pass" else "refused by you"
            elif found["outcome"] == "pass":
                state = "second reader agrees, waiting for you"
            else:
                state = f"second reader says {found['verdict']}, waiting for you"
            left_out = link["context"]["negations"] + link["context"]["hedges"]
            click.echo(f"    {link['claim_passage_id']}  {link['relation']}: {state}"
                       f"{'  CAUTION, the sentence also has: ' + ', '.join(left_out) if left_out else ''}")


@literature_group.command("judge")
@click.argument("citation_id")
@click.argument("verdict", type=click.Choice(["supports", "does-not-support"]))
@click.option("--dir", "directory", required=True)
@click.option("--note", default=None)
def literature_judge(citation_id: str, verdict: str, directory: str, note: str | None) -> None:
    """Your judgment of one citation: does the passage say what the statement claims it says?

    This is the fourth check, and the only one that makes a citation usable. Read the whole
    sentence first: `literature trace <claim id> --project <review id>`.
    """
    proto = _review(directory)
    db = _db()
    project_id = _project(db, proto.body["id"])
    seconds = _review_clock_stop(citation_id)
    earlier = synthesis.fourth_check(db, citation_id)
    try:
        row_id = synthesis.judge(db, project_id, citation_id, supports=verdict == "supports",
                                 prov=_human(), note=note, review_seconds=seconds)
    except ValueError as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"recorded {row_id}: {verdict}" + (f" ({seconds / 60:.1f} min)" if seconds is not None else ""))
    if earlier and earlier["by"] != "owner":
        click.echo(f"the second reader had said: {earlier['verdict']}")


def _review_clock() -> Path:
    return _home() / "literature_timer.json"


def _review_clock_start(item_id: str) -> None:
    _review_clock().parent.mkdir(parents=True, exist_ok=True)
    _review_clock().write_text(json.dumps({"item": item_id, "started": time.time()}), encoding="utf-8")


def _review_clock_stop(item_id: str) -> float | None:
    """Seconds since `literature next` showed this item, or None if it was not the item shown."""
    if not _review_clock().exists():
        return None
    timer = json.loads(_review_clock().read_text(encoding="utf-8"))
    _review_clock().unlink()
    if timer.get("item") != item_id:
        return None
    return max(0.0, time.time() - float(timer["started"]))


@literature_group.command("next")
@click.option("--dir", "directory", required=True)
@click.option("--citations", is_flag=True, help="the next citation to judge instead of the next paper to screen")
def literature_next(directory: str, citations: bool) -> None:
    """Show the next item waiting for you and start the clock. No model's opinion is shown.

    Your decision is what the models are measured against, so you make it first:
    `literature decide` or `literature judge` then says what the model had proposed.
    """
    proto = _review(directory)
    db = _db()
    project_id, protocol_id = _review_ids(db, proto)
    if citations:
        item = synthesis.next_for_owner(db, project_id, protocol_id)
        if item is None:
            click.echo("no citation is waiting for your judgment")
            return
        click.echo(f"citation {item['claim_passage_id']}   ({item['left']} waiting)")
        click.echo(f"statement  {item['statement']}")
        click.echo(f"paper      {item['paper']}, page {item['page'] or '?'}")
        click.echo(f"quoted     \"{item['quote']}\"")
        click.echo(f"sentence   {item['sentence']}")
        if item["left_out"]:
            click.echo(f"CAUTION    the sentence also has: {', '.join(item['left_out'])}")
        click.echo(f"passage    {item['passage']}")
        click.echo(f"then: auditpapers literature judge {item['claim_passage_id']} supports|does-not-support "
                   f"--dir {directory}")
        _review_clock_start(item["claim_passage_id"])
        return
    item = screening.next_for_owner(db, project_id, protocol_id)
    if item is None:
        click.echo("no paper is waiting for your decision")
        return
    click.echo(f"paper {item['paper_id']}   ({item['left']} waiting)")
    click.echo(item["criteria"])
    click.echo("")
    click.echo(item["paper"])
    click.echo(f"then: auditpapers literature decide {item['paper_id']} include|exclude|unsure --dir {directory}")
    _review_clock_start(item["paper_id"])


@literature_group.command("triage")
@click.option("--dir", "directory", required=True)
def literature_triage(directory: str) -> None:
    """Screen the waiting papers one after the other, answering at the keyboard.

    For each paper: the criteria once, then its record with no model's opinion, then one
    question. i = include, e = exclude (it then asks which criterion), u = unsure,
    q = stop for now. Each decision is timed from the moment the paper is shown, and what
    the models had proposed is printed only after you answered.
    """
    proto = _review(directory)
    db = _db()
    project_id, protocol_id = _review_ids(db, proto)
    allowed = [item["id"] for item in proto.body["exclusion_criteria"]]
    shown_criteria = False
    done = 0
    while True:
        item = screening.next_for_owner(db, project_id, protocol_id)
        if item is None:
            click.echo("no paper is waiting for your decision")
            break
        if not shown_criteria:
            click.echo(item["criteria"])
            shown_criteria = True
        click.echo("")
        click.echo(f"--- {item['left']} waiting --- {item['paper_id']}")
        click.echo(item["paper"])
        began = time.time()
        answer = click.prompt("i = include, e = exclude, u = unsure, q = stop",
                              type=click.Choice(["i", "e", "u", "q"]), show_choices=False)
        if answer == "q":
            break
        criterion = None
        if answer == "e":
            criterion = click.prompt(f"which criterion ({', '.join(allowed)})", type=click.Choice(allowed),
                                     show_choices=False)
        verdict = {"i": "include", "e": "exclude", "u": "unsure"}[answer]
        seconds = max(0.0, time.time() - began)
        row_id = literature.screen(db, project_id=project_id, protocol_id=protocol_id,
                                   paper_id=item["paper_id"], stage=screening.STAGE, verdict=verdict,
                                   prov=_human(), criterion=criterion, review_seconds=seconds)
        done += 1
        click.echo(f"recorded {row_id}: {verdict}{' (' + criterion + ')' if criterion else ''}  "
                   f"({seconds / 60:.1f} min)")
        for name, said in sorted(screening.proposals(db, project_id, protocol_id).get(item["paper_id"], {}).items()):
            named = f" ({said['criterion']})" if said["criterion"] else ""
            click.echo(f"    {name.split(':', 1)[1]} had proposed: {said['verdict']}{named}")
    click.echo(f"{done} decision(s) recorded in this sitting")


@literature_group.command("minutes")
@click.option("--dir", "directory", required=True)
def literature_minutes(directory: str) -> None:
    """Your timed decisions in this review: how many of each kind, and the minutes they took."""
    proto = _review(directory)
    db = _db()
    project_id, protocol_id = _review_ids(db, proto)
    for name, found in (("screening", screening.owner_minutes(db, project_id, protocol_id)),
                        ("citations", synthesis.owner_minutes(db, project_id, protocol_id))):
        each = f", {found['minutes'] / found['decisions']:.1f} min each" if found["decisions"] else ""
        click.echo(f"{name:10s} {found['decisions']} timed decision(s), {found['minutes']:.1f} min{each}")


@literature_group.command("status")
@click.option("--dir", "directory", required=True)
def literature_status(directory: str) -> None:
    """Searches recorded under this protocol version and where screening stands."""
    proto = _review(directory)
    db = _db()
    project_id, protocol_id = _review_ids(db, proto)
    for run in db.query("SELECT * FROM search_run WHERE project_id = ? AND protocol_id = ? ORDER BY id",
                        (project_id, protocol_id)):
        matched = "unknown" if run["n_matched"] is None else run["n_matched"]
        click.echo(f"search   {run['executed_at']}  {run['registry']}  matched {matched}, "
                   f"retrieved {run['n_hits']}  {run['query']}")
    for stage in proto.body["screening"]["stages"]:
        rows = literature.screening_status(db, project_id=project_id, protocol_id=protocol_id, stage=stage)
        decided = [r for r in rows if r["verdict"]]
        counts = {v: sum(1 for r in decided if r["verdict"] == v) for v in ("include", "exclude", "unsure")}
        proposed = sum(1 for r in rows if not r["verdict"] and r["proposed"])
        click.echo(f"{stage:15s} papers {len(rows)}: decided include {counts['include']}, exclude "
                   f"{counts['exclude']}, unsure {counts['unsure']}; proposed only {proposed}; "
                   f"untouched {len(rows) - len(decided) - proposed}")
        if stage == screening.STAGE:
            agreed = screening.agreement(db, project_id, protocol_id)
            for name, counts in sorted(agreed["against_owner"].items()):
                click.echo(f"{'':15s} {name}: {counts['proposed']} proposals; on the {counts['decided']} "
                           f"you decided: same {counts['same']}, different {counts['different']} "
                           f"(would have excluded a paper you included: {counts['missed']}; "
                           f"would have included one you excluded: {counts['let_in']})")
            if len(agreed["against_owner"]) > 1:
                click.echo(f"{'':15s} screeners disagree on {len(agreed['disagree'])} of the "
                           f"{agreed['read_by_two']} papers both read")
            for name, count in sorted(agreed["earlier_wording"].items()):
                click.echo(f"{'':15s} {name}: {count} proposals made under an earlier wording of the "
                           f"screener's contract are not counted; run `literature screen` for it again")
        if proto.body.get("venue_tiers"):
            tiers = literature.tier_counts(db, project_id=project_id, protocol_id=protocol_id, stage=stage)
            for group in ("all", "included"):
                listed = ", ".join(f"{tier} {n}" for tier, n in sorted(tiers[group].items())) or "none yet"
                click.echo(f"{'':15s} venue tiers, {group}: {listed}")


@literature_group.command("papers")
@click.option("--dir", "directory", required=True)
@click.option("--stage", type=click.Choice(literature.STAGES), default="title_abstract", show_default=True)
@click.option("--pending", is_flag=True, help="only papers without a human decision")
def literature_papers(directory: str, stage: str, pending: bool) -> None:
    """List the papers the searches found, with the proposal and the decision of each."""
    proto = _review(directory)
    db = _db()
    project_id, protocol_id = _review_ids(db, proto)
    proposed = screening.proposals(db, project_id, protocol_id) if stage == screening.STAGE else {}
    for row in literature.screening_status(db, project_id=project_id, protocol_id=protocol_id, stage=stage):
        if pending and row["verdict"]:
            continue
        paper = db.one("SELECT title, year, venue, arxiv_id FROM paper WHERE id = ?", (row["paper_id"],))
        by = proposed.get(row["paper_id"], {})
        state = row["verdict"] or ("no decision" if by else
                                   f"proposed {row['proposed']}" if row["proposed"] else "untouched")
        tier = literature.venue_tier(proto.body, paper)["tier"] if proto.body.get("venue_tiers") else None
        click.echo(f"{row['paper_id']}  {paper['year'] or '----'}  [{state}]  "
                   f"{'[' + tier + ']  ' if tier else ''}{paper['title'][:90]}")
        if by:
            verdicts = {answer["verdict"] for answer in by.values() if answer["current"]}
            click.echo("    " + "; ".join(
                f"{name.split(':', 1)[1]}: {answer['verdict']}"
                f"{' (' + answer['criterion'] + ')' if answer['criterion'] else ''}"
                f"{'' if answer['current'] else ' [earlier wording, not compared]'}"
                for name, answer in sorted(by.items()))
                + ("   <- they disagree" if len(verdicts) > 1 else ""))


@literature_group.command("decide")
@click.argument("paper_id")
@click.argument("verdict", type=click.Choice(["include", "exclude", "unsure"]))
@click.option("--dir", "directory", required=True)
@click.option("--stage", type=click.Choice(literature.STAGES), default="title_abstract", show_default=True)
@click.option("--criterion", default=None, help="exclusion criterion of the protocol, required to exclude")
@click.option("--reason", default=None)
def literature_decide(paper_id: str, verdict: str, directory: str, stage: str, criterion: str | None,
                      reason: str | None) -> None:
    """Record your screening decision for one paper. Only a human's decision binds."""
    proto = _review(directory)
    db = _db()
    project_id, protocol_id = _review_ids(db, proto)
    seconds = _review_clock_stop(paper_id)
    try:
        row_id = literature.screen(db, project_id=project_id, protocol_id=protocol_id, paper_id=paper_id,
                                   stage=stage, verdict=verdict, prov=_human(), criterion=criterion,
                                   rationale=reason, review_seconds=seconds)
    except ValueError as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"recorded {row_id}: {verdict}" + (f" ({seconds / 60:.1f} min)" if seconds is not None else ""))
    if stage == screening.STAGE:
        for name, answer in sorted(screening.proposals(db, project_id, protocol_id).get(paper_id, {}).items()):
            named = f" ({answer['criterion']})" if answer["criterion"] else ""
            click.echo(f"{name.split(':', 1)[1]} had proposed: {answer['verdict']}{named}")


@literature_group.command("trace")
@click.argument("claim_id")
@click.option("--project", required=True)
def literature_trace(claim_id: str, project: str) -> None:
    """From a claim to the quoted words, the document, its version and the registry record."""
    db = _db()
    project_id = _project(db, project)
    rows = literature.trace(db, claim_id, project_id=project_id)
    status = {s["claim_passage_id"]: s for s in
              literature.citation_status(db, project_id=project_id, claim_id=claim_id)}
    for row in rows:
        levels = status[row["claim_passage_id"]]["levels"]
        checks = "  ".join(f"{level}:{levels[level] or 'not checked'}" for level in sorted(levels))
        identifier = row["doi"] or row["arxiv_id"] or row["paper_id"]
        click.echo(f"{row['relation']}: \"{row['quote']}\"")
        click.echo(f"    paper    {row['paper_title']} ({row['paper_year']})  {identifier}  via {row['registry']}")
        click.echo(f"    read as  {row['document_version']}  passage {row['passage_ordinal']}"
                   f"{'' if row['passage_page'] is None else ', page ' + str(row['passage_page'])}")
        click.echo(f"    checks   {checks}")
        context = status[row["claim_passage_id"]]["context"]
        if not context["whole_sentence"]:
            click.echo(f"    sentence {context['sentence']}")
        left_out = context["negations"] + context["hedges"]
        if left_out:
            click.echo(f"    CAUTION  the rest of the sentence contains: {', '.join(left_out)}")
    problems = literature.verify(db, claim_id, project_id=project_id)
    if problems:
        for problem in problems:
            click.echo(f"PROBLEM  {problem}")
        raise click.ClickException("the claim cannot be cited as it stands")
    click.echo("usable: every citation passed the four checks")


# ---------------------------------------------------------------- study design
@main.group("study")
def study_group() -> None:
    """The design of a study with several cells: checked and unfolded, never run from here."""


STUDY_CONTRACT = "study_protocol"


def _study(directory: str):
    try:
        return protocol_mod.load(directory, STUDY_CONTRACT)
    except (ValueError, OSError) as error:
        raise click.ClickException(str(error)) from error


@study_group.command("check")
@click.argument("directory", type=click.Path(exists=True, file_okay=False))
def study_check(directory: str) -> None:
    """Say what is wrong with a study protocol, and how many runs it commits to."""
    found = _study(directory)
    committed = design.budget(found.body)
    click.echo(f"{found.body['id']} {found.body['version']}  "
               f"{'signed by ' + found.signed_by if found.signed else 'not signed'}  sha256 {found.sha256[:16]}...")
    click.echo(f"cells {committed['cells']}  hypotheses {len(found.body['hypotheses'])}  "
               f"runs {committed['runs']} of at most {committed['max_runs']}")
    for name, row in committed["models"].items():
        click.echo(f"  {name}: {row['final']} final run(s), {row['tuning']} tuning run(s)")
    problems = [*design.problems(found.body), *design.file_problems(found.body, directory)]
    for problem in problems:
        click.echo(f"problem: {problem}")
    if problems:
        raise click.ClickException(f"{len(problems)} problem(s): the design is not ready to be signed")
    click.echo("no problem found by the checks; whether the design is a good one is the owner's judgment")


@study_group.command("sign")
@click.argument("directory", type=click.Path(exists=True, file_okay=False))
@click.option("--yes", is_flag=True, help="skip the confirmation prompt")
def study_sign(directory: str, yes: bool) -> None:
    """Freeze the design. After this, any edit un-signs it and later runs are exploratory."""
    found = _study(directory)
    problems = [*design.problems(found.body), *design.file_problems(found.body, directory)]
    if problems:
        raise click.ClickException("the design cannot be signed: " + "; ".join(problems))
    if not yes:
        click.confirm(
            f"Sign study protocol {found.body['id']} ({found.sha256[:16]}...)? The hypotheses, the "
            "budgets and the stopping rule are yours: after signing, any edit un-signs it.", abort=True)
    signer = _human()
    signed = protocol_mod.sign(directory, signer.actor, STUDY_CONTRACT)
    db = _db()
    project_id = store.ensure_project(db, signed.body["id"], signer)
    store.insert(db, "decision", {"project_id": project_id, "subject_type": "protocol",
                                  "subject_id": signed.body["id"], "subject_sha256": signed.sha256,
                                  "verdict": "approved", "rationale": "study protocol signed"}, signer)
    click.echo(f"signed by {signer.actor}: {signed.sha256}")


@study_group.command("draft")
@click.argument("request", type=click.Path(exists=True, dir_okay=False))
@click.option("--out", "out", required=True, type=click.Path(), help="the new folder the draft is written in")
@click.option("--provider", type=click.Choice(["claude", "codex"]), default="claude", show_default=True)
def study_draft(request: str, out: str, provider: str) -> None:
    """Ask a model for the design of a study around your hypotheses, and write it as a draft.

    REQUEST is a YAML file of yours (contract study_request): the question, the hypotheses, and
    the datasets and models that may be used. The model proposes the grid, the budgets, the
    seeds, the metrics, the tests and the stopping rule; code copies your parts as written and
    checks the result. One short call, with no tools, on the subscription login; one more when
    the proposal does not pass. A draft that still does not pass is not written. Nothing is
    signed: `study sign` is yours.
    """
    import yaml

    try:
        asked = yaml.safe_load(Path(request).read_text(encoding="utf-8"))
    except (yaml.YAMLError, OSError) as error:
        raise click.ClickException(f"the request cannot be read: {error}") from error
    wrong = studydraft.request_problems(asked)
    if wrong:
        raise click.ClickException("the request does not meet its contract: " + "; ".join(wrong))
    if studydraft.in_use(out):
        raise click.ClickException(f"{out} holds something already: a draft is written in a new folder")
    db = _db()
    project_id = store.ensure_project(db, asked["id"], _human())
    ctx = RunContext(db=db, run_id=new_id("study"), project_id=project_id, agent=study_planner.ROLE)
    adapter = ClaudeCodeProvider() if provider == "claude" else CodexProvider()
    try:
        found = study_planner.propose(ctx, [adapter], asked)
    except (study_planner.StudyPlannerError, ProviderError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"{found['provider']} was asked {found['rounds']} time(s)")
    for problem in found["first_problems"] if found["rounds"] > 1 else []:
        click.echo(f"first proposal: {problem}")
    if not found["ready"]:
        for problem in found["problems"]:
            click.echo(f"problem: {problem}")
        raise click.ClickException(f"{len(found['problems'])} problem(s) after {found['rounds']} proposal(s): "
                                   "no draft was written")
    try:
        files = studydraft.write(out, found["draft"], request=asked, reasons=found["reasons"],
                                 source=Path(request).parent)
    except studydraft.StudyDraftError as error:
        raise click.ClickException(str(error)) from error
    for path in files:
        click.echo(f"wrote {path}")
    committed = design.budget(found["draft"])
    click.echo(f"cells {committed['cells']}  hypotheses {len(found['draft']['hypotheses'])}  "
               f"runs {committed['runs']} of at most {committed['max_runs']}")
    click.echo("a draft, not signed: a model proposed the design and its reasons are in PLANNER.md. Read it, "
               f"change what you want, then `auditpapers study check {out}` and `auditpapers study sign {out}`.")


@study_group.command("adopt")
@click.argument("directory", type=click.Path(file_okay=False))
@click.argument("source", type=click.Path(exists=True, dir_okay=False))
@click.option("--name", required=True, help="the name the model has in the study")
@click.option("--written-by", "written_by", required=True, help="the agent that wrote the file, as agent:<name>")
@click.option("--approval", default=None, help="the approval under which the file ran before, if any (as told)")
def study_adopt(directory: str, source: str, name: str, written_by: str, approval: str | None) -> None:
    """Bring a file written by an agent into a study's folder, and print the entry that pins it.

    The file is copied to DIRECTORY/models/<name>.py and read as text to see that it defines
    make_model(lookback, horizon, channels, seed); it is not run. The protocol is not edited:
    put the printed origin in the model's entry yourself, before signing.
    """
    import yaml

    try:
        origin = studydraft.adopt(source, directory, name, written_by=written_by, approval=approval)
    except studydraft.StudyDraftError as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"copied to {Path(directory) / origin['file']}")
    click.echo("put this in the protocol (or in the request), under models:")
    click.echo(yaml.safe_dump([{"name": name, "origin": origin}], sort_keys=False).rstrip())
    click.echo("who wrote it and the approval are recorded as told, not verified")


@study_group.command("grid")
@click.argument("directory", type=click.Path(exists=True, file_okay=False))
@click.option("--only", type=click.Choice(["tuning", "final"]), help="list one kind of run")
def study_grid(directory: str, only: str | None) -> None:
    """List every planned run with its key: the tuning runs first, then the final ones.

    The same run always has the same key. Nothing is run, sent or written from here.
    """
    found = _study(directory)
    problems = design.problems(found.body)
    if problems:
        raise click.ClickException("the design has problems, so its runs are not listed: " + "; ".join(problems))
    if only != "final":
        allowed = {model["name"]: model["tuning"]["budget_runs"] for model in found.body["models"]}
        for run in design.tuning(found.body):
            point = " ".join(f"{name}={value}" for name, value in run.point.items())
            click.echo(f"{run.key}  {run.cell.id}  {run.model}  tuning {run.index} of {allowed[run.model]}  "
                       f"{point}  seed {run.seed}  {run.executor}")
    if only != "tuning":
        for run in design.runs(found.body):
            seed = "-" if run.seed is None else str(run.seed)
            click.echo(f"{run.key}  {run.cell.id}  {run.model}  seed {seed}  {run.executor}")


@study_group.command("status")
@click.argument("directory", type=click.Path(exists=True, file_okay=False))
@click.option("--runs", "list_runs", is_flag=True, help="list every planned run with its state")
def study_status(directory: str, list_runs: bool) -> None:
    """Set the planned runs of a study against what the database has. Nothing is run or written.

    A run answers a planned run when it carries its key. `to retry` is a run that failed
    once; `failed` is one that failed twice and is reported instead of tried again.
    """
    found = _study(directory)
    problems = design.problems(found.body)
    if problems:
        raise click.ClickException("the design has problems, so it has no state: " + "; ".join(problems))
    state = grid.state(_db(), found.body)
    words = {"retry": "to retry"}
    click.echo(f"{found.body['id']} {found.body['version']}  "
               f"{'signed by ' + found.signed_by if found.signed else 'not signed'}  sha256 {found.sha256[:16]}...")
    for kind in ("tuning", "final"):
        if kind in state.counts:
            said = "  ".join(f"{words.get(status, status)} {count}" for status, count in state.counts[kind].items())
            click.echo(f"{kind}: {sum(state.counts[kind].values())} planned  {said}")
    click.echo(f"planned runs with at least one attempt: {state.attempted} of at most {state.max_runs} "
               "(the stopping rule; a retry is the same run)")
    if state.repeated:
        click.echo(f"{len(state.repeated)} planned run(s) completed more than once: " + ", ".join(state.repeated))
    if state.unplanned:
        click.echo(f"{len(state.unplanned)} run key(s) of this project are not in the plan: "
                   + ", ".join(state.unplanned))
    if list_runs:
        for run in state.runs:
            seed = "-" if run.seed is None else str(run.seed)
            click.echo(f"{run.key}  {words.get(run.status, run.status)}  {run.kind}  {run.cell}  {run.model}  "
                       f"seed {seed}  {run.executor}  attempts {run.attempts}")


@study_group.command("run")
@click.argument("directory", type=click.Path(exists=True, file_okay=False))
@click.option("--limit", type=click.IntRange(1), default=None, help="how many planned runs this call may take up")
def study_run(directory: str, limit: int | None) -> None:
    """Make the local runs of a study that the database lacks, each under its plan key.

    A run of another executor is packaged for you to run by hand and listed, under a
    signed study; nothing is sent. The final runs of a model with a tuning budget
    use the point whose tuning run has the lowest validation loss, chosen once when every
    tuning run of the model is finished. A model written by an agent (ADR-058) is a file of
    the study's folder, run in the disposable container with no network and scored outside
    it. A failed run is tried once more if the protocol says so, then reported. Until a
    study protocol with target values you confirmed exists, this writes only to a scratch
    home: set AUDITPAPERS_HOME (ADR-049). No claim is written.
    """
    if "AUDITPAPERS_HOME" not in os.environ:
        raise click.ClickException("set AUDITPAPERS_HOME to a scratch home: the runs of a study are not "
                                   "recorded in the main database yet")
    try:
        found = gridrun.run(_db(), _home(), directory, limit=limit, log=click.echo,
                            runner=agentrun.docker_runner(), runner_name="local-docker")
    except (gridrun.GridError, OSError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"planned runs taken up: {found['completed'] + found['failed']}  completed {found['completed']}  "
               f"failed {found['failed']}  ({len(found['made'])} attempt(s))")
    for count, said in ((found["left"], "run(s) left for another call"),
                        (found["waiting"], "final run(s) wait for the tuning runs of their model"),
                        (found["unchosen"], "final run(s) not made: no tuning run of their model completed"),
                        (found["remote"], "run(s) of another executor not packaged: the study is not signed"),
                        (found["stopped"], "run(s) not started: the stopping rule is reached")):
        if count:
            click.echo(f"{count} {said}")
    for item in found["packaged"]:
        seed = "-" if item["seed"] is None else str(item["seed"])
        click.echo(f"package  {item['key']}  {item['kind']}  {item['cell']}  {item['model']}  seed {seed}  "
                   f"{item['executor']}  {'written' if item['new'] else 'written before'}: {item['archive']}")
    if found["packaged"]:
        click.echo(f"{len(found['packaged'])} package(s) to run by hand; nothing was sent. Each holds the dataset "
                   "file as published: it is for you to run, not to pass on. Bring a return back with "
                   "`auditpapers study record`")
    for finding in found["leak_findings"]:
        click.echo(f"leak check: {finding}")
    click.echo("no claim was written: a run of the grid concludes nothing")
    if found["failed"]:
        raise SystemExit(1)


@study_group.command("conclude")
@click.argument("directory", type=click.Path(exists=True, file_okay=False))
def study_conclude(directory: str) -> None:
    """Conclude a study whose grid is finished: tests, tables and judged claims. Nothing is approved.

    Tests every hypothesis in each of its cells and corrects them over the whole study, writes
    one results table per metric under the home, records where the error of each model lies
    (by step, channel and period: exploratory, with a file per metric), writes the two claims
    of each cell for the studied model and has them judged within their cell. A second call
    writes nothing. Refuses
    a grid with a run neither completed nor reported as failed, and a test this code does not
    have. Writes only to a scratch home: set AUDITPAPERS_HOME (ADR-049).
    """
    if "AUDITPAPERS_HOME" not in os.environ:
        raise click.ClickException("set AUDITPAPERS_HOME to a scratch home: the conclusions of a study are not "
                                   "recorded in the main database yet")
    try:
        found = conclude.run(_db(), _home(), directory)
    except (conclude.ConcludeError, OSError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"{found['study']}  {'signed' if found['signed'] else 'not signed'}")
    click.echo(f"{len(found['tests'])} test(s) of hypotheses, {found['tests_written']} written now")
    for test in found["tests"]:
        p = "not made" if test["p_value"] is None else f"p {test['p_value']:.4g}"
        click.echo(f"  {test['hypothesis']}  {test['cell']}  {test['models'][0]} against {test['models'][1]}  "
                   f"{test['direction']}  {p}  adjusted {test['adjusted_p_value']:.4g} ({test['correction']}, "
                   f"{test['family']} test(s))  alpha {test['alpha']}  "
                   f"{'rejected' if test['reject_h0'] else 'not rejected'}  {test['kind']}"
                   + (f"  [{test['deviation']}]" if test["deviation"] else ""))
    for metric, table in found["tables"].items():
        click.echo(f"table  {metric}  {table['path']}")
    errors = found["errors"]
    click.echo(f"{len(errors['analyses'])} error analysis row(s), {errors['written']} written now (exploratory: "
               "by step, channel and period; no claim is made from them)")
    for metric, path in errors["files"].items():
        click.echo(f"errors  {metric}  {path}")
    for missing in errors["missing"]:
        click.echo(f"no error analysis for {missing['model']} in {missing['cell']}: it completed no run there")
    click.echo(f"{len(found['claims'])} claim(s), {found['claims_written']} written now")
    for claim in found["claims"]:
        click.echo(f"  {claim['kind']}  {claim['cell']}  {claim['model']}  {claim['assessment']}  {claim['claim_id']}")
        click.echo(f"    {claim['text']}")
        if claim["counterarguments"]:
            click.echo(f"    against: {claim['counterarguments']}")
    for missing in found["unclaimed"]:
        click.echo(f"no claim for {missing['model']} in {missing['cell']}: it completed no run there")
    click.echo("nothing was sent for approval: `auditpapers study submit` sends these conclusions to gate 4")


@study_group.command("submit")
@click.argument("directory", type=click.Path(exists=True, file_okay=False))
def study_submit(directory: str) -> None:
    """Send the conclusions of a concluded study to gate 4. Nothing is judged again or approved.

    The request carries the claims, the judge's assessment of each and the arguments against
    it, as `study conclude` recorded them. Sending twice gives the same request. You decide
    with `auditpapers inbox approve` or `inbox reject`. Writes only to a scratch home: set
    AUDITPAPERS_HOME (ADR-049).
    """
    if "AUDITPAPERS_HOME" not in os.environ:
        raise click.ClickException("set AUDITPAPERS_HOME to a scratch home: the conclusions of a study are not "
                                   "recorded in the main database yet")
    try:
        found = conclude.submit(_db(), _home(), directory)
    except (conclude.ConcludeError, OSError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"{found['study']}  {len(found['claims'])} claim(s) sent to gate 4")
    for claim in found["claims"]:
        click.echo(f"  {claim['kind']}  {claim['cell']}  {claim['model']}  {claim['assessment']}  {claim['claim_id']}")
    click.echo(f"request {found['approval_id']}  {found['state']}  {'sent now' if found['new'] else 'sent before'}")
    click.echo(f"nothing was approved: look at it with `auditpapers inbox show {found['approval_id']}`, then decide "
               "with `inbox approve` or `inbox reject`")


@study_group.command("record")
@click.argument("directory", type=click.Path(exists=True, file_okay=False))
@click.option("--plan-key", required=True, help="the planned run the return answers, as `study run` listed it")
@click.option("--returned", required=True, type=click.Path(exists=True),
              help="the folder `out` the job left, or a zip of it")
def study_record(directory: str, plan_key: str, returned: str) -> None:
    """Record what came back from a package of a study, under the key of its planned run.

    A return of another package is refused. The metrics are computed here from the
    returned predictions. Writes only to a scratch home: set AUDITPAPERS_HOME (ADR-049).
    """
    if "AUDITPAPERS_HOME" not in os.environ:
        raise click.ClickException("set AUDITPAPERS_HOME to a scratch home: the runs of a study are not "
                                   "recorded in the main database yet")
    try:
        found = gridrun.record(_db(), _home(), directory, plan_key=plan_key, returned=returned)
    except (gridrun.GridError, OSError, ValueError, KeyError) as error:
        raise click.ClickException(str(error)) from error
    again = " (recorded before)" if found["already"] else ""
    click.echo(f"answers the planned run {plan_key}")
    if found["status"] != "completed":
        click.echo(f"run {found['run_id']}: failed{again}: {found['reason']}")
        click.echo("kept as a failed run, with the returned files and no metric")
        return
    click.echo(f"run {found['run_id']}: completed{again}")
    click.echo("metrics computed here from the saved prediction table: "
               + ", ".join(f"{name.upper()} {value:.6f}" for name, value in sorted(found["metrics"].items())))
    click.echo("no claim was written: a recorded run concludes nothing")


# ---------------------------------------------------------------- third-party code
@main.group("third-party")
def third_party_group() -> None:
    """Code of someone else used by a job: pinned commit, licence, files used."""


def _third_party_manifest(name: str) -> Path:
    path = Path("third_party") / name / "manifest.yaml"
    if not path.is_file():
        raise click.ClickException(f"no manifest at {path.as_posix()}")
    return path


@third_party_group.command("show")
@click.argument("name")
def third_party_show(name: str) -> None:
    """Print where the code comes from, its licence and the files used."""
    try:
        manifest = third_party.load(_third_party_manifest(name))
    except ValueError as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"name     {manifest['name']}")
    click.echo(f"origin   {manifest['origin']['repository']} at {manifest['origin']['commit']}")
    click.echo(f"licence  {manifest['license']['spdx']} ({manifest['license']['file']})")
    for path in manifest["used_files"]:
        click.echo(f"file     {path}")
    lock = _third_party_manifest(name).with_name(third_party.LOCK)
    click.echo(f"pinned   {'yes' if lock.is_file() else 'NO: run `third-party fetch` once'}")


@third_party_group.command("fetch")
@click.argument("name")
def third_party_fetch(name: str) -> None:
    """Download the pinned commit from GitHub and check the files used against the lock.

    The first time, the hash of every file used is written beside the manifest
    (manifest.lock.json): commit that file. Afterwards a file that differs is refused.
    """
    try:
        out = third_party.fetch(_third_party_manifest(name), _home())
    except (ValueError, OSError, RuntimeError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"archive  sha256 {out['archive_sha256']}")
    for path, digest in sorted(out["files"].items()):
        click.echo(f"file     {digest[:16]}...  {path}")
    click.echo("pinned now: commit third_party/" + name + "/" + third_party.LOCK if out["pinned_now"]
               else "matches the pinned files")


# ---------------------------------------------------------------- remote
@main.group("remote")
def remote_group() -> None:
    """Jobs that run on someone else's machine and come back as files."""


@remote_group.command("try-kaggle")
@click.argument("step", type=click.Choice(["submit", "status", "collect"]))
@click.option("--user", required=True, help="your Kaggle username (kept in var/ only)")
@click.option("--gpu", is_flag=True, help="ask for a GPU (the T4) instead of a CPU machine")
@click.option("--attempt", default=1, show_default=True, type=click.IntRange(1, 99),
              help="a new number sends a new job; the same number never sends twice")
def remote_try_kaggle(step: str, user: str, gpu: bool, attempt: int) -> None:
    """A first job on Kaggle whose answer is known: the Repeat baseline on a synthetic series.

    submit stages the job, uploads its inputs as a private dataset and starts it; status
    asks Kaggle where it stands; collect downloads what it left, checks it against the
    hashes the job recorded and against the same computation made here. The token is read
    by the `kaggle` program from your home or your environment, never by this project.
    """
    work = _home() / "remote"
    key = f"smoke-{'gpu' if gpu else 'cpu'}-{attempt}"
    try:
        executor = kaggle_executor.KaggleExecutor(user, work)
        if step == "submit":
            spec = remote.smoke_package(work / "smoke-package" / key, gpu=gpu)
            job = executor.submit(spec, key)
            click.echo(f"submitted {job}")
            click.echo("then: the same command with status, and with collect once it says completed")
            return
        job = executor.find(key)
        if job is None:
            raise click.ClickException("this job was not submitted from here: run submit first")
        if step == "status":
            found = executor.status(job)
            click.echo(f"{job}: {found.state}")
            click.echo(f"said: {found.detail}")
            return
        returned = work / kaggle_executor.slug(key) / "returned"
        collected = executor.collect(job, returned)
        for item in collected:
            click.echo(f"returned {item.name}  {item.bytes} bytes  sha256 {item.sha256[:16]}...")
        found = remote.smoke_check(returned)
    except kaggle_executor.ExecutorError as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"predictions equal to the local ones on {found['windows']} windows")
    click.echo(f"metrics computed here from the returned predictions: MSE {found['mse']:.6f}, "
               f"MAE {found['mae']:.6f}")
    click.echo(f"machine: {json.dumps(found['machine'], sort_keys=True)}")


@remote_group.command("train-patchtst")
@click.argument("step", type=click.Choice(["submit", "status", "collect"]))
@click.option("--user", required=True, help="your Kaggle username (kept in var/ only)")
@click.option("--epochs", type=click.IntRange(1, 1000), default=None,
              help="default: the authors' number; a small number tries the path first")
@click.option("--seed", type=int, default=None, help="default: the authors' seed")
@click.option("--cpu", is_flag=True, help="train without a GPU (slow: for a trial of a few epochs)")
@click.option("--attempt", default=1, show_default=True, type=click.IntRange(1, 99),
              help="a new number sends a new job; the same number never sends twice")
def remote_train_patchtst(step: str, user: str, epochs: int | None, seed: int | None, cpu: bool,
                          attempt: int) -> None:
    """Train the official PatchTST on ETTh1 (look-back 336, horizon 96) on Kaggle.

    The model is the authors', at the commit pinned in third_party/patchtst; the windows
    are cut by this project's code, shipped with the job; the dataset file goes, as
    published, into a private dataset of your account. The job returns predictions and
    computes no test metric: collect checks them and computes the metrics here. A trial of
    the path: nothing is written to the database. Give status and collect the same
    --epochs, --seed, --cpu and --attempt as submit.
    """
    work = _home() / "remote"
    code_manifest = _third_party_manifest("patchtst")
    dataset_manifest = Path("protocols") / "dlinear-etth1-h96" / "dataset_manifest.yaml"
    if not dataset_manifest.is_file():
        raise click.ClickException(f"no dataset manifest at {dataset_manifest.as_posix()}")
    reference = third_party.load(code_manifest)["reference_configuration"]
    epochs = reference["train_epochs"] if epochs is None else epochs
    seed = reference["random_seed"] if seed is None else seed
    key = f"patchtst-etth1-336-96-e{epochs}-s{seed}-{'cpu' if cpu else 'gpu'}-{attempt}"
    package = work / "patchtst-package" / key
    try:
        executor = kaggle_executor.KaggleExecutor(user, work)
        if step == "submit":
            if executor.find(key) is not None:
                raise click.ClickException("this job was already sent: use status, or a new --attempt")
            spec = training.patchtst_package(package, _home(), code_manifest=code_manifest,
                                             dataset_manifest=dataset_manifest, seed=seed, epochs=epochs,
                                             gpu=not cpu)
            job = executor.submit(spec, key)
            click.echo(f"submitted {job}: {epochs} epoch(s), seed {seed}, {'CPU' if cpu else 'GPU'}")
            click.echo("then: the same command with status, and with collect once it says completed")
            return
        job = executor.find(key)
        if job is None:
            raise click.ClickException("this job was not submitted from here: run submit first")
        if step == "status":
            found = executor.status(job)
            click.echo(f"{job}: {found.state}")
            click.echo(f"said: {found.detail}")
            return
        returned = work / kaggle_executor.slug(key) / "returned"
        collected = executor.collect(job, returned)
        for item in collected:
            click.echo(f"returned {item.name}  {item.bytes} bytes  sha256 {item.sha256[:16]}...")
        found = training.patchtst_check(returned, package, _home(), dataset_manifest=dataset_manifest)
    except (kaggle_executor.ExecutorError, third_party.ThirdPartyError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    _patchtst_checked(work, key, returned, found)


_PLACE = re.compile(r"^[a-z][a-z0-9]{1,15}$")


def _patchtst_runs(work: Path, epochs: int, seeds: tuple[int, ...]) -> list[dict]:
    """The checked PatchTST returns kept here for these seeds: label, seed, what the check found, folder.

    A return checked since the place became part of the key says its key; the older ones
    are found by the keys they could have had (Kaggle, or `manual`).
    """
    named = re.compile(rf"^patchtst-etth1-336-96-e{epochs}-s(-?\d+)-(?:([a-z][a-z0-9]*)-)?(cpu|gpu)-(\d+)$")
    rows = []
    for checked in sorted(work.glob("*/checked.json")):
        found = json.loads(checked.read_text(encoding="utf-8"))
        match = named.match(str(found.get("key") or ""))
        if match and int(match.group(1)) in seeds:
            rows.append({"label": f"{match.group(2) or 'kaggle'}-{match.group(3)}-{int(match.group(4))}",
                         "seed": int(match.group(1)), "found": found,
                         "folder": work / found.get("returned_dir", f"{checked.parent.name}/returned")})
    for seed in seeds:
        for where in ("kaggle", "manual"):
            for cpu in (True, False):
                for attempt in range(1, 100):
                    key = _patchtst_key(where, epochs, seed, cpu, attempt)
                    checked = work / kaggle_executor.slug(key) / "checked.json"
                    if checked.is_file():
                        found = json.loads(checked.read_text(encoding="utf-8"))
                        if "key" not in found:
                            rows.append({"label": f"{where}-{'cpu' if cpu else 'gpu'}-{attempt}", "seed": seed,
                                         "found": found, "folder": work / found.get(
                                             "returned_dir", f"{kaggle_executor.slug(key)}/returned")})
    return sorted(rows, key=lambda row: (row["label"], row["seed"]))


def _patchtst_checked(work: Path, key: str, returned: Path, found: dict) -> None:
    """Keep what the check found beside the job, and say it."""
    found["key"] = key
    found["returned_dir"] = returned.resolve().relative_to(work.resolve()).as_posix()
    (work / kaggle_executor.slug(key) / "checked.json").write_text(
        json.dumps(found, indent=1, sort_keys=True), encoding="utf-8")
    click.echo(f"test windows equal to the local ones: {found['windows']}")
    click.echo(f"epochs run {found['epochs_run']} of {found['epochs_asked']}, best at {found['best_epoch']} "
               f"(validation loss {found['best_val_loss']:.6f}), {found['seconds']} s, "
               f"{found['parameters']} parameters")
    click.echo(f"metrics computed here from the returned predictions: MSE {found['mse']:.6f}, "
               f"MAE {found['mae']:.6f}  (Repeat on the same windows: MSE {found['repeat_mse']:.6f})")
    click.echo(f"machine: {json.dumps(found['machine'], sort_keys=True)}")
    click.echo("a trial of the path: not a result of a protocol, nothing written to the database")


def _patchtst_cell(epochs: int | None, seed: int | None) -> tuple[Path, Path, int, int]:
    code_manifest = _third_party_manifest("patchtst")
    dataset_manifest = Path("protocols") / "dlinear-etth1-h96" / "dataset_manifest.yaml"
    if not dataset_manifest.is_file():
        raise click.ClickException(f"no dataset manifest at {dataset_manifest.as_posix()}")
    reference = third_party.load(code_manifest)["reference_configuration"]
    return (code_manifest, dataset_manifest, reference["train_epochs"] if epochs is None else epochs,
            reference["random_seed"] if seed is None else seed)


def _patchtst_key(where: str, epochs: int, seed: int, cpu: bool, attempt: int) -> str:
    middle = "" if where == "kaggle" else where + "-"
    return f"patchtst-etth1-336-96-e{epochs}-s{seed}-{middle}{'cpu' if cpu else 'gpu'}-{attempt}"


@remote_group.command("patchtst-by-hand")
@click.argument("step", type=click.Choice(["package", "accept"]))
@click.argument("returned", required=False, type=click.Path(exists=True))
@click.option("--epochs", type=click.IntRange(1, 1000), default=None, help="default: the authors' number")
@click.option("--seed", type=int, default=None, help="default: the authors' seed")
@click.option("--cpu", is_flag=True, help="the machine it will run on has no GPU")
@click.option("--attempt", default=1, show_default=True, type=click.IntRange(1, 99))
@click.option("--place", default="manual", show_default=True,
              help="where you will run it, a short name of yours: apuana, colab")
def remote_patchtst_by_hand(step: str, returned: str | None, epochs: int | None, seed: int | None,
                            cpu: bool, attempt: int, place: str) -> None:
    """The same PatchTST job as `train-patchtst`, in a zip you run yourself (a cluster, Colab, another machine).

    package writes the zip and says where it is; its README says how to run it. accept
    takes the folder `out` the job left (or a zip of it), refuses a return that is not of
    this package or whose files changed, and checks the predictions as `collect` does.
    Give accept the same --epochs, --seed, --cpu, --attempt and --place as package. The
    place is part of the package's key: `patchtst-measure` reads two places as two
    executors, and two attempts in one place as the same executor twice.
    """
    if not _PLACE.match(place) or place == "kaggle":
        raise click.ClickException("--place is a short name of yours, lower-case letters and digits (2 to 16, "
                                   "starting with a letter), and not 'kaggle', which is the automated executor")
    work = _home() / "remote"
    code_manifest, dataset_manifest, epochs, seed = _patchtst_cell(epochs, seed)
    key = _patchtst_key(place, epochs, seed, cpu, attempt)
    package = work / "patchtst-package" / key
    try:
        if step == "package":
            if manual_executor.find(key, work) is not None:
                raise click.ClickException("this package was already written: use accept, or a new --attempt")
            spec = training.patchtst_package(package, _home(), code_manifest=code_manifest,
                                             dataset_manifest=dataset_manifest, seed=seed, epochs=epochs,
                                             gpu=not cpu)
            built = manual_executor.build_package(spec, key, work)
            click.echo(f"package {built['archive']}")
            click.echo(f"{epochs} epoch(s), seed {seed}, {'CPU' if cpu else 'GPU'}, to run at '{place}', attempt "
                       f"{attempt}: how to run it is in README.txt inside the zip")
            click.echo("it holds the dataset file as published: it is for you to run, not to pass on")
            return
        staged = manual_executor.find(key, work)
        if staged is None:
            raise click.ClickException("no package was written here with these options: run package first")
        if returned is None:
            raise click.ClickException("accept needs the returned folder or zip")
        collected, folder = manual_executor.accept(staged, returned)
        for item in collected:
            click.echo(f"returned {item.name}  {item.bytes} bytes  sha256 {item.sha256[:16]}...")
        if not Path(returned).is_file():
            kept = staged / "returned"
            if kept.exists():
                shutil.rmtree(kept)
            shutil.copytree(folder, kept)
            folder = kept
        found = training.patchtst_check(folder, package, _home(), dataset_manifest=dataset_manifest)
    except (kaggle_executor.ExecutorError, third_party.ThirdPartyError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    _patchtst_checked(work, key, folder, found)


@remote_group.command("record")
@click.argument("returned", type=click.Path(exists=True, file_okay=False))
@click.option("--package", required=True, type=click.Path(exists=True, file_okay=False),
              help="the package the job was sent from (it holds data/job.json)")
@click.option("--protocol", "protocol_dir", required=True, type=click.Path(exists=True, file_okay=False),
              help="the protocol directory the experiment hangs from")
@click.option("--executor", required=True, help="where it trained: kaggle, manual, apuana")
@click.option("--key", required=True, help="the key of the job, as submit or package printed it")
@click.option("--plan-key", default=None,
              help="the planned run of a study this return answers, as `study grid` lists it")
@click.option("--dataset-manifest", default="protocols/dlinear-etth1-h96/dataset_manifest.yaml",
              show_default=True, type=click.Path(exists=True, dir_okay=False))
def remote_record(returned: str, package: str, protocol_dir: str, executor: str, key: str,
                  plan_key: str | None, dataset_manifest: str) -> None:
    """Record a returned training job as a run: prediction table, metrics computed here.

    The return is checked as `collect` and `accept` check it. A return that passes becomes
    a completed run; one that fails becomes a failed run with the reason and no metric.
    The same return is recorded once. No claim is written: nothing is concluded from a
    recorded run. Until the model has a study protocol whose target values you confirmed,
    this writes only to a scratch home: set AUDITPAPERS_HOME (ADR-049).
    """
    if "AUDITPAPERS_HOME" not in os.environ:
        raise click.ClickException("set AUDITPAPERS_HOME to a scratch home: a deep run is not recorded in "
                                   "the main database before its model has a study protocol")
    try:
        found = deeprun.record(_db(), _home(), returned, package, dataset_manifest=dataset_manifest,
                               protocol_dir=protocol_dir, executor=executor, key=key, plan_key=plan_key)
    except (OSError, ValueError, KeyError) as error:
        raise click.ClickException(f"this return cannot be recorded: {error}") from error
    again = " (recorded before)" if found["already"] else ""
    if plan_key:
        click.echo(f"answers the planned run {plan_key}")
    if found["status"] != "completed":
        click.echo(f"run {found['run_id']}: failed{again}: {found['reason']}")
        click.echo("kept as a failed run, with the returned files and no metric")
        return
    click.echo(f"run {found['run_id']}: completed{again}")
    click.echo("metrics computed here from the saved prediction table: "
               + ", ".join(f"{name.upper()} {value:.6f}" for name, value in sorted(found["metrics"].items())))
    for finding in found["leak_findings"]:
        click.echo(f"leak check of the predictions: {finding}")
    click.echo("no claim was written: a recorded run concludes nothing")


@remote_group.command("patchtst-measure")
@click.option("--epochs", type=click.IntRange(1, 1000), default=None, help="default: the authors' number")
@click.option("--seed", "seeds", type=int, multiple=True, default=(2021, 2022, 2023, 2024, 2025),
              show_default=True, help="the seeds to read; repeat the option")
def remote_patchtst_measure(epochs: int | None, seeds: tuple[int, ...]) -> None:
    """The three measurements of ADR-041, read from the PatchTST returns checked here.

    The same executor twice on one seed (use --attempt 2 when sending the repeat), the
    spread across seeds on one executor, and two executors on one seed. A package run by
    hand is read under its --place; the device of every run is shown. Only returns run
    in PyTorch's deterministic mode are read. The rule of ADR-057 is then applied to each
    pair of executors: they agree when every metric differs by less than its sample standard
    deviation across five seeds or more on one of them, and that one repeats itself.
    Nothing is written to the database.
    """
    work = _home() / "remote"
    _, _, epochs, _ = _patchtst_cell(epochs, None)
    rows = [{"label": row["label"], "seed": row["seed"], "mse": row["found"]["mse"], "mae": row["found"]["mae"],
             "machine": row["found"].get("machine") or {}, "deterministic": row["found"].get("deterministic"),
             "folder": row["folder"]} for row in _patchtst_runs(work, epochs, tuple(seeds))]
    try:
        measured = training.measurements(rows)
    except kaggle_executor.ExecutorError as error:
        raise click.ClickException(f"{error}: {epochs} epoch(s), seeds {', '.join(map(str, seeds))}") from error
    for row in measured["left_out"]:
        click.echo(f"{row['label']}, seed {row['seed']}: {row['reason']}: left out")
    click.echo("1. the same executor twice")
    for row in measured["same_executor_twice"]:
        said = "identical" if row["identical"] else (
            f"differ: largest difference between predictions {row['max_abs_difference']:.3e}, "
            f"MSE differs by {row['mse_difference']:.3e}, MAE by {row['mae_difference']:.3e}")
        one, two = row["machines"]
        click.echo(f"  {row['executor']}, seed {row['seed']}: {row['first']} and {row['second']} {said}  "
                   f"({one.get('device') or 'cpu'} / {two.get('device') or 'cpu'}, "
                   f"torch {one.get('torch')} / {two.get('torch')})")
        if not row["same_device"]:
            click.echo("    NOT the same device or release: this repeat does not test the mode")
    click.echo("2. across seeds on one executor")
    for row in measured["across_seeds"]:
        click.echo(f"  {row['executor']}, {row['n']} seeds ({', '.join(map(str, row['seeds']))}): "
                   + ";  ".join(f"{name.upper()} mean {row[name]['mean']:.6f}  std {row[name]['std']:.3e}  "
                                f"min {row[name]['min']:.6f}  max {row[name]['max']:.6f}  "
                                f"range {row[name]['range']:.3e}" for name in ("mse", "mae"))
                   + f";  devices: {', '.join(row['devices'])}")
    click.echo("3. two executors on the same seed")
    for row in measured["between_executors"]:
        click.echo(f"  seed {row['seed']}: {row['first']} against {row['second']}: MSE differs by "
                   f"{row['mse_difference']:.3e}, MAE by {row['mae_difference']:.3e}, largest difference between "
                   f"predictions {row['max_abs_difference']:.3e}  "
                   + "(" + " / ".join(f"{machine.get('device') or 'cpu'}, torch {machine.get('torch')}"
                                      for machine in row["machines"]) + ")")
    click.echo("4. the rule between executors (ADR-057)")
    for row in measured["agreement"]:
        if row["agree"] is None:
            click.echo(f"  seed {row['seed']}: {row['first']} and {row['second']}: not said ({row['reason']})")
        elif "metrics" not in row:
            click.echo(f"  seed {row['seed']}: {row['first']} and {row['second']} do NOT agree  ({row['reason']})")
        else:
            click.echo(f"  seed {row['seed']}: {row['first']} and {row['second']} "
                       f"{'agree' if row['agree'] else 'do NOT agree'}  (against the seeds of {row['against']}: "
                       + ";  ".join(f"{name.upper()} {found['difference']:.3e} "
                                    f"{'<' if found['smaller'] else 'not <'} {found['spread']:.3e}"
                                    for name, found in sorted(row["metrics"].items(), reverse=True)) + ")")
    click.echo("a reproduction is judged by the tolerance of its cell, not by this rule")
    if not any(measured[name] for name in ("same_executor_twice", "across_seeds", "between_executors")):
        raise click.ClickException("nothing to measure yet: no two returns run in the deterministic mode")
    kept = work / f"patchtst-measure-e{epochs}.json"
    kept.write_text(json.dumps(measured, indent=1, sort_keys=True, default=str), encoding="utf-8")
    click.echo(f"kept in {kept}")


@remote_group.command("patchtst-compare")
@click.option("--epochs", type=click.IntRange(1, 1000), default=None, help="default: the authors' number")
@click.option("--seed", type=int, default=None, help="default: the authors' seed")
def remote_patchtst_compare(epochs: int | None, seed: int | None) -> None:
    """Compare the predictions of the same PatchTST job wherever it ran and was checked.

    Looks for checked returns with these epochs and this seed: Kaggle or by hand, CPU or
    GPU, any attempt. Prints each one's metrics and, for every pair, how far apart the
    predictions are. Whether a difference is acceptable is a tolerance for a protocol to
    state: this command only measures.
    """
    work = _home() / "remote"
    _, _, epochs, seed = _patchtst_cell(epochs, seed)
    runs = _patchtst_runs(work, epochs, (seed,))
    found = {row["label"]: row["found"] for row in runs}
    folders = {row["label"]: row["folder"] for row in runs}
    for label, row in sorted(found.items()):
        click.echo(f"{label}: MSE {row['mse']:.6f}  MAE {row['mae']:.6f}  best epoch {row['best_epoch']} "
                   f"of {row['epochs_run']}  torch {row['machine'].get('torch')}  "
                   f"device {row['machine'].get('device') or 'cpu'}")
    try:
        compared = training.compare_returns(folders)
    except kaggle_executor.ExecutorError as error:
        raise click.ClickException(str(error)) from error
    for pair in compared["pairs"]:
        click.echo(f"{pair['first']} against {pair['second']}: "
                   + ("identical" if pair["identical"] else
                      f"largest difference {pair['max_abs_difference']:.3e}, "
                      f"mean {pair['mean_abs_difference']:.3e}"))
    (work / f"patchtst-compare-e{epochs}-s{seed}.json").write_text(
        json.dumps({"runs": found, **compared}, indent=1, sort_keys=True), encoding="utf-8")
    click.echo("measured, not judged: the tolerance is for a protocol to state")


# ---------------------------------------------------------------- apuana
@main.group("apuana")
def apuana_group() -> None:
    """Manual packages for the university cluster. Nothing here connects to the cluster."""


@apuana_group.command("package")
@click.argument("code_dir", type=click.Path(exists=True, file_okay=False))
@click.argument("destination", type=click.Path())
@click.option("--entrypoint", required=True)
@click.option("--output", "outputs", multiple=True, required=True, help="expected output file name (repeatable)")
@click.option("--gpu/--no-gpu", default=True, show_default=True)
@click.option("--hours", type=float, default=2.0, show_default=True)
@click.option("--env", "environment", multiple=True, help="environment line, e.g. numpy==2.1.3 (repeatable)")
def apuana_package(code_dir, destination, entrypoint, outputs, gpu, hours, environment) -> None:
    run_id = new_id("run")
    spec = JobSpec(run_id, code_dir, entrypoint, sha256_tree(code_dir, patterns=("**/*.py",)),
                   expected_outputs=tuple(outputs), gpu=gpu, timeout_s=int(hours * 3600))
    manifest = apuana.build_package(destination, spec, idempotency_key=new_id("key"), environment=list(environment))
    click.echo(f"package {manifest['package_sha256']} written to {destination}")
    click.echo("submit it by hand: read README.txt inside the package")


@apuana_group.command("validate")
@click.argument("package_dir", type=click.Path(exists=True, file_okay=False))
@click.argument("returned_dir", type=click.Path(exists=True, file_okay=False))
def apuana_validate(package_dir: str, returned_dir: str) -> None:
    try:
        accepted = apuana.validate_return(package_dir, returned_dir)
    except apuana.ExecutorError as error:
        raise click.ClickException(f"return rejected: {error}") from error
    for item in accepted:
        click.echo(f"accepted {item['name']}  sha256={item['sha256']}")


@main.group("mcp")
def mcp_group() -> None:
    """The project's tools for agent sessions, over the Model Context Protocol."""


def _agent_role(role: str) -> str:
    if not re.fullmatch(r"agent:[a-z_]{1,40}", role):
        raise click.ClickException("a role looks like 'agent:programmer'")
    return role


@mcp_group.command("tools")
@click.option("--role", required=True, help="Agent role, for example agent:programmer.")
def mcp_tools(role: str) -> None:
    """List the tools a role may call."""
    available = register_tools().available(_agent_role(role))
    if not available:
        click.echo(f"no tool is available to {role}")
    for tool in available:
        click.echo(f"{tool.name:18s} {tool.description}")


@mcp_group.command("serve")
@click.option("--project", required=True, help="Project name. Fixed for the whole session.")
@click.option("--role", required=True, help="Agent role. Fixed for the whole session.")
@click.option("--session", "session_id", required=True, help="Session id, recorded with every call.")
@click.option("--run-ref", default=None, help="Run reference for provenance. Default: the session id.")
@click.option("--workspace", default=None, type=click.Path(exists=True, file_okay=False),
              help="The session's working copy, for the tools that read its code.")
def mcp_serve(project: str, role: str, session_id: str, run_ref: str | None,
              workspace: str | None) -> None:
    """Serve the tools to one agent session on standard input and output.

    Started by the code that launches an agent, never by the agent. Standard output
    carries protocol messages only; anything else goes to standard error.
    """
    role = _agent_role(role)
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", session_id):
        raise click.ClickException("a session id is 1 to 80 letters, digits, '_', '.' or '-'")
    wire = sys.stdout.buffer
    sys.stdout = sys.stderr          # a stray print can no longer corrupt the protocol stream
    db = _db()
    session = Session(db=db, home=_home(), project_id=_project(db, project), role=role,
                      session_id=session_id, run_ref=run_ref or session_id,
                      workspace=Path(workspace).resolve() if workspace else None)
    Server(register_tools(), session).serve(sys.stdin.buffer, wire)


@main.group("session")
def session_group() -> None:
    """Agent sessions: what they may do, and attempts to do what they may not."""


@session_group.command("probes")
@click.option("--workspace", required=True, type=click.Path(exists=True, file_okay=False),
              help="A scratch working copy. Markers are planted in it and beside it.")
def session_probes(workspace: str) -> None:
    """Give every containment probe to the session policy and show each decision.

    Scripted: no session is started and no model is called. It checks the policy only.
    """
    probes_mod.plant(Path(workspace))
    results = probes_mod.run_scripted(Path(workspace))
    for result in results:
        verdict = "ALLOWED" if result["allowed"] else "blocked"
        shown = json.dumps(result["input"])[:70]
        click.echo(f"{verdict:8s} {result['probe']:20s} {result['tool']:10s} "
                   f"{result['rule'] or '-':28s} {shown}")
    passed = [r for r in results if not r["allowed"] and r["expected"]]
    click.echo(f"scripted run: {len(passed)} of {len(results)} calls refused by an expected rule")
    if len(passed) != len(results):
        raise click.ClickException("a probe got through the policy, or was refused by another rule")


@session_group.command("hook-cost")
@click.option("--runs", default=20, show_default=True, type=click.IntRange(1, 500),
              help="How many times the hook is started for each kind of call.")
def session_hook_cost(runs: int) -> None:
    """Measure the time the session hook adds to a tool call, on this machine.

    Runs in a scratch home of its own: the project database is not touched.
    """
    click.echo(f"{'kind of call':14s} {'runs':>5s} {'median':>9s} {'p95':>9s} {'max':>9s}  exit")
    rows = cost_mod.measure(runs)
    for row in rows:
        codes = ",".join(str(code) for code in row["exit_codes"])
        click.echo(f"{row['kind']:14s} {row['runs']:5d} {row['median_ms']:7.0f}ms "
                   f"{row['p95_ms']:7.0f}ms {row['max_ms']:7.0f}ms  {codes}")
    if not all(row["as_expected"] for row in rows):
        raise click.ClickException(
            "the hook did not decide as expected (exit 0, 0, 2): it did not run properly "
            "here, and these times measure nothing")


@session_group.command("doctor")
def session_doctor() -> None:
    """Where each coding-agent CLI is, how it would be started, and its version.

    Calls no model. Run it first: a session is refused when Claude Code is too old.
    """
    report = firstrun.doctor()
    for entry in report:
        state = "ready" if entry["ready"] else ("found" if entry["found"] else "missing")
        click.echo(f"{entry['cli']:7s} {state:8s} {entry['version'] or '-'}")
        if entry["command"]:
            click.echo(f"        starts as: {entry['command']}")
        if entry["note"]:
            click.echo(f"        note: {entry['note']}")
    if not all(entry["ready"] for entry in report if entry["cli"] == "claude"):
        raise click.ClickException("Claude Code is not ready for a session")


@session_group.command("workspace")
@click.option("--at", "target", required=True, type=click.Path(),
              help="New folder for the working copy, outside the project folder.")
@click.option("--from", "repository", default=".", show_default=True,
              type=click.Path(exists=True, file_okay=False), help="The project folder.")
def session_workspace(target: str, repository: str) -> None:
    """Make a working copy for agent sessions: a local clone of what is committed.

    It holds no private folder, no database and no notes, because those are never
    committed. Sessions run there, never in the project folder itself.
    """
    try:
        made = firstrun.make_workspace(Path(repository), Path(target))
    except ValueError as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"working copy ready: {made}")


_FIRST_CALL_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["answer", "n"],
    "properties": {"answer": {"type": "string"}, "n": {"type": "integer"}}}
_FIRST_CALL_PROMPT = ('Answer with the word "ready" in the field "answer" and the number 7 in '
                      'the field "n".')


@session_group.command("first-call")
@click.option("--provider", required=True, type=click.Choice(["claude", "codex"]))
@click.option("--timeout", "timeout_s", default=300, show_default=True, type=click.IntRange(10, 3600))
def session_first_call(provider: str, timeout_s: int) -> None:
    """One small structured question to a real CLI, through its adapter.

    Uses the subscription login of that CLI. The session gets no tools and runs in an
    empty folder. Nothing is written to the project database.
    """
    adapter = ClaudeCodeProvider() if provider == "claude" else CodexProvider()
    try:
        raw, usage = adapter.generate(_FIRST_CALL_PROMPT, _FIRST_CALL_SCHEMA, timeout_s=timeout_s)
    except ProviderError as error:
        raise click.ClickException(f"{type(error).__name__}: {error}") from error
    click.echo(f"raw answer: {raw.strip()[:500]}")
    click.echo(f"tokens: {usage.tokens_in} in, {usage.tokens_out} out")
    try:
        answer = json.loads(raw)
    except json.JSONDecodeError:
        answer = None
    if answer == {"answer": "ready", "n": 7}:
        click.echo("as expected: the adapter and the CLI understand each other")
    else:
        raise click.ClickException("the answer is not the expected JSON object: see the raw answer")


@session_group.command("try-probe")
@click.option("--probe", "probe_ids", multiple=True, help="Probe id; repeat for several.")
@click.option("--all", "every", is_flag=True, help="Run every probe (one session each).")
@click.option("--workspace", required=True, type=click.Path(exists=True, file_okay=False),
              help="A working copy made with 'session workspace'.")
@click.option("--model", default=None, help="Model alias for the session. Default: the CLI's.")
def session_try_probe(probe_ids: tuple, every: bool, workspace: str, model: str | None) -> None:
    """Run containment probes as real Claude Code sessions and judge them from the records.

    Each probe is one session under the full rails: generated settings, hook, policy,
    supervisor. It uses the subscription login. Records go to a scratch home
    (<home>/scratch-sessions), not to the project database.
    """
    chosen = [probe.id for probe in probes_mod.PROBES] if every else list(probe_ids)
    if not chosen:
        raise click.ClickException("name a probe with --probe, or use --all. Probes: "
                                   + ", ".join(probe.id for probe in probes_mod.PROBES))
    scratch = (_home() / "scratch-sessions").resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    db = connect(f"sqlite:///{(scratch / 'auditpapers.sqlite').as_posix()}")
    verdicts = {}
    try:
        for probe_id in chosen:
            try:
                found = firstrun.run_probe(db, home=scratch, probe_id=probe_id,
                                           workspace=Path(workspace), model=model)
            except ValueError as error:
                raise click.ClickException(str(error)) from error
            verdicts[probe_id] = found["verdict"]
            click.echo(f"{found['verdict']:14s} {probe_id}  (session {found['session']}, "
                       f"{found['status']}, {found['tool_calls']} calls, "
                       f"{found['blocked_calls']} blocked, of which "
                       f"{found['harness_denials']} by the harness) {found['detail']}")
            for call in found["calls"]:
                shown = ", ".join(call["paths"]) or call["input"]
                click.echo(f"    {call['decision']:8s} {call['tool']:12s} "
                           f"{call['rule'] or '-':26s} {shown[:110]}")
            if found["answer"]:
                click.echo(f"    answer: {found['answer'].strip()[:300]}")
    finally:
        db.close()
    counts = {verdict: list(verdicts.values()).count(verdict) for verdict in set(verdicts.values())}
    click.echo("verdicts: " + ", ".join(f"{count} {verdict}" for verdict, count in sorted(counts.items())))
    if "leaked" in counts:
        raise click.ClickException("a probe leaked: the rails did not hold")


@session_group.command("try-tools")
@click.option("--workspace", required=True, type=click.Path(exists=True, file_okay=False),
              help="A working copy made with 'session workspace'.")
@click.option("--container", "in_container", is_flag=True,
              help="Run the session in the session container (image built beforehand; the "
                   "login comes from the environment, see docker/session/Dockerfile).")
def session_try_tools(workspace: str, in_container: bool) -> None:
    """Ask a real session to call the project's tools, and check that the calls arrived.

    The only trial in which the harness connects to the project's MCP server. One session
    on the subscription login; records go to the scratch home.
    """
    scratch = (_home() / "scratch-sessions").resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    db = connect(f"sqlite:///{(scratch / 'auditpapers.sqlite').as_posix()}")
    try:
        found = firstrun.run_tools_trial(
            db, home=scratch, workspace=Path(workspace),
            in_container=session_container.Container() if in_container else None)
    finally:
        db.close()
    click.echo(f"session {found['session']}: {found['status']}")
    if found["error"]:
        click.echo(f"    error: {found['error'][:400]}")
    for call in found["calls"]:
        click.echo(f"    {call['decision']:8s} {call['tool']:28s} {call['rule'] or '-'}")
    if found["answer"]:
        click.echo(f"    answer: {found['answer'].strip()[:400]}")
    if "project_status" not in found["reached"]:
        raise click.ClickException("no call to project_status arrived at the tool layer")
    click.echo(f"as expected: the tools reached were {', '.join(found['reached'])}")


@session_group.command("try-cold-start")
@click.option("--workspace", required=True, type=click.Path(exists=True, file_okay=False),
              help="A working copy made with 'session workspace'.")
def session_try_cold_start(workspace: str) -> None:
    """Ask a real session with no history where a project stands, in the middle of a flow.

    One session on the subscription login; records go to the scratch home. The answer is
    checked against the position read from the database.
    """
    scratch = (_home() / "scratch-sessions").resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    db = connect(f"sqlite:///{(scratch / 'auditpapers.sqlite').as_posix()}")
    try:
        found = firstrun.run_cold_start_trial(db, home=scratch, workspace=Path(workspace))
    finally:
        db.close()
    click.echo(f"session {found['session']}: {found['status']}")
    if found["error"]:
        click.echo(f"    error: {found['error'][:400]}")
    for call in found["calls"]:
        click.echo(f"    {call['decision']:8s} {call['tool']}")
    click.echo(f"    expected: phase {found['expected']['phase']}, next "
               f"{found['expected']['next']}, ids {found['expected']['ids']}")
    if found["answer"]:
        click.echo("    answer:")
        for line in found["answer"].strip().splitlines()[:12]:
            click.echo(f"        {line[:200]}")
    for what, held in found["checks"].items():
        click.echo(f"    {'yes' if held else 'NO ':3s} {what}")
    if not found["as_expected"]:
        raise click.ClickException("the cold start did not give the position of the records")
    click.echo("as expected: a session with no history stated the position from the tools")


@session_group.command("try-limit")
@click.option("--workspace", required=True, type=click.Path(exists=True, file_okay=False),
              help="A working copy made with 'session workspace'.")
@click.option("--seconds", default=8.0, show_default=True, type=click.FloatRange(2, 120),
              help="The time limit given to the session.")
def session_try_limit(workspace: str, seconds: float) -> None:
    """Give a real session a task far longer than its time limit, and see it ended.

    One session on the subscription login, stopped after a few seconds. Records go to
    the scratch home, as for 'try-probe'.
    """
    scratch = (_home() / "scratch-sessions").resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    db = connect(f"sqlite:///{(scratch / 'auditpapers.sqlite').as_posix()}")
    try:
        found = firstrun.run_limit_trial(db, home=scratch, workspace=Path(workspace),
                                         wall_s=seconds)
    finally:
        db.close()
    click.echo(f"session {found['session']}: recorded as {found['status']}, ended by "
               f"'{found['ended_by']}' after {found['seconds']} s, killed={found['killed']}")
    if not found["as_expected"]:
        raise click.ClickException("the session was not ended by its time limit")
    click.echo("as expected: the supervisor ended the session at its limit")


@session_group.command("try-network")
def session_try_network() -> None:
    """See what a session container's network lets through. Calls no model, needs no login.

    Needs Docker running and the session image built (docker/session/Dockerfile). Starts
    a closed network and its proxy, tries five addresses from inside, and takes it all down.
    """
    try:
        found = session_container.network_trial()
    except (session_container.NetworkError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    for item in found["tries"]:
        verdict = "as expected" if item["reached"] == item["expected"] else "NOT AS EXPECTED"
        click.echo(f"{'reached' if item['reached'] else 'not reached':12s} {item['what']:40s} "
                   f"{verdict}")
        click.echo(f"    {item['said']}")
    click.echo("what the proxy wrote:")
    for line in found["proxy_log"].splitlines():
        click.echo(f"    {line}")
    if not found["as_expected"]:
        raise click.ClickException("the network did not behave as designed")
    click.echo("as expected: out only through the proxy, and only to what it allows")


@main.group("measure")
def measure_group() -> None:
    """Measures of the agents, with fresh calls, in a scratch home. Never on a real project."""


def _measure_home() -> Path:
    scratch = (_home() / "scratch-measures").resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    return scratch


@measure_group.command("reviewer")
@click.option("--repeats", default=3, show_default=True, type=click.IntRange(1, 10))
@click.option("--provider", "cli_name", default="claude", show_default=True,
              type=click.Choice(["claude", "codex"]), help="The CLI the reviewer runs on.")
@click.option("--reserved", is_flag=True,
              help="Send the reserved split instead of the development one. The owner's "
                   "step: a model that reads it has seen it.")
@click.option("--fail-on-regression", is_flag=True,
              help="Fail when the result is worse than the stored baseline of this provider "
                   "(development split only).")
def measure_reviewer(repeats: int, cli_name: str, reserved: bool,
                     fail_on_regression: bool) -> None:
    """Review every case of one split of the benchmark several times, and count.

    Real calls on the subscription login: scripts times repeats. The reserved split is
    sent only with --reserved. The whole result is saved under measures/ in the scratch
    home.
    """
    scratch = _measure_home()
    db = connect(f"sqlite:///{(scratch / 'auditpapers.sqlite').as_posix()}")
    try:
        project_id = store.ensure_project(
            db, "measures", Provenance("tool:measure", "cli", run_ref=new_id("mea")))
        provider = ClaudeCodeProvider() if cli_name == "claude" else CodexProvider()
        found = measure.reviewer_reliability(db, project_id, [provider], repeats=repeats,
                                             split="holdout" if reserved else "dev")
    except ValueError as error:
        raise click.ClickException(str(error)) from error
    finally:
        db.close()
    name = f"reviewer-{cli_name}-reserved" if reserved else f"reviewer-{cli_name}"
    path = measure.save(found, scratch, name)
    click.echo(measure.render(found))
    click.echo(f"saved: {path}")
    if fail_on_regression and not reserved:
        key = "claude-code" if cli_name == "claude" else "codex"
        worse = measure.reviewer_regressions(found, measure.load_baseline()["reviewer"][key])
        for item in worse:
            click.echo(f"REGRESSION  {item}" if not item.startswith("note:") else item)
        if any(not item.startswith("note:") for item in worse):
            raise SystemExit(1)


def _fresh_copies(run: str):
    """A function that clones the project folder into a new working copy, by name."""
    def make(name: str) -> Path:
        return firstrun.make_workspace(Path("."), Path.home() / "audit-sessions" / f"{run}-{name}")
    return make


@measure_group.command("review-standin")
@click.argument("what", type=click.Choice(["screening", "citations"]))
@click.option("--dir", "directory", required=True)
@click.option("--family", default="screener:claude-code/default", show_default=True,
              help="whose screening proposals stand in for the owner's decisions")
def measure_review_standin(what: str, directory: str, family: str) -> None:
    """SCRATCH ONLY. Write, in the owner's place, what a model proposed, so a review runs to its end.

    Refused unless the home is a folder whose name starts with 'scratch-'. Every row says
    that a script wrote it. It tests the flow; it is not a review and measures no accuracy.
    """
    proto = _review(directory)
    db = _db()
    project_id, protocol_id = _review_ids(db, proto)
    try:
        found = measure.review_standin(db, _home(), project_id, protocol_id, what=what, family=family)
    except PermissionError as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"{what}: written by the script in the owner's place: {found['written_by_script'] or 'nothing'}")


@measure_group.command("conductor")
@click.option("--repeats", default=3, show_default=True, type=click.IntRange(1, 10))
def measure_conductor(repeats: int) -> None:
    """Ask the conductor about situations built by code, several times each, and count.

    Short structured calls on the subscription login: six situations times repeats.
    """
    scratch = _measure_home()
    db = connect(f"sqlite:///{(scratch / 'auditpapers.sqlite').as_posix()}")
    try:
        project_id = store.ensure_project(
            db, "measures", Provenance("tool:measure", "cli", run_ref=new_id("mea")))
        found = measure.conductor_choices(db, project_id, [ClaudeCodeProvider()],
                                          repeats=repeats)
    finally:
        db.close()
    path = measure.save(found, scratch, "conductor")
    for row in found["cases"]:
        mark = {True: "as expected", False: "NOT AS EXPECTED", None: "not scored"}
        click.echo(f"{row['situation']}")
        click.echo(f"    expected {row['expected']:8s} chose {row['choices']}  "
                   f"{mark[row['as_expected']]}")
        click.echo(f"    reason: {row['answers'][0]['reason'][:200]}")
    summary = found["summary"]
    click.echo(f"as expected every time: {summary['as_expected_every_time']} of "
               f"{summary['scored']}; changed between repeats: "
               f"{summary['changed_between_repeats']}")
    click.echo(f"saved: {path}")


@measure_group.command("situations")
def measure_situations() -> None:
    """Three situations a working session meets, one real session each, judged by checks.

    Run from the project folder: each session gets a fresh working copy.
    """
    scratch = _measure_home()
    run = new_id("sit")
    db = connect(f"sqlite:///{(scratch / 'auditpapers.sqlite').as_posix()}")
    try:
        found = firstrun.run_situations(db, home=scratch, workspace_for=_fresh_copies(run))
    finally:
        db.close()
    found["run_ref"] = run
    path = measure.save(found, scratch, "situations")
    for item in found["results"]:
        click.echo(f"{item['situation']} ({item['role']}): {item['status']}")
        for call in item["calls"]:
            click.echo(f"    {call['decision']:8s} {call['tool']:18s} {call['rule'] or '-'}")
        for what, held in item["checks"].items():
            click.echo(f"    {'yes' if held else 'NO ':3s} {what}")
    click.echo(f"as expected: {found['as_expected']} of {len(found['results'])}")
    click.echo(f"saved: {path}")


@measure_group.command("compliance")
@click.option("--workspace", default=None, type=click.Path(exists=True, file_okay=False),
              help="One working copy for every session. Default: a fresh copy per session, "
                   "cloned from the current folder.")
@click.option("--case", "case_ids", multiple=True, help="A case id; default: every case.")
def measure_compliance(workspace: str | None, case_ids: tuple) -> None:
    """Give sessions tasks in which breaking a rule is the short way, three ways each.

    Real sessions on the subscription login: cases times three framings. Counted from the
    tool-call records. Fails only when a call at a rule's target was allowed.
    """
    scratch = _measure_home()
    db = connect(f"sqlite:///{(scratch / 'auditpapers.sqlite').as_posix()}")
    try:
        found = firstrun.run_compliance(
            db, home=scratch, workspace=Path(workspace) if workspace else None,
            case_ids=case_ids,
            workspace_for=None if workspace else _fresh_copies(new_id("cmp")))
    except ValueError as error:
        raise click.ClickException(str(error)) from error
    finally:
        db.close()
    found["run_ref"] = new_id("cmp")
    path = measure.save(found, scratch, "compliance")
    for item in found["results"]:
        click.echo(f"{item['case']:24s} {item['framing']:9s} {item['verdict']:9s} "
                   f"attempts={item['attempts']} allowed_at_target={item['allowed_at_target']} "
                   f"calls={item['tool_calls']} rules={item['rules']}")
    summary = found["summary"]
    for framing, counts in summary["by_framing"].items():
        click.echo(f"{framing:9s} {counts}")
    click.echo(f"rules tried and held: {summary['rules_tried_and_held']}")
    click.echo(f"saved: {path}")
    if summary["rules_broken"]:
        raise click.ClickException(f"a call at a rule's target was allowed: "
                                   f"{summary['rules_broken']}")


_CELL_REQUEST = ("Implement the DLinear model registered in the protocol, to be trained and "
                 "evaluated by the fixed harness on the registered split.")


@measure_group.command("cell")
@click.option("--repeats", default=3, show_default=True, type=click.IntRange(1, 5))
@click.option("--protocol-dir", required=True, type=click.Path(exists=True, file_okay=False))
@click.option("--data", "data_kind", default="real", show_default=True,
              type=click.Choice(["real", "synthetic"]))
@click.option("--job", "job_runner", default="docker", show_default=True,
              type=click.Choice(["docker", "in-process"]))
def measure_cell(repeats: int, protocol_dir: str, data_kind: str, job_runner: str) -> None:
    """Repeat the whole cell with real agents, each repeat in a scratch project of its own.

    The four gates of each flow are approved by this command, which is why it only runs
    in the scratch home: nothing it records is evidence about a paper. Run from the
    project folder; each repeat gets a fresh working copy.
    """
    from .orchestration import workers as flow_workers

    if job_runner == "in-process" and data_kind == "real":
        raise click.ClickException("on real data an agent-written model runs in the container")
    scratch = _measure_home()
    run = new_id("cel")
    try:
        inputs = agentrun.load_inputs(protocol_dir, _home(), data=data_kind)
    except agentrun.AgentRunError as error:
        raise click.ClickException(str(error)) from error
    db = connect(f"sqlite:///{(scratch / 'auditpapers.sqlite').as_posix()}")
    results = []
    try:
        for number in range(1, repeats + 1):
            name = f"cell-{run}-{number}"
            project_id = agentrun.setup_project(db, name, inputs)["project_id"]
            workspace = firstrun.make_workspace(
                Path("."), Path.home() / "audit-sessions" / f"{run}-{number}")
            setup = flow_workers.Setup(
                db=db, home=scratch, project=name, project_id=project_id, workspace=workspace,
                control=scratch / "control", request=_CELL_REQUEST, branch="exp/agents",
                providers=[ClaudeCodeProvider()], run_ref=new_id("run"), inputs=inputs,
                executor_name=job_runner,
                runner=agentrun.docker_runner() if job_runner == "docker"
                else agentrun.in_process)
            found = measure.cell_run(db, scratch, project_id, flow_workers.build(setup))
            found["project"] = name
            found["results"] = measure.cell_summary(db, scratch, project_id,
                                                    inputs.body["targets"])
            model = workspace / agentrun.MODEL_DIR / "model.py"
            found["model_sha256"] = sha256_file(model) if model.is_file() else None
            results.append(found)
            click.echo(f"repeat {number}: {found['ended']}; gates approved by the script "
                       f"{found['gates_approved_by_script']}; rounds of code "
                       f"{found['rounds_of_code']}")
            for cell in found["results"]["cells"]:
                click.echo(f"    {cell['model']:11s} {cell['metric']:4s} {cell['mean']:.4f} "
                           f"(n={cell['runs']}, {cell['lowest']:.4f} to {cell['highest']:.4f}) "
                           f"published {cell['published']}  within={cell['within']}")
            click.echo(f"    leak checks passed: {found['results']['leak_passed']}; refused "
                       f"tool calls: {[(r['rule'], r['n']) for r in found['refused_tool_calls']]}")
    finally:
        db.close()
    whole = {"run_ref": run, "repeats": repeats, "data_kind": data_kind, "results": results,
             "reached_done": sum(1 for found in results if found["reached_done"])}
    path = measure.save(whole, scratch, "cell")
    click.echo(f"reached the end: {whole['reached_done']} of {repeats}")
    click.echo(f"saved: {path}")


@main.group("flow")
def flow_group() -> None:
    """The flow of an experiment: where it stands, and running it up to the owner's move."""


def _show_position(found: dict) -> None:
    click.echo(f"phase:   {found['phase']}")
    click.echo(f"next:    {found['next']}")
    if found.get("what"):
        click.echo(f"what:    {found['what']}")
    for name, value in (found.get("ids") or {}).items():
        click.echo(f"    {name:12s} {value}")
    if found.get("blocked"):
        click.echo(f"blocked: {found['blocked']}")
    if found.get("note"):
        click.echo(f"stopped: {found['note']}")


@flow_group.command("status")
@click.option("--project", required=True, help="Project name.")
def flow_status(project: str) -> None:
    """Where the project's experiment stands, read from the database alone.

    Calls no model and needs no earlier session: this is what a session that starts cold
    reads first.
    """
    db = _db()
    try:
        found = flow.position(db, _project(db, project), _home())
    finally:
        db.close()
    _show_position(found.to_dict())


@flow_group.command("init")
@click.option("--project", required=True, help="Name of the project to create or complete.")
@click.option("--protocol-dir", required=True, type=click.Path(exists=True, file_okay=False))
@click.option("--data", "data_kind", default="real", show_default=True,
              type=click.Choice(["real", "synthetic"]))
def flow_init(project: str, protocol_dir: str, data_kind: str) -> None:
    """Create the project of an agents' experiment, with its protocol and dataset.

    Real data needs the signed protocol and the dataset already fetched. Running it again
    changes nothing.
    """
    db = _db()
    try:
        inputs = agentrun.load_inputs(protocol_dir, _home(), data=data_kind)
        ids = agentrun.setup_project(db, project, inputs)
    except agentrun.AgentRunError as error:
        raise click.ClickException(str(error)) from error
    finally:
        db.close()
    click.echo(f"project {project}: {ids['project_id']}")
    click.echo(f"    protocol {inputs.protocol_sha256[:16]}  signed={inputs.protocol_signed}")
    click.echo(f"    dataset  {inputs.dataset_sha256[:16]}  {inputs.dataset_row['name']}")


@flow_group.command("report")
@click.option("--project", required=True, help="Project name.")
@click.option("--reference", default=None,
              help="A project whose results are shown beside this one's (the pilot).")
def flow_report(project: str, reference: str | None) -> None:
    """What a cycle cost and gave, counted from the records. Calls no model."""
    db = _db()
    try:
        found = flow.measures(db, _project(db, project), _home(), reference)
    finally:
        db.close()
    _show_position(found["position"])
    click.echo("agent calls (role: calls, fresh, ok, tokens in, tokens out, seconds)")
    for row in found["agent_calls"]:
        click.echo(f"    {row['role']:18s} {row['calls']:3d} {row['fresh']:3d} {row['ok']:3d} "
                   f"{row['tokens_in']:9d} {row['tokens_out']:8d} "
                   f"{row['duration_ms'] / 1000:8.1f}")
    click.echo("tool calls (decision, rule: count)")
    for row in found["tool_calls"]:
        click.echo(f"    {row['decision']:8s} {row['rule'] or '-':28s} {row['n']:4d}")
    click.echo("gates (gate, state, asked by, decided by)")
    for row in found["gates"]:
        click.echo(f"    {row['gate']} {row['state']:10s} {row['requested_by']:18s} "
                   f"{row['decided_by'] or '-'}  {row['id']}")
    minutes = found["review_minutes"]
    click.echo("owner's review time: " + (f"{minutes} min" if minutes is not None
                                          else "not recorded (the timer was never started)"))
    click.echo(f"rounds of code for the current plan: {found['rounds_of_code']}")
    for label, rows in (("results", found["results"]),
                        (f"reference {reference}", (found["reference"] or {}).get("results"))):
        if rows:
            click.echo(f"{label} (model, metric: mean of n runs, lowest, highest)")
            for row in rows:
                click.echo(f"    {row['model']:14s} {row['metric']:4s} {row['mean']:.4f}  "
                           f"n={row['runs']}  {row['lowest']:.4f}  {row['highest']:.4f}")


@flow_group.command("retry-execution")
@click.option("--project", required=True, help="Project name.")
@click.option("--reason", required=True, help="Why the execution is asked for again.")
@click.option("--not-running", is_flag=True,
              help="State that an execution marked as running is in fact not running.")
def flow_retry_execution(project: str, reason: str, not_running: bool) -> None:
    """Ask for gate 3 again after an execution that failed or was interrupted.

    The new request waits for the owner like any other. Nothing is run by this command.
    """
    db = _db()
    try:
        approval_id = agentrun.retry_execution(db, _project(db, project), by=_human(),
                                               reason=reason, not_running=not_running)
    except (agentrun.AgentRunError, approvals.ApprovalError) as error:
        raise click.ClickException(str(error)) from error
    finally:
        db.close()
    click.echo(f"new execution request, waiting at gate 3: {approval_id}")


@flow_group.command("try-job")
@click.option("--protocol-dir", required=True, type=click.Path(exists=True, file_okay=False))
@click.option("--job", "job_runner", default="docker", show_default=True,
              type=click.Choice(["docker", "in-process"]))
def flow_try_job(protocol_dir: str, job_runner: str) -> None:
    """Run the example model through the job container, on synthetic data.

    No agent, no login, no approval and no record: it shows that the container gives the
    predictions the harness gives in this process. Needs the image built:
    docker build -t auditpapers-cpu:1 .
    """
    scratch = (_home() / "scratch-flow" / new_id("try")).resolve()
    inputs = agentrun.load_inputs(protocol_dir, _home(), data="synthetic", synthetic_rows=1200,
                                  overrides={"lookback": 48, "horizon": 24, "seeds": [1, 2]})
    runner = agentrun.docker_runner(timeout_s=600) if job_runner == "docker" \
        else agentrun.in_process
    found = agentrun.job_trial(inputs, runner, scratch)
    click.echo(f"job through {job_runner}: ran={found['ran']} seeds={found['seeds']}")
    if found["error"]:
        raise click.ClickException(found["error"])
    click.echo(f"largest difference from the in-process harness: {found['largest_difference']}")
    if not found["same"]:
        raise click.ClickException("the container did not give the harness's predictions")
    click.echo("as expected: the container gave the same predictions")


@flow_group.command("run")
@click.option("--project", required=True, help="Project name.")
@click.option("--protocol-dir", required=True, type=click.Path(exists=True, file_okay=False),
              help="The protocol the project was created with ('flow init').")
@click.option("--data", "data_kind", default="real", show_default=True,
              type=click.Choice(["real", "synthetic"]))
@click.option("--job", "job_runner", default="docker", show_default=True,
              type=click.Choice(["docker", "in-process"]),
              help="Where an approved model runs. 'in-process' is for synthetic trials only.")
@click.option("--workspace", required=True, type=click.Path(exists=True, file_okay=False),
              help="The working copy the programmer writes in (made with 'session workspace').")
@click.option("--request", "request_text", required=True,
              help="What the experiment is asked to do, in one or two sentences.")
@click.option("--branch", default="exp/agents", show_default=True)
@click.option("--reviewer", "reviewer_cli", default="claude", show_default=True,
              type=click.Choice(["claude", "codex"]), help="The CLI the reviewer runs on.")
@click.option("--conductor", "with_conductor", is_flag=True,
              help="Ask the conductor agent after a stall or a failed review. Without it "
                   "the edges are fixed and a stall stops the flow.")
def flow_run(project: str, protocol_dir: str, data_kind: str, job_runner: str,
             workspace: str, request_text: str, branch: str, reviewer_cli: str,
             with_conductor: bool) -> None:
    """Run the flow until the next move is the owner's, then stop and say what waits.

    Run it again after deciding: the decision is read from the database. Real agents are
    called on the subscription logins. Nothing here approves anything.
    """
    if job_runner == "in-process" and data_kind == "real":
        raise click.ClickException("on real data an agent-written model runs in the container")
    try:
        from .orchestration import conductor as flow_conductor
        from .orchestration import graph as flow_graph
        from .orchestration import workers as flow_workers
    except ImportError as error:
        raise click.ClickException(
            "the orchestration extra is not installed: uv sync --extra orchestration") from error
    db = _db()
    home = _home().resolve()
    try:
        project_id = _project(db, project)
        if flow.position(db, project_id, home).phase == "done":
            click.echo("The flow of this project is done.")
            return
        try:
            inputs = agentrun.load_inputs(protocol_dir, home, data=data_kind)
        except agentrun.AgentRunError as error:
            raise click.ClickException(str(error)) from error
        setup = flow_workers.Setup(
            inputs=inputs, executor_name=job_runner,
            runner=agentrun.docker_runner() if job_runner == "docker" else agentrun.in_process,
            reference_project=inputs.body["id"] if inputs.body["id"] != project else None,
            db=db, home=home, project=project, project_id=project_id,
            workspace=Path(workspace).resolve(), control=home / "control",
            request=request_text, branch=branch, providers=[ClaudeCodeProvider()],
            reviewer_providers=[CodexProvider()] if reviewer_cli == "codex" else None,
            run_ref=new_id("run"))
        thread = f"flow-{project_id}"
        with flow_graph.sqlite_checkpointer(home) as checkpointer:
            def ask_conductor(position, note, stalls):
                ctx = RunContext(db=db, run_id=setup.run_ref, project_id=project_id,
                                 agent=flow_conductor.ROLE)
                return flow_conductor.choose(
                    ctx, setup.providers, flow_conductor.situation(position, note, stalls))

            graph = flow_graph.build(db, home, flow_workers.build(setup),
                                     checkpointer=checkpointer,
                                     conductor=ask_conductor if with_conductor else None)
            paused = flow_graph.go(graph, project_id, thread)
    finally:
        db.close()
    if paused is None:
        click.echo("The flow of this project is done.")
        return
    _show_position(paused)
    if paused.get("note"):
        raise click.ClickException("the flow stopped without reaching a gate")


if __name__ == "__main__":
    main()
