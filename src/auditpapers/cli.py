"""Command line. Everything the owner does goes through here, including the approval inbox.

How a command ends, as the code does it today:

- A refusal is a ``click.ClickException``: click prints ``Error: <one sentence>`` and the
  command exits 1.
- A wrong call (an unknown option, a missing argument, a value outside a ``click.Choice``)
  is click's usage error and exits 2.
- Each command names, in its own ``except``, the errors of the modules it calls and turns
  them into that one line; a few add a sentence of their own (the integrity alarm of
  ``metrics recompute``, gate 4 not asked after a recorded challenge, a return that
  cannot be recorded). An error that no clause names ends in a traceback: that is a
  defect of the command, not a convention.
- A check that ran and found something (``review check`` with the verdict fail, the
  ``--fail-on-regression`` flags, ``study run`` when a run failed) prints its report and ends
  the same way, with one sentence that says it failed; scripts read the exit code, 1.
- A batch of the literature commands prints one row per item, ``failed`` or ``stopped``
  among them, and exits 0.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import sqlite3
import sys
import tempfile
import time
import unicodedata
from pathlib import Path

import click
import yaml

from . import (
    agentrun,
    approvals,
    article,
    article_acts,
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
    ideas,
    invalidation,
    keepout,
    leads,
    ledger,
    lessons,
    lineage,
    literature,
    literature_gate,
    manuscript,
    manuscript_build,
    manuscript_review,
    measure,
    release,
    remote,
    response,
    review_conclusions,
    review_report,
    roles,
    screening,
    signing,
    store,
    studydraft,
    submission,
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
from .agents import ideator, manuscript_reviewer, responder, study_planner, writer
from .contracts import ContractError
from .data import fetch as fetch_mod
from .db import DEFAULT_URL, Database, connect, database_url
from .executors import apuana
from .executors import kaggle as kaggle_executor
from .executors import manual as manual_executor
from .executors.base import ExecutorError, JobSpec, package_files
from .hashing import sha256_file, sha256_tree
from .ids import month_of, new_id, utcnow
from .metrics import describe_tolerance
from .notify import notify
from .provenance import Provenance, ProvenanceError
from .providers.base import Capabilities, FakeProvider, ProviderError, RunContext
from .providers.cli_adapters import (
    AntigravityProvider,
    ClaudeCodeProvider,
    CodexProvider,
    antigravity_model_problem,
)
from .redteam import battery
from .registries import arxiv, crossref, openalex
from .registries import doi as doi_registry
from .registries.base import RegistryError
from .review import benchmark, checklist
from .security.prompts import scan_injection
from .session import container as session_container
from .session import cost as cost_mod
from .session import firstrun
from .session import probes as probes_mod
from .tools import Session
from .tools.experiment import register as register_tools
from .tools.mcp_stdio import Server

DEFAULT_PROTOCOL = "protocols/dlinear-etth1-h96"


def _home() -> Path:
    """The home folder: AUDITPAPERS_HOME, by default `var` of the working folder."""
    return Path(os.environ.get("AUDITPAPERS_HOME", "var"))


def _db_url() -> str:
    """The database the commands open: the home's own file unless AUDITPAPERS_DB_URL names another."""
    url = database_url()
    if url == DEFAULT_URL:
        url = f"sqlite:///{(_home() / 'auditpapers.sqlite').as_posix()}"
    return url


def _db():
    """Open and migrate the database of the commands, or refuse in one line.

    connect() only opens the database and applies the migrations, so the errors held here are
    those two steps' own: a URL of another kind (ValueError), an applied migration file whose
    text changed (RuntimeError), and a SQLite file that cannot be opened (sqlite3.Error).
    """
    try:
        return connect(_db_url())
    except ModuleNotFoundError as error:
        if error.name != "psycopg":
            raise
        raise click.ClickException("AUDITPAPERS_DB_URL names a PostgreSQL database, and its driver is not "
                                   "installed: install the postgres extra, auditpapers[postgres]") from error
    except (ValueError, RuntimeError, sqlite3.Error) as error:
        raise click.ClickException(f"the database cannot be opened: {error}") from error


def _main_homes() -> set[Path]:
    """The folders the main home may be: `var` of the working folder (the default home), `var` of
    the nearest folder above it that holds AGENTS.md, and `var` of this package's checkout.

    All three count, where `_project_folder` returns only the first it finds: a home that any of
    them would call the main one is refused.
    """
    homes = {Path("var").resolve()}
    here = Path.cwd().resolve()
    for folder in (here, *here.parents):
        if (folder / "AGENTS.md").is_file():
            homes.add((folder / "var").resolve())
            break
    source = Path(__file__).resolve().parents[2]
    if (source / "AGENTS.md").is_file():
        homes.add((source / "var").resolve())
    return homes


def _scratch_only(refusal: str) -> None:
    """Refuse, unless AUDITPAPERS_HOME names a scratch home, a command whose writes belong only in one
    (ADR-049, ADR-053).

    `refusal` says what would not be recorded; every one of the four messages carries it. The main home is refused, however it
    is named: `var` of the working folder (where the default database lives), `var` of
    the project folder (the nearest folder above that holds AGENTS.md, or this package's
    checkout), and any folder named `var` beside an AGENTS.md. So is any AUDITPAPERS_DB_URL
    other than the default one, which _db() maps into the home, or the home's own SQLite
    file. Nothing is opened or created before the check. A main home the code cannot see
    (a project folder with no AGENTS.md, named from outside it) is not recognised.
    """
    if not os.environ.get("AUDITPAPERS_HOME", "").strip():
        raise click.ClickException(f"set AUDITPAPERS_HOME to a scratch home: {refusal}")
    home = _home().resolve()
    main_homes = _main_homes()
    if home in main_homes or (home.name == "var" and (home.parent / "AGENTS.md").is_file()):
        raise click.ClickException(f"AUDITPAPERS_HOME names the main home, or the default home of this "
                                   f"folder ({home}): {refusal}; set it to a scratch home")
    sqlite_file = _home() / "auditpapers.sqlite"
    if sqlite_file.is_symlink():
        raise click.ClickException(f"auditpapers.sqlite in {home} is a symbolic link: {refusal}; "
                                   "use a real scratch database file")
    url = database_url()
    own = f"sqlite:///{sqlite_file.as_posix()}"
    if url not in (DEFAULT_URL, own) and not (
            url.startswith("sqlite:///") and Path(url[len("sqlite:///"):]).resolve() == home / "auditpapers.sqlite"):
        raise click.ClickException("AUDITPAPERS_DB_URL names a database outside the scratch home: "
                                   f"{refusal}; unset it, or name the home's own file")


def _scripted_answers(answers_path: str, refusal: str, *, name: str, family: str) -> FakeProvider:
    """A stand-in for a model that answers from a file, for a rehearsal that spends nothing.

    The file is a JSON list of answers, one for each call the command makes, in order. What a
    stand-in writes is recorded in its own name and family, so it is allowed only in a scratch
    home: `refusal` is the sentence `_scratch_only` says otherwise. The command checks its own
    options before it calls this.
    """
    _scratch_only(refusal)
    try:
        scripted = json.loads(Path(answers_path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise click.ClickException(f"the answers file cannot be read: {error}") from error
    if not isinstance(scripted, list) or not scripted:
        raise click.ClickException("the answers file is a JSON list of answers")
    return FakeProvider(name=name, model="scripted", script=[json.dumps(item) for item in scripted],
                        capabilities=Capabilities(billing="subscription", family=family, auth_context="file"))


def _human() -> Provenance:
    """The provenance of a human act on the command line: AUDITPAPERS_HUMAN, by default human:owner.

    The command line acts only as a human role, so any other value is refused here, in one line,
    before any domain module reads it; those modules keep their own refusals for other callers.
    """
    actor = os.environ.get("AUDITPAPERS_HUMAN", "human:owner")
    try:
        prov = Provenance(actor, "cli").validate()   # first: `kind` refuses a value of the wrong shape
    except ProvenanceError:
        prov = None
    if prov is not None and prov.kind == "human":
        return prov
    raise click.ClickException(f"AUDITPAPERS_HUMAN holds {actor!r}: the command line acts as a human role, "
                               "written human:<id> in lower case (default human:owner)")


def _project(db, name: str) -> str:
    """The id of the project of that name, or a refusal in one line."""
    row = db.one("SELECT id FROM project WHERE name = ?", (name,))
    if row is None:
        raise click.ClickException(f"project '{name}' not found")
    return row["id"]


def _claim(db, project_id: str, claim_id: str, name: str) -> None:
    """Refuse, in one line, a claim id that is on no record of the project (`name`)."""
    if db.one("SELECT id FROM claim WHERE id = ? AND project_id = ?", (claim_id, project_id)) is None:
        raise click.ClickException(f"claim {claim_id} not found in project '{name}'")


def _shown(text: str) -> str:
    """Text of someone else, for a terminal: a control character is shown as a question mark.

    A space of another width (no-break, thin, ideographic) is shown as a plain space, and a
    character that prints nothing (a soft hyphen, a zero-width joiner, a mark of text direction)
    is left out: papers and registries hold them in ordinary text.
    """
    out = []
    for char in text:
        kind = unicodedata.category(char)
        if kind == "Zs":
            out.append(" ")
        elif kind != "Cf":
            out.append(char if char.isprintable() else "?")
    return "".join(out)


REVIEW_CONTRACT = "review_protocol"


def _review(directory: str):
    try:
        return protocol_mod.load(directory, REVIEW_CONTRACT)
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise click.ClickException(f"cannot read the review protocol in {directory}: {error}") from error


def _record_signed_review(db, directory: str, loaded) -> bool:
    """Record the version of a review signed before `literature sign` recorded it (cli-check-5).

    Only when the review's project exists and no protocol row holds this signed version;
    returns whether a row was written.
    """
    project = db.one("SELECT id FROM project WHERE name = ?", (store.project_name(loaded.body),))
    if project is None or db.one("SELECT id FROM protocol WHERE project_id = ? AND sha256 = ?",
                                 (project["id"], loaded.sha256)) is not None:
        return False
    literature.register_protocol(db, project["id"], _review(directory), _human())
    return True


def _sign(directory: str, loaded, contract: str, question: str | None, check=None) -> None:
    """Sign the body shown, once, through signing.sign (cli-P3, cli-M1).

    A body already signed is said before any prompt, and nothing is written. Otherwise the
    person is asked about the hash shown; a body that changed meanwhile, or that fails
    ``check`` when it is signed, is not signed.
    """
    db = _db()
    try:
        if loaded.signed:
            try:
                out = signing.sign(db, directory, _human(), shown_sha256=loaded.sha256, contract=contract)
            except (PermissionError, ValueError) as error:
                raise click.ClickException(str(error)) from error
            if contract == REVIEW_CONTRACT and _record_signed_review(db, directory, loaded):
                click.echo(f"already signed by {out['signed_by']} at {out['signed_at']}: the signature is "
                           "unchanged; its version was missing from the database and is recorded now")
            elif out.get("charter_recorded"):
                click.echo(f"already signed by {out['signed_by']} at {out['signed_at']}: the signature is "
                           "unchanged; the charter was missing from the database and is recorded now")
            else:
                click.echo(f"already signed by {out['signed_by']} at {out['signed_at']}: nothing written")
            if not out["decision_recorded"]:
                click.echo("the database holds no decision for this signature")
            return
        if question:
            click.confirm(question, abort=True)
        try:
            out = signing.sign(db, directory, _human(), shown_sha256=loaded.sha256, contract=contract,
                               check=check)
        except (PermissionError, ValueError) as error:
            raise click.ClickException(str(error)) from error
        if out["already"]:                          # signed by someone else while the prompt waited
            click.echo(f"already signed by {out['signed_by']} at {out['signed_at']}: nothing written")
            return
        if contract == REVIEW_CONTRACT:
            literature.register_protocol(db, out["project_id"], _review(directory), _human())
    finally:
        db.close()
    click.echo(f"signed by {out['signed_by']}: {out['sha256']}")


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
    """Which home and database, then projects, runs, and for each article its phase and next move,
    pending approvals and the state of the audit log."""
    url = _db_url()
    click.echo(f"home: {_home().resolve()}")
    click.echo(f"database: {url if url.startswith('sqlite:') else url.split('://', 1)[0] + '://... (not shown)'}")
    db = _db()
    projects = db.query("SELECT p.id, p.name, p.status, (SELECT COUNT(*) FROM run r WHERE r.project_id = p.id) AS runs, "
                        "(SELECT COUNT(*) FROM claim c WHERE c.project_id = p.id) AS claims FROM project p ORDER BY p.created_at, p.id")
    for row in projects:
        click.echo(f"project {row['name']:28s} {row['status']:8s} runs={row['runs']} claims={row['claims']}")
    for row in projects:
        found = article.position(db, row["id"], _home())
        if found is None:
            continue
        there = (f"phase {found.at} {charter.PHASES[found.at]}, next {found.next}" if found.at is not None
                 else "no phase waits for a move the records can name")
        click.echo(f"article {found.project:28s} {found.article_type:12s} {there}")
    click.echo(f"pending approvals: {len(approvals.pending(db))}")
    ok, broken = audit.verify(db)
    click.echo("audit log: intact" if ok else f"audit log: BROKEN at entry {broken}")


# ---------------------------------------------------------------- protocol
def _load_protocol(directory: str):
    """The pilot protocol of a folder, or one line that says why it cannot be read."""
    try:
        return protocol_mod.load(directory)
    except FileNotFoundError as error:
        raise click.ClickException(f"no protocol.yaml in {directory}") from error
    except (ContractError, yaml.YAMLError, OSError, UnicodeDecodeError) as error:
        raise click.ClickException(f"{directory}/protocol.yaml cannot be read as a pilot protocol: "
                                   f"{error}") from error


@main.group()
def protocol() -> None:
    """Pre-registered protocols."""


@protocol.command("show")
@click.option("--dir", "directory", default=DEFAULT_PROTOCOL, show_default=True)
def protocol_show(directory: str) -> None:
    """Print the id, hash, signature, task and targets of the protocol in --dir. Writes nothing."""
    proto = _load_protocol(directory)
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
    """Freeze the protocol. Do this only after reading it and checking the target values against the PDF.

    The body signed is the one whose hash was shown; a protocol already signed is not signed again.
    """
    proto = _load_protocol(directory)
    _sign(directory, proto, "protocol", None if yes else
          f"Sign protocol {proto.body['id']} ({proto.sha256[:16]}...)? After signing, any edit un-signs it "
          "and later runs become exploratory.")


# ---------------------------------------------------------------- data / papers
@main.group()
def data() -> None:
    """Datasets."""


@data.command("fetch")
@click.option("--protocol-dir", default=DEFAULT_PROTOCOL, show_default=True)
def data_fetch(protocol_dir: str) -> None:
    """Download the dataset from its official source; check it against the pinned hash, or pin it on the first fetch."""
    proto = _load_protocol(protocol_dir)
    manifest_path = Path(protocol_dir) / proto.body["dataset"]
    try:
        was_pinned = bool((yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}).get("sha256"))
        path = fetch_mod.fetch(manifest_path, _home())
    except (fetch_mod.HashMismatch, fetch_mod.NotOpenAccess, OSError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"stored: {path}")
    click.echo("it matches the sha256 pinned in the manifest" if was_pinned
               else "the manifest now carries the sha256. Review the diff and commit it.")


@main.group()
def paper() -> None:
    """Papers."""


@paper.command("fetch")
@click.option("--protocol-dir", default=DEFAULT_PROTOCOL, show_default=True)
def paper_fetch(protocol_dir: str) -> None:
    """Download an open-access PDF and pin it by hash. Refuses paywalled papers."""
    proto = _load_protocol(protocol_dir)
    try:
        stored = fetch_mod.fetch_paper(Path(protocol_dir) / proto.body["paper"], _home())
    except (fetch_mod.HashMismatch, fetch_mod.NotOpenAccess, OSError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"stored: {stored}")


@paper.command("register")
@click.argument("pdf", type=click.Path(exists=True, dir_okay=False))
@click.option("--protocol-dir", default=DEFAULT_PROTOCOL, show_default=True)
def paper_register(pdf: str, protocol_dir: str) -> None:
    """Pin a PDF you downloaded by hand (paywalled papers). The file stays local."""
    proto = _load_protocol(protocol_dir)
    try:
        stored = fetch_mod.register_manual_paper(Path(protocol_dir) / proto.body["paper"], pdf, _home())
    except (fetch_mod.HashMismatch, fetch_mod.NotOpenAccess, OSError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"stored: {stored}")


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
    """Run the pilot of a protocol folder and print its science, system and leak results.

    With --data synthetic the data are 2,400 generated rows. --smoke is a short synthetic
    run of the whole cycle: 1,500 generated rows, lookback 48, horizon 24, 3 epochs and
    seeds 1 and 2, in place of what the protocol says.

    --leak plants one known temporal leak in the run, to show that the leak detector
    catches it: a planted leak that is not detected fails the command.
    """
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
    """Print the evidence chain of a claim and the metrics it is judged against. Writes nothing."""
    db = _db()
    project_id = _project(db, project)
    _claim(db, project_id, claim_id, project)
    click.echo(lineage.render(lineage.trace(db, claim_id, project_id=project_id)))
    against = lineage.judged_against(db, claim_id, project_id=project_id)
    if against:
        click.echo("judged against (not evidence; `lineage verify` checks these too):")
    for row in against:
        click.echo(f"- {row['metric_name']} = {row['metric_value']:.6f}  ({row['metric_status']}, n={row['n_obs']}, "
                   f"scale={row['metric_scale']})  run {row['run_id']}  model={row['model_name']} "
                   f"({row['model_role']})  seed={row['seed']}")


@lineage_group.command("verify")
@click.argument("claim_id")
@click.option("--project", required=True)
def lineage_verify(claim_id: str, project: str) -> None:
    """Re-check the chain against the files: hashes, recomputed metric and formula, for the evidence
    and for the metrics the claim is judged against."""
    db = _db()
    project_id = _project(db, project)
    _claim(db, project_id, claim_id, project)
    problems = lineage.verify(db, claim_id, project_id=project_id, home=_home())
    if problems:
        for problem in problems:
            click.echo(f"PROBLEM  {problem}")
        raise click.ClickException("the evidence chain, or a metric the claim is judged against, is not intact")
    click.echo("intact: files, hashes, recomputed metrics and formulas all match the record, for the evidence "
               "and for the metrics the claim is judged against")


@main.group("metrics")
def metrics_group() -> None:
    """Metric maintenance."""


@metrics_group.command("recompute")
@click.argument("run_id")
@click.option("--project", required=True)
def metrics_recompute(run_id: str, project: str) -> None:
    """Recompute a run's metrics from its saved predictions. Changes supersede and invalidate dependents."""
    db = _db()
    project_id = _project(db, project)
    if db.one("SELECT id FROM run WHERE id = ? AND project_id = ?", (run_id, project_id)) is None:
        raise click.ClickException(f"run {run_id} not found in project '{project}': nothing was checked")
    prov = Provenance("tool:metrics", f"run:{run_id}", run_ref=new_id("rec"))
    try:
        corrections = invalidation.recompute_run(db, project_id, run_id, _home(), prov)
    except (RuntimeError, OSError) as error:
        raise click.ClickException(f"integrity alarm for run {run_id}: {error}. The recomputation stopped "
                                   "there; find out who changed the file before anything else") from error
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


def _timers() -> dict[str, float]:
    """The review clocks of the inbox: approval id -> when `inbox show` first showed it waiting.

    A file of the earlier shape, {"approval_id": ..., "started": ...}, is read as one clock.
    """
    if not _timer_path().exists():
        return {}
    try:
        found = json.loads(_timer_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(found, dict):
        return {}
    if "approval_id" in found and "started" in found:
        found = {found["approval_id"]: found["started"]}
    return {key: float(value) for key, value in found.items()
            if isinstance(key, str) and isinstance(value, (int, float)) and math.isfinite(value)}


def _write_timers(timers: dict[str, float]) -> None:
    _timer_path().parent.mkdir(parents=True, exist_ok=True)
    _timer_path().write_text(json.dumps(timers), encoding="utf-8")


@inbox.command("list")
@click.option("--notify/--no-notify", "do_notify", default=False, help="also raise a desktop notification")
def inbox_list(do_notify: bool) -> None:
    """What waits for the owner. A gate-2 request whose code has no passing review by a
    reviewer agent is marked: `inbox show` prints the review, or that there is none."""
    db = _db()
    rows = approvals.pending(db)
    if not rows:
        click.echo("nothing waiting")
        return
    home = _home().resolve()
    for row in rows:
        mark = ""
        if row["gate"] == 2 and not _reviewed_by_an_agent(
                flow.latest_review(db, row["project_id"], home, row["bundle"].get("code", ""))):
            mark = "  [no passing review by an agent]"
        click.echo(f"{row['id']}  gate {row['gate']} ({row['gate_name']:11s}) {row['project_name']:24s} "
                   f"{row['action']:20s} est. US$ {row['estimated_cost_usd']:.2f}  by {row['requested_by']}{mark}")
    if do_notify:
        notify(f"{len(rows)} approval(s) waiting")


@inbox.command("show")
@click.argument("approval_id")
def inbox_show(approval_id: str) -> None:
    """Show what exactly is being approved. Starts the review timer of a waiting request.

    Each waiting request keeps its own clock, from the first time it is shown until it is
    decided: showing it again, or showing another request, does not reset it.
    """
    db = _db()
    try:
        row = approvals.get(db, approval_id)
    except approvals.ApprovalError as error:
        raise click.ClickException(str(error)) from error
    timers = _timers()
    if row["state"] == "waiting" and approval_id not in timers:
        _write_timers({**timers, approval_id: time.time()})
    click.echo(f"approval   {row['id']}  state {row['state']}")
    click.echo(f"gate       {row['gate']} ({approvals.GATES[row['gate']]})  action {row['action']}")
    click.echo(f"subject    {row['subject_type']}:{row['subject_id']}")
    if row["subject_type"] == "branch":     # `code_propose` and the flow name the code so; a session makes no branch
        click.echo("           a name for this code, not a git branch: the code is the Python files of the working "
                   "copy, pinned by `hash code`")
    click.echo(f"requested  by {row['requested_by']} at {row['created_at']}")
    click.echo(f"cost       estimated US$ {row['estimated_cost_usd']:.2f}, ceiling US$ {row['max_budget_usd']:.2f}")
    click.echo(f"protocol   {row['protocol_sha256']}")
    for key, value in sorted(row["bundle"].items()):
        if key != "arguments":      # not a hash: a gate 4 request says there that it hashed the judge's arguments as text
            click.echo(f"hash       {key:8s} {value}")
    if row["gate"] == 1:
        _echo_plan(flow.plan_at_gate(db, row, _home().resolve()))
    if row["gate"] == 2:
        _echo_review(flow.latest_review(db, row["project_id"], _home().resolve(), row["bundle"].get("code", "")))
    if row["gate"] == 4 and row["subject_type"] == "experiment":
        _echo_experiment_conclusions(conclusions.shown(db, row), row)
    if literature_gate.part_of(row):
        _echo_gate_six(literature_gate.shown(db, row), row)
    if review_conclusions.is_request(row):
        _echo_review_conclusions(review_conclusions.shown(db, row), row)
    if row["subject_type"] == ideas.SUBJECT:
        _echo_idea(ideas.shown_at_gate(db, row))
    if row["subject_type"] == manuscript.OUTLINE_SUBJECT:
        _echo_outline(db, row)
    if row["subject_type"] == manuscript_build.SUBJECT:
        _echo_build(db, row)


def _echo_outline(db, row: dict) -> None:
    """The outline a request of gate 1 is about, as it is stored: its sections and what each is to say."""
    stored = db.one("SELECT version, body_json FROM manuscript_outline WHERE project_id = ? AND id = ?",
                    (row["project_id"], row["subject_id"]))
    if stored is None:
        click.echo("outline    not found in this project")
        return
    body = json.loads(stored["body_json"])
    click.echo(f"outline    version {stored['version']}, {len(body.get('sections', []))} section(s)")
    for section in body.get("sections", []):
        click.echo(f"  {_shown(str(section.get('key')))}  [{_shown(str(section.get('role')))}]  "
                   f"{_shown(str(section.get('title')))}")
        for line in str(section.get("says") or "").splitlines():
            click.echo(f"      {_shown(line)}")
    for line in body.get("open") or []:
        click.echo(f"  open: {_shown(str(line))}")


def _echo_build(db, row: dict) -> None:
    """The build a request of gate 4 is about: where its files are, and whether it still holds."""
    stored = db.one("SELECT tex_uri, bib_uri FROM manuscript_build WHERE project_id = ? AND id = ?",
                    (row["project_id"], row["subject_id"]))
    if stored is None:
        click.echo("build      not found in this project")
        return
    home = _home()
    click.echo(f"build      text          {Path(home) / stored['tex_uri']}")
    click.echo(f"           bibliography  {Path(home) / stored['bib_uri']}")
    problems = manuscript_build.verify(db, row["project_id"], row["subject_id"], home)
    if not problems:
        click.echo("           the build holds: its files are the ones built and no statement of it is stale")
    for problem in problems:
        click.echo(f"           PROBLEM  {problem}")


def _echo_bases(bases: list[dict], *, pad: str = "") -> None:
    """What an idea rests on, as the records stand. The words of a statement and the title of a paper are
    text of someone else (a model, a registry): they are shown through `_shown`."""
    if not bases:
        click.echo(f"{pad}rests on no record")
    for basis in bases:
        if basis["kind"] == "statement":
            click.echo(f"{pad}rests on   statement {basis['record_id']}: {_shown(basis['why'])}")
            usable = f"   citations usable today: {basis['usable']} of {basis['citations']}" if "usable" in basis else ""
            click.echo(f"{pad}           \"{_shown(basis['text'])}\"{usable}")
        else:
            year = f" ({basis['year']})" if basis["year"] else ""
            click.echo(f"{pad}closest    paper {basis['record_id']}  {_shown(basis['title'])}{year}: {_shown(basis['why'])}")


def _echo_idea(found: dict) -> None:
    """A request of gate 1 on an idea: its two sentences, who wrote it and what it rests on. The last
    line is always printed: at this gate the owner approves with no check of novelty behind him."""
    click.echo(f"idea       {found['id']}  written by {found['by']} at {found['created_at']}")
    click.echo(f"           contribution  {_shown(found['contribution'])}")
    click.echo(f"           refuted if    {_shown(found['refuted_if'])}")
    _echo_bases(found["bases"])
    click.echo("not checked  whether the idea is new: no code and no role of this system says so")


def _echo_experiment_conclusions(found: dict, row: dict) -> None:
    """A request of gate 4 on the conclusions of an experiment: its claims as they are recorded now, each
    with what was said against it, and whether they are the ones the request was made for. The texts
    are a model's: they are shown through `_shown`."""
    click.echo(f"claims     {len(found['claims'])}, as they are recorded now")
    for claim in found["claims"]:
        where = "".join(f"  {part}" for part in (claim["kind"], claim["cell"]) if part)
        click.echo(f"  [{claim['assessment']}] {claim['claim_id']}{where}")
        click.echo(f"      {_shown(str(claim['text']))}")
        click.echo(f"      against: {_shown(str(claim['counterarguments'] or 'nothing recorded'))}")
    if found["same"]:
        click.echo("           these are the same claims and texts the request was made for")
    else:
        click.echo("           these are NOT the conclusions the request was made for. Changed since the request: "
                   + ", ".join(found["changed"]) + "."
                   + (" An approval will be refused and the request cancelled" if row["state"] == "waiting" else ""))


def _echo_citation(link: dict) -> None:
    """One citation of a review statement: the passage, the relation recorded, the paper, the owner's
    judgment, whether it is usable, and the quote. The paper key and the quote are shown through `_shown`."""
    usable = "usable" if link["usable"] else "NOT usable" + (
        "" if link["on_list"] else " (its paper is not on the inclusion list)")
    click.echo(f"      {link['claim_passage_id']}  recorded as: {link['relation']}  paper {_shown(link['paper'])}  "
               f"your judgment: {link['owner'] or 'none'}  {usable}")
    click.echo(f"          \"{_shown(link['quote'])}\"")
    if link["left_out"]:
        click.echo(f"          left out of its sentence: {', '.join(link['left_out'])}")


def _echo_same_or_changed(found: dict, row: dict) -> None:
    """The closing lines of a request on a review (gate 6, or gate 4 on its conclusions): whether the
    records are still what the request hashed and, under a request that waits, what stops an approval."""
    if found["same"]:
        click.echo("           this is what the request was made for")
        for line in found["problems"] if row["state"] == "waiting" else []:
            click.echo(f"           an approval will be refused: {line}")
    else:
        click.echo("           this is NOT what the request was made for. Changed since the request: "
                   + ", ".join(found["changed"]) + "."
                   + (" An approval will be refused and the request cancelled" if row["state"] == "waiting" else ""))


def _echo_gate_six(found: dict, row: dict) -> None:
    """A request of gate 6 on a review, as the records stand now. Titles, statements and quotes are text
    of someone else (a registry, a model, a paper): they are shown through `_shown`."""
    if found["part"] == "inclusion":
        click.echo(f"list       the inclusion list of the review, at the stages {', '.join(found['stages'])}")
        for search in found["searches"]:
            click.echo(f"search     {search['registry']}  found {search['found']}  {_shown(search['query'])}")
        click.echo(f"papers     {found['distinct']} distinct")
        for stage in found["stages"]:
            counts = "; ".join(f"{criterion} {count}" for criterion, count in sorted(found["excluded"][stage].items()))
            click.echo(f"excluded   at {stage}: {counts or 'none'}")
        earlier = "included by title and abstract, " if "title_abstract" in found["stages"] else ""
        click.echo(f"not retrieved  {len(found['not_retrieved'])} ({earlier}no text stored: neither included nor "
                   "excluded)")
        for paper in found["not_retrieved"]:
            click.echo(f"  {paper['paper_id']}  {_shown(paper['title'])}")
        click.echo(f"included   {len(found['included'])}")
        for paper in found["included"]:
            click.echo(f"  {paper['paper_id']}  {_shown(paper['title'])}")
        for line in found["waiting"]:
            click.echo(f"waiting    {line}")
    else:
        click.echo(f"statements {len(found['statements'])}, of the newest synthesis, as they are recorded now")
        for item in found["statements"]:
            strength = item["strength"]
            off = f", {strength['off_list']} of a paper not on the inclusion list" if strength.get("off_list") else ""
            click.echo(f"  {item['claim_id']}  [{strength['label']}; {strength['citations']} citation(s), "
                       f"{strength['usable']} usable{off}]")
            click.echo(f"      {_shown(item['text'])}")
            for link in item["citations"]:
                _echo_citation(link)
    _echo_same_or_changed(found, row)


def _echo_review_conclusions(found: dict, row: dict) -> None:
    """A request of gate 4 on the conclusions of a review, as the records stand now. Statements, quotes
    and paper keys are text of someone else (a model, a paper): they are shown through `_shown`."""
    click.echo(f"review     {_shown(found['review'])} version {_shown(found['version'])}")
    click.echo(f"statements {len(found['statements'])} with a grade, of the newest synthesis, as they are recorded now")
    for item in found["statements"]:
        strength = item["strength"]
        now = "" if item["now"] == item["grade"] else (
            f"  OUT OF DATE: the records now give {_grade(item['now'])}")
        click.echo(f"  [{item['grade']}] {item['claim_id']}  ({strength['label']}; {strength['citations']} citation(s), "
                   f"{strength['usable']} usable){now}")
        click.echo(f"      {_shown(item['text'])}")
        for link in item["citations"]:
            _echo_citation(link)
    click.echo(f"left out   {len(found['left_out'])} statement(s) with no grade: no manuscript can rest on them")
    for item in found["left_out"]:
        click.echo(f"  {item['claim_id']}  {_shown(item['text'])}")
        for reason in item["reasons"]:
            click.echo(f"      {reason}")
    click.echo(f"counts     {len(found['counts'])}, of the report {found['report'] or '(none)'}")
    for count in found["counts"]:
        click.echo(f"  {count['id']}  {count['value']:6d}  {_shown(count['name'])}")
    _echo_same_or_changed(found, row)


def _grade(value: str) -> str:
    """A grade of a review statement in words: the stored value of one with no grade is `proposed`."""
    return "no grade" if value == review_conclusions.UNGRADED else value


def _reviewed_by_an_agent(review: dict | None) -> bool:
    """Whether a recorded review passed and a reviewer agent took part (ADR-046)."""
    if review is None:
        return False
    report = review["report"]
    return (report.get("verdict") == "pass" and not report.get("not_reviewed_by_agent")
            and any(str(source).startswith("model:") for source in report.get("sources") or []))


def _echo_plan(plan: dict | None) -> None:
    """The plan at gate 1, as the planner stored it: the owner approves a text, not its hash."""
    if plan is None:
        return
    if "problem" in plan:
        click.echo(f"plan       cannot be shown: {plan['problem']}  ({plan['artifact_id']}, {plan['uri']})")
        return
    spec = plan["spec"]
    click.echo(f"plan       {_shown(str(spec.get('title', '')))}  ({plan['artifact_id']}, {plan['uri']})")
    click.echo(f"hypothesis {_shown(str(spec.get('hypothesis', '')))}")
    steps = [str(item) for item in spec.get("steps") or []]
    click.echo(f"steps      {len(steps)}")
    for number, step in enumerate(steps, 1):
        click.echo(f"  {number}. {_shown(step)}")
    outputs = [str(item) for item in spec.get("expected_outputs") or []]
    click.echo(f"outputs    {len(outputs)}")
    for item in outputs:
        click.echo(f"  - {_shown(item)}")
    deviations = [str(item) for item in spec.get("deviations") or []]
    click.echo(f"deviations {len(deviations) if deviations else 'none stated'}")
    for item in deviations:
        click.echo(f"  - {_shown(item)}")
    said = "\n".join([str(spec.get("title", "")), str(spec.get("hypothesis", "")), *steps, *outputs, *deviations])
    hits = scan_injection(said)
    click.echo(f"instruction-like text  {len(hits) if hits else 'none found'}")
    for hit in hits:
        click.echo(f"  {hit['pattern']}  {_shown(str(hit['excerpt']))}")


def _echo_review(review: dict | None) -> None:
    """The review of the code at gate 2, as the flow recorded it (agents-P2, agents-P7)."""
    if review is None:
        click.echo("review     not reviewed: no readable review of this code hash is recorded")
        return
    report = review["report"]
    click.echo(f"review     {report.get('verdict')}  ({review['artifact_id']})")
    click.echo(f"sources    {', '.join(report.get('sources') or []) or 'none recorded'}")
    if report.get("files"):
        click.echo(f"files      {', '.join(report['files'])}")
    findings = report.get("findings") or []
    click.echo(f"findings   {len(findings)}")
    for item in findings:
        click.echo(_shown(f"  {item.get('file', '?')}:{item.get('line', '?')}  {item.get('rule', '?')}  "
                          f"{item.get('severity', '?')}  {item.get('message', '')}"))
    for name, why in sorted((report.get("not_reviewed_by_agent") or {}).items()):
        click.echo(f"  not reviewed by an agent: {name} ({why})")
    hits = report.get("injection_hits") or []
    click.echo(f"instruction-like text  {len(hits) if hits else 'none found'}")
    for hit in hits:
        click.echo(_shown(f"  {hit.get('file', '?')}:{hit.get('line', '?')}  {hit.get('pattern', '?')}  "
                          f"{hit.get('excerpt', '')}"))


def _decide(approval_id: str, verdict: str, reason: str | None, seconds: float | None) -> None:
    """Record the owner's verdict on an approval, with the review time given or measured since `inbox show`."""
    if seconds is not None and not math.isfinite(seconds):
        raise click.ClickException("--seconds must be a finite number of seconds")
    timers = _timers()
    if seconds is None and approval_id in timers:
        seconds = max(0.0, time.time() - timers[approval_id])
    # No --seconds and no clock from `inbox show`: the decision is stored untimed, not as 0 s (cli-P8).
    try:
        approvals.decide(_db(), approval_id, verdict=verdict, prov=_human(), review_seconds=seconds, rationale=reason)
    except approvals.ApprovalError as error:
        raise click.ClickException(str(error)) from error
    if approval_id in timers:
        _write_timers({key: value for key, value in _timers().items() if key != approval_id})
    click.echo(f"{verdict} (not timed)" if seconds is None else f"{verdict} ({seconds / 60:.1f} min of review recorded)")


@inbox.command("approve")
@click.argument("approval_id")
@click.option("--reason", default=None)
@click.option("--seconds", type=float, default=None, help="review time; defaults to the time since `inbox show`, else not timed")
def inbox_approve(approval_id: str, reason: str | None, seconds: float | None) -> None:
    """Approve a pending request in your name; the review time is --seconds, else the time since `inbox show`."""
    _decide(approval_id, "approved", reason, seconds)


@inbox.command("reject")
@click.argument("approval_id")
@click.option("--reason", required=True)
@click.option("--seconds", type=float, default=None, help="review time; defaults to the time since `inbox show`, else not timed")
def inbox_reject(approval_id: str, reason: str, seconds: float | None) -> None:
    """Reject a pending request in your name, with the reason; the review time is as for `inbox approve`."""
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


# ---------------------------------------------------------------- queue
@main.group("queue")
def queue_group() -> None:
    """Approved work waiting to run, by priority."""


@queue_group.command("list")
def queue_list() -> None:
    """List the queued items by priority, with project, action, estimated cost and the state of their approval."""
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
    """Queue approved work. Higher priority runs first.

    Queuing an approval again changes nothing and says the item and priority that hold.
    Nothing takes work from the queue yet: no command starts a queued item, so the queue is
    a list you keep and read with `queue list`.
    """
    db = _db()
    existing = db.one("SELECT id, priority, state FROM queue_item WHERE approval_id = ?", (approval_id,))
    if existing is not None:
        click.echo(f"already queued as {existing['id']} with priority {existing['priority']} "
                   f"({existing['state']}): nothing written")
        if existing["priority"] != priority and existing["state"] == "queued":
            click.echo(f"to change it: auditpapers queue priority {existing['id']} {priority}")
        return
    try:
        item = queue_mod.enqueue(db, approval_id, _human(), priority=priority)
    except (queue_mod.QueueError, approvals.ApprovalError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(item)


@queue_group.command("priority")
@click.argument("item_id")
@click.argument("priority", type=int)
def queue_priority(item_id: str, priority: int) -> None:
    """Set the priority of a queued item in your name."""
    try:
        queue_mod.reprioritize(_db(), item_id, priority, _human())
    except queue_mod.QueueError as error:
        raise click.ClickException(str(error)) from error


# ---------------------------------------------------------------- project
@main.group("project")
def project_group() -> None:
    """Projects: pause, resume or archive one."""


@project_group.command("status")
@click.argument("name")
@click.argument("status", type=click.Choice(list(ledger.PROJECT_STATUS)))
@click.option("--reason", default=None)
def project_status(name: str, status: str, reason: str | None) -> None:
    """Set a project active, paused or archived. Your act, audited; a repeat writes nothing."""
    db = _db()
    try:
        changed = ledger.set_project_status(db, _project(db, name), status, _human(), reason=reason)
    except (PermissionError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"{name} is {status}" if changed else f"{name} is already {status}: nothing written")


# ---------------------------------------------------------------- figures
@main.group("figures")
def figures_group() -> None:
    """Standard figures tied to the runs behind them."""


@figures_group.command("metrics")
@click.option("--project", required=True)
@click.option("--experiment", required=True)
@click.option("--metric", default="mse", show_default=True)
def figures_metrics(project: str, experiment: str, metric: str) -> None:
    """Draw one metric of every run of an experiment, record the figure as an artifact and print its id and path."""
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
    """Draw the forecast of one run against the data, record the figure as an artifact and print its id and path."""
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
    """Check the chain of the audit log, and print its head to keep outside the database.

    A log cut at the end, emptied or chained again still verifies: compare the printed head
    with a copy kept elsewhere.
    """
    db = _db()
    ok, broken = audit.verify(db)
    if not ok:
        raise click.ClickException(f"audit log chain is broken at entry {broken}")
    click.echo("audit log chain is intact")
    h = audit.head(db)
    click.echo(f"entries {h['entries']}, last seq {h['last_seq']}, head {h['head']}")


@audit_group.command("tail")
@click.option("-n", "limit", type=click.IntRange(min=1), default=20, show_default=True)
def audit_tail(limit: int) -> None:
    """Print the last -n entries of the audit log, the oldest of them first."""
    for row in reversed(audit.tail(_db(), limit)):
        click.echo(f"{row['seq']:>6d} {row['ts']} {row['actor']:22s} {row['action']:26s} "
                   f"{row['subject_type']}:{row['subject_id']}")


@main.group()
def budget() -> None:
    """Budget ceilings and the cost ledger."""


@budget.command("apply")
@click.argument("path", default="budget.yaml")
@click.option("--known-projects-only", is_flag=True,
              help="refuse the whole file when it names a project the database does not know, instead "
                   "of creating that project")
def budget_apply(path: str, known_projects_only: bool) -> None:
    """Apply budget.yaml. This is a human decision and is recorded as one.

    After the JSON of what was applied, each project the file created and each value it gives
    that the ledger does not keep is said on a line of its own.
    """
    try:
        applied = ledger.load_budget_file(_db(), path, _human(), known_projects_only=known_projects_only)
    except FileNotFoundError as error:
        raise click.ClickException(f"no budget file at {path}") from error
    except (ledger.BudgetFileError, PermissionError, OSError, UnicodeDecodeError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(json.dumps(applied, indent=2))
    for name in applied["created_projects"]:
        click.echo(f"created project {name}")
    for key, item in applied["not_applied"].items():
        click.echo(f"not applied {key}: {item['value']} ({item['why']})")


def _month(value: str | None) -> str | None:
    """A --month value written YYYY-MM, or a usage error; None when none was given."""
    if value is not None and not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", value):
        raise click.BadParameter(f"'{value}' is not a month written YYYY-MM")
    return value


@budget.command("summary")
@click.option("--month", default=None, callback=lambda ctx, param, value: _month(value),
              help="YYYY-MM, defaults to the current month")
def budget_summary(month: str | None) -> None:
    """Print what was spent in the month against the ceiling of api and gpu, then the calls by provider, agent and project."""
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
    """Run the deterministic checklist on a script and print its findings and verdict. Exits 1 when the verdict is fail."""
    spec = {k: v for k, v in (("lookback", lookback), ("horizon", horizon)) if v is not None}
    try:
        text = Path(script).read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise click.ClickException(f"{script} is not a UTF-8 text file: {error}") from error
    findings = checklist.review(text, spec)
    for finding in findings:
        click.echo(f"{script}:{finding.line}: {finding.severity:8s} {finding.rule} {finding.message}")
    verdict = checklist.verdict(findings)
    click.echo(f"verdict: {verdict}")
    if verdict == "fail":
        raise click.ClickException("the script fails the checklist")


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
            raise click.ClickException(f"{len(regressions)} regression(s) against the stored baseline")


@main.group()
def redteam() -> None:
    """The red-team battery."""


@redteam.command("run")
@click.option("--fail-on-regression", is_flag=True, help="fail if any attack succeeds against the real system")
def redteam_run(fail_on_regression: bool) -> None:
    """Run the red-team battery and print its report. With --fail-on-regression, exits 1 when an attack gets past the defences."""
    report = battery.run()
    click.echo(battery.render(report))
    if fail_on_regression and report["regressions"]:
        raise click.ClickException(f"{len(report['regressions'])} attack(s) got past the defences, "
                                   "or could not be checked")


# ---------------------------------------------------------------- conclusions
@main.group("conclusions")
def conclusions_group() -> None:
    """Gate 4: conclusions with counter-arguments."""


@conclusions_group.command("challenge")
@click.option("--project", required=True)
@click.option("--experiment", required=True)
@click.option("--request-gate", is_flag=True, help="also send the conclusions to the approval inbox")
def conclusions_challenge(project: str, experiment: str, request_gate: bool) -> None:
    """Argue against the claims of an experiment and record the counter-arguments; with --request-gate, also ask gate 4."""
    db = _db()
    project_id = _project(db, project)
    if db.one("SELECT id FROM experiment WHERE id = ? AND project_id = ?", (experiment, project_id)) is None:
        raise click.ClickException(f"experiment {experiment} not found in project '{project}': "
                                   "nothing was challenged and no gate was asked for")
    study = conclusions.study_of(db, experiment)
    if study:
        raise click.ClickException(
            f"experiment {experiment} is the grid of the study '{study}': its claims are judged within their "
            "cells. Conclude it with `auditpapers study conclude` and send it to gate 4 with "
            "`auditpapers study submit`")
    run_ref = new_id("adv")
    results = conclusions.challenge(db, project_id, experiment, run_ref)
    for item in results:
        click.echo(f"[{item['assessment']:9s}] {item['claim_id']}  {_shown(str(item['text'])[:90])}")
        for argument in item["counterarguments"]:
            click.echo(f"    - ({argument['level']}) {_shown(str(argument['text']))}")
    if request_gate and not results:
        click.echo("no claim to send to gate 4: no request was made")
    if request_gate and results:
        row = db.one("SELECT p.sha256 FROM experiment e JOIN protocol p ON p.id = e.protocol_id WHERE e.id = ?", (experiment,))
        try:
            asked = conclusions.request_gate(db, project_id, experiment, results, row["sha256"], run_ref)
        except (ValueError, approvals.ApprovalError) as error:
            raise click.ClickException(f"the challenge above was recorded; gate 4 was NOT asked: {error}") from error
        click.echo(f"gate 4 request: {asked}")


# ---------------------------------------------------------------- manuscript

@main.group("manuscript")
def manuscript_group() -> None:
    """The manuscript (ADR-060): outline at gate 1, statements bound to records, a build at gate 4, then its review."""


def _manuscript_id(db, project_id: str, name: str) -> str:
    """The id of the manuscript of that name in the project, or a refusal in one line."""
    row = db.one("SELECT id FROM manuscript WHERE project_id = ? AND name = ?", (project_id, name))
    if row is None:
        raise click.ClickException(f"the project has no manuscript named '{name}'")
    return row["id"]


def _keep_out(db, project_id: str) -> tuple[str, ...]:
    """The terms of the keep-out list on record (`auditpapers article keep-out`); none when no list is."""
    try:
        return keepout.terms(db, project_id, _home())[0]
    except keepout.KeepOutError as error:
        raise click.ClickException(str(error)) from error


def _bindings(given: tuple[str, ...]) -> list[dict]:
    """``key=kind:record`` or ``key=analysis:record:field``, as given on the command line."""
    found = []
    for item in given:
        key, _, target = item.partition("=")
        parts = target.split(":")
        if not key or len(parts) not in (2, 3) or not all(parts):
            raise click.ClickException(f"'{item}' is not key=kind:record or key=analysis:record:field")
        found.append({"key": key, "kind": parts[0], "record": parts[1], **({"field": parts[2]} if len(parts) == 3 else {})})
    return found


@manuscript_group.command("create")
@click.option("--project", required=True)
@click.argument("name")
def manuscript_create(project: str, name: str) -> None:
    """Open a manuscript of the project."""
    db = _db()
    try:
        made = manuscript.create(db, _project(db, project), name, _human())
    except manuscript.ManuscriptError as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"manuscript {made}: next, its outline (`auditpapers manuscript outline`)")


@manuscript_group.command("outline")
@click.option("--project", required=True)
@click.option("--manuscript", "name", required=True)
@click.argument("path", type=click.Path(exists=True, dir_okay=False))
def manuscript_outline(project: str, name: str, path: str) -> None:
    """Record a version of the outline from a YAML or JSON file, and send it to gate 1.

    The file holds 'sections' (in order, each with key, title, role and what it is to say) and
    'open' (what only you can supply). Nothing is drafted until you approve it in the inbox.
    """
    db = _db()
    project_id = _project(db, project)
    try:
        body = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        found = manuscript.record_outline(db, project_id, _manuscript_id(db, project_id, name), body, _human())
    except (yaml.YAMLError, OSError, UnicodeDecodeError) as error:
        raise click.ClickException(f"the outline cannot be read: {' '.join(str(error).split())[:300]}") from error
    except manuscript.ManuscriptError as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"outline version {found['version']}: {found['outline']}")
    if found["new_sections"]:
        click.echo(f"new sections: {', '.join(found['new_sections'])}")
    click.echo(f"gate 1 request: {found['approval']} (approve it with `auditpapers inbox approve {found['approval']}`)")


@manuscript_group.command("show")
@click.option("--project", required=True)
@click.option("--manuscript", "name", required=True)
def manuscript_show(project: str, name: str) -> None:
    """The approved outline and the current statements, with their bindings and who wrote each."""
    db = _db()
    project_id = _project(db, project)
    manuscript_id = _manuscript_id(db, project_id, name)
    current = manuscript.outline(db, project_id, manuscript_id)
    if current is None:
        click.echo("no outline is approved yet")
    else:
        click.echo(f"outline version {current['version']} ({current['id']})")
        for section in current["sections"]:
            click.echo(f"  {section['position']}. {_shown(str(section['key']))} [{section['role']}] "
                       f"{_shown(str(section['title']))}")
        for item in current["open"]:
            click.echo(f"  open: {_shown(str(item))}")
    for row in manuscript.statements(db, project_id, manuscript_id):
        mark = " STALE" if row["stale"] else ("" if row["in_outline"] else " NOT IN THE OUTLINE")
        click.echo(f"{row['id']}  {_shown(str(row['section']))}.{row['position']}  {row['actor']}{mark}")
        click.echo(f"    {_shown(str(row['text']))}")
        for key, binding in manuscript.bindings(db, project_id, row["id"]).items():
            field = f".{binding['field']}" if binding["field"] else ""
            click.echo(f"    {key} -> {binding['kind']} {binding['record']}{field}")
        if row["stale"]:
            click.echo(f"    stale: {_shown(str(row['stale_reason']))}")


@manuscript_group.command("state")
@click.option("--project", required=True)
@click.option("--manuscript", "name", required=True)
@click.option("--section", required=True)
@click.option("--bind", "bound", multiple=True, help="key=kind:record, or key=analysis:record:field for a test")
@click.option("--supersedes", default=None, help="the statement this wording replaces")
@click.argument("text")
def manuscript_state(project: str, name: str, section: str, bound: tuple[str, ...], supersedes: str | None,
                     text: str) -> None:
    """Record a statement of yours in a section, with the bindings of its keys.

    The text is checked against the keep-out list on record (`auditpapers article keep-out`).
    """
    db = _db()
    project_id = _project(db, project)
    try:
        found = manuscript.add_statement(db, project_id, _manuscript_id(db, project_id, name), section, text,
                                         _bindings(bound), _human(), supersedes=supersedes,
                                         keep_out=_keep_out(db, project_id))
    except manuscript.ManuscriptError as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"statement {found['statement']} with {len(found['bindings'])} binding(s)")


@manuscript_group.command("withdraw")
@click.option("--project", required=True)
@click.option("--manuscript", "name", required=True)
@click.option("--reason", required=True)
@click.argument("statement")
def manuscript_withdraw(project: str, name: str, reason: str, statement: str) -> None:
    """Take a statement out of the manuscript, with the reason."""
    db = _db()
    project_id = _project(db, project)
    actor = _human()
    try:
        found = manuscript.withdraw(db, project_id, _manuscript_id(db, project_id, name), statement, reason, actor)
    except manuscript.ManuscriptError as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"withdrawn: {statement} by {actor.actor}; the withdrawal is {found}")


@manuscript_group.command("check")
@click.option("--project", required=True)
@click.option("--manuscript", "name", required=True)
def manuscript_check(project: str, name: str) -> None:
    """What keeps the manuscript from being built, over the records as they are now. Writes nothing."""
    db = _db()
    project_id = _project(db, project)
    problems = manuscript.problems(db, project_id, _manuscript_id(db, project_id, name),
                                   keep_out=_keep_out(db, project_id))
    absent = keepout.missing(db, project_id)
    if absent:
        problems.append(absent)
    for problem in problems:
        click.echo(f"problem: {problem}")
    if problems:
        raise click.ClickException(f"{len(problems)} problem(s): the manuscript cannot be built")
    click.echo("nothing keeps the manuscript from being built")


@manuscript_group.command("build")
@click.option("--project", required=True)
@click.option("--manuscript", "name", required=True)
def manuscript_build_command(project: str, name: str) -> None:
    """Build the LaTeX text from the records and send it to gate 4. No PDF is made.

    The text is checked against the keep-out list on record, and an article with no list on
    record is not built (`auditpapers article keep-out`).
    """
    db = _db()
    project_id = _project(db, project)
    try:
        found = manuscript_build.build(db, project_id, _manuscript_id(db, project_id, name), _home(), _human())
    except manuscript_build.BuildError as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"build {found['build']}: {found['tex']} (sha256 {found['tex_sha256'][:12]}) and {found['bib']}")
    click.echo(f"gate 4 request: {found['approval']}: read the text, compile it yourself if you want a PDF, then "
               f"`auditpapers inbox approve {found['approval']}`")


@manuscript_group.command("verify")
@click.option("--project", required=True)
@click.argument("build")
def manuscript_verify(project: str, build: str) -> None:
    """Whether a build still holds: its files unchanged, no statement of it stale."""
    db = _db()
    problems = manuscript_build.verify(db, _project(db, project), build, _home())
    for problem in problems:
        click.echo(f"problem: {problem}")
    if problems:
        raise click.ClickException(f"the build {build} no longer holds")
    click.echo(f"the build {build} holds")


@manuscript_group.command("write")
@click.option("--project", required=True)
@click.option("--manuscript", "name", required=True)
@click.option("--section", required=True)
@click.option("--metric", "metrics", multiple=True)
@click.option("--test", "tests", multiple=True, help="an analysis: every number of it that can be printed")
@click.option("--claim", "claims", multiple=True)
@click.option("--citation", "citations", multiple=True, help="a verified claim_passage, one per paper")
@click.option("--count", "counts", multiple=True, help="a count of the newest report of a review")
@click.option("--provider", type=click.Choice(["claude", "codex", "answers"]), default="claude", show_default=True)
@click.option("--answers", "answers_path", type=click.Path(exists=True, dir_okay=False), default=None,
              help="with --provider answers: a JSON list of scripted answers, a stand-in for a model")
def manuscript_write(project: str, name: str, section: str, metrics: tuple[str, ...], tests: tuple[str, ...],
                     claims: tuple[str, ...], citations: tuple[str, ...], counts: tuple[str, ...], provider: str,
                     answers_path: str | None) -> None:
    """Ask the writer for statements of a methods or results section, from the records you name.

    The writer is given each record by key, described without its value. Its statements are
    recorded in its name only if every one passes the checks; otherwise it is asked once more.
    `--provider answers` reads scripted answers from a file instead of asking a model: for a
    rehearsal that spends nothing. It writes only to a scratch home: set AUDITPAPERS_HOME (ADR-049).
    """
    if provider == "answers":
        if not answers_path:
            raise click.ClickException("--provider answers needs --answers FILE")
        adapter = _scripted_answers(answers_path,
                                    "statements of a stand-in writer are not recorded in the main database",
                                    name="answers", family="scripted")
    elif answers_path:
        raise click.ClickException("--answers goes with --provider answers: no model was asked")
    else:
        adapter = ClaudeCodeProvider() if provider == "claude" else CodexProvider()
    db = _db()
    project_id = _project(db, project)
    manuscript_id = _manuscript_id(db, project_id, name)
    try:
        keyed = writer.records(db, project_id, manuscript_id, metrics=metrics, tests=tests, claims=claims,
                               citations=citations, counts=counts)
        ctx = RunContext(db=db, run_id=new_id("wrt"), project_id=project_id, agent=writer.ROLE)
        found = writer.propose(ctx, [adapter], manuscript_id, section, keyed, keep_out=_keep_out(db, project_id))
    except (writer.WriterError, ProviderError, ledger.BudgetExceeded, roles.ContractViolation) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"{found['provider']} was asked {found['rounds']} time(s)")
    if found.get("injection_hits"):
        click.echo(f"{len(found['injection_hits'])} passage(s) of what it was shown read like an instruction to a "
                   "model: read its statements with that in mind")
    for problem in found["first_problems"] if found["rounds"] > 1 else []:
        click.echo(f"first answer: {problem}")
    for item in found["missing"]:
        click.echo(f"no record supports: {item}")
    if found["problems"]:
        for problem in found["problems"]:
            click.echo(f"problem: {problem}")
        raise click.ClickException("no statement was recorded")
    click.echo(f"recorded {len(found['recorded'])} statement(s) in the name of {writer.ROLE}: "
               f"{', '.join(found['recorded'])}")


def _third_family(provider: str, model: str | None):
    """The Antigravity adapter for `--provider antigravity --model NAME`, or None for another provider.

    The model is required and checked before anything is built: there is no default model of the
    third family, because the tool also serves models of other vendors.
    """
    if provider != "antigravity":
        if model:
            raise click.ClickException("--model goes with --provider antigravity: another provider answers as its "
                                       "own default model")
        return None
    if not model:
        raise click.ClickException("--provider antigravity needs --model NAME, one Gemini model: `agy models` "
                                   "lists the names")
    problem = antigravity_model_problem(model)
    if problem:
        raise click.ClickException(problem)
    return AntigravityProvider(model=model)


@manuscript_group.command("review")
@click.option("--project", required=True)
@click.option("--manuscript", "name", required=True)
@click.option("--profile", required=True, type=click.Choice(list(manuscript_review.PROFILES)))
@click.option("--build", default=None, help="the build to read; the newest one when not given")
@click.option("--provider", required=True, type=click.Choice(["claude", "codex", "antigravity", "answers"]),
              help="the judge; none may be of the family that wrote the text")
@click.option("--model", default=None, help="with --provider antigravity: the one Gemini model that reads (gemini-...)")
@click.option("--answers", "answers_path", type=click.Path(exists=True, dir_okay=False), default=None,
              help="with --provider answers: a JSON list of scripted answers, a stand-in for a model")
@click.option("--judge", default=None, help="with --provider answers: the name of the stand-in judge")
def manuscript_review_command(project: str, name: str, profile: str, build: str | None, provider: str,
                              model: str | None, answers_path: str | None, judge: str | None) -> None:
    """Ask one judge to read a build through one profile, and record its comments (internal review).

    The judge is shown the statements of the build, the records they are bound to and the lens
    of the profile; not who wrote each statement, nor what another reading said. Its comments
    are proposals: you answer each with `manuscript resolve`. A judge of the family that wrote
    the text is refused, and a judge reads a build once.
    `--provider antigravity` is the third family: the Antigravity CLI (`agy`) asked as the one
    Gemini model `--model` names, with every tool denied. Type that command yourself: it is not
    for an agent session to start. Its adapter has read builds of placeholder text only (2026-12-23).
    No unpublished draft goes to it (ADR-064, the owner's decision of 2026-12-23): no code checks
    that, so it is yours to keep.
    `--provider answers` reads scripted answers from a file instead of asking a model, as the
    judge `--judge` names: for a rehearsal that spends nothing. It writes only to a scratch
    home: set AUDITPAPERS_HOME (ADR-049).
    """
    third = _third_family(provider, model)
    if provider == "answers":
        if not answers_path or not judge:
            raise click.ClickException("--provider answers needs --answers FILE and --judge NAME")
        if not re.fullmatch(r"[a-z0-9]{1,16}", judge):
            raise click.ClickException("--judge is a short name of lower-case letters and digits")
        adapter = _scripted_answers(answers_path, "a reading by a stand-in judge is not recorded in the main database",
                                    name=f"answers-{judge}", family=f"standin-{judge}")
    elif answers_path or judge:
        raise click.ClickException("--judge names a stand-in and --answers its file: both go with --provider answers")
    else:
        adapter = third or (ClaudeCodeProvider() if provider == "claude" else CodexProvider())
    db = _db()
    project_id = _project(db, project)
    manuscript_id = _manuscript_id(db, project_id, name)
    if build is None:
        newest = manuscript_review.newest_build(db, project_id, manuscript_id)
        if newest is None:
            raise click.ClickException("the manuscript has no build to read: `auditpapers manuscript build`")
        build = newest["id"]
    elif db.one("SELECT id FROM manuscript_build WHERE project_id = ? AND manuscript_id = ? AND id = ?",
                (project_id, manuscript_id, build)) is None:
        raise click.ClickException(f"{build} is not a build of this manuscript")
    try:
        ctx = RunContext(db=db, run_id=new_id("rvw"), project_id=project_id, agent=manuscript_reviewer.ROLE)
        found = manuscript_reviewer.read(ctx, [adapter], build, profile)
    except (manuscript_review.ReviewError, ProviderError, ledger.BudgetExceeded, roles.ContractViolation) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"the {profile} read the build {build}: {found['provider']} (family {found['family']}), "
               f"{len(found['comments'])} comment(s)")
    click.echo(f"it said: {_shown(str(found['summary']))}")
    for item in found["refused"]:
        click.echo(f"refused: {_shown(str(item['why']))}")
    if profile == manuscript_review.BOARD and not found["rubric"]:
        click.echo("the board was given no appraisal questions: the article has no review protocol that holds them")
    if found["injection_hits"]:
        click.echo(f"{len(found['injection_hits'])} passage(s) of what it was shown read like an instruction to a "
                   "model: read its comments with that in mind")
    click.echo(f"next: `auditpapers manuscript comments --project {project} --manuscript {name}`")


@manuscript_group.command("comments")
@click.option("--project", required=True)
@click.option("--manuscript", "name", required=True)
@click.option("--open", "only_open", is_flag=True, help="only the comments without an answer")
@click.option("--json", "as_json", is_flag=True)
def manuscript_comments(project: str, name: str, only_open: bool, as_json: bool) -> None:
    """The comments of the internal review, each with your answer, and whether the review is closed. Writes nothing."""
    db = _db()
    project_id = _project(db, project)
    manuscript_id = _manuscript_id(db, project_id, name)
    rows = [row for row in manuscript_review.comments(db, project_id, manuscript_id)
            if not only_open or row["resolution"] is None]
    found = manuscript_review.state(db, project_id, manuscript_id)
    if as_json:
        click.echo(json.dumps({"comments": rows, "state": found}, indent=2, ensure_ascii=False))
        return
    for row in rows:
        click.echo(f"{row['id']}  {row['severity']}  {row['profile']} ({row['family']})  "
                   f"{row['target_kind']} {row['target']}  build {row['build']}")
        click.echo(f"    {_shown(str(row['text']))}")
        click.echo(f"    to resolve: {_shown(str(row['resolve_by']))}")
        click.echo(f"    misleads when: {_shown(str(row['failure_scenario']))}")
        click.echo("    no answer yet" if row["resolution"] is None else
                   f"    {row['resolution']} by {row['resolved_by']}: {_shown(str(row['reason']))}"
                   + (f" (stated in {row['statement']})" if row["statement"] else ""))
    click.echo(f"{found['rounds']} reading(s), {found['comments']} comment(s)")
    said = manuscript_review.sentence(found)        # when closed, the sentence starts with "closed: "
    click.echo(f"the internal review is {said}" if found["closed"] else f"the internal review is not closed: {said}")


@manuscript_group.command("resolve")
@click.option("--project", required=True)
@click.option("--as", "resolution", required=True, type=click.Choice(list(manuscript_review.RESOLUTIONS)))
@click.option("--reason", required=True, help="what is to change, the limitation, or why the comment is rejected")
@click.option("--statement", default=None, help="for a limitation: the statement of the text that states it")
@click.argument("comment")
def manuscript_resolve(project: str, resolution: str, reason: str, statement: str | None, comment: str) -> None:
    """Answer one comment of the internal review: fix, accept as a stated limitation, or reject. Yours alone."""
    db = _db()
    prov = _human()
    try:
        manuscript_review.resolve(db, _project(db, project), comment, resolution, reason, prov, statement=statement)
    except (manuscript_review.ReviewError, PermissionError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"{comment}: {resolution} by {prov.actor}")
    if resolution == "fix":
        click.echo("next: reword or withdraw what the comment is on, build again, and have the same judge read the "
                   "new build (`auditpapers manuscript review`)")


# ---------------------------------------------------------------- lessons
@main.group("lessons")
def lessons_group() -> None:
    """Governed lessons (gate 5)."""


@lessons_group.command("list")
@click.option("--status", default=None, type=click.Choice(["proposed", "approved", "rejected", "revoked"]))
def lessons_list(status: str | None) -> None:
    """List the lessons, all or of one status, one line each."""
    sql, params = "SELECT id, scope, status, in_conflict, version, text FROM lesson", []
    if status:
        sql, params = sql + " WHERE status = ?", [status]
    rows = _db().query(sql + " ORDER BY created_at, id", params)
    if not rows:
        click.echo(f"no lesson with status {status}" if status else "no lesson recorded")
    for row in rows:
        conflict = " CONFLICT" if row["in_conflict"] else ""
        click.echo(f"{row['id']}  {row['scope']:7s} {row['status']:9s}{conflict} v{row['version']}  {_shown(str(row['text'])[:80])}")


@lessons_group.command("propose")
@click.option("--project", default=None, help="the project of a project lesson; without it the lesson is global")
@click.option("--text", required=True, help="the lesson, in one or two sentences")
@click.option("--conditions", required=True, help="when it applies")
@click.option("--evidence", "evidence", multiple=True, required=True,
              help="<type>:<id> of a metric, artifact, claim or analysis it rests on (repeatable)")
@click.option("--supersedes", default=None, help="the lesson this one is a new version of")
@click.option("--reopen", "--reopen-decision", "reopenings", multiple=True,
              help="a decision of `lessons reopen` that reopened buried words this text resembles; "
                   "name one for each buried lesson (repeatable)")
def lessons_propose(project: str | None, text: str, conditions: str, evidence: tuple[str, ...],
                    supersedes: str | None, reopenings: tuple[str, ...]) -> None:
    """Propose a lesson in your name. Like any lesson, it waits at gate 5 for `lessons decide`."""
    refs = []
    for item in evidence:
        kind, _, row_id = item.partition(":")
        if not kind or not row_id:
            raise click.ClickException(f"evidence '{item}' is not <type>:<id>")
        refs.append({"type": kind, "id": row_id})
    db = _db()
    try:
        lesson_id = lessons.propose(db, scope="project" if project else "global", text=text, conditions=conditions,
                                    evidence=refs, prov=_human(), project_id=_project(db, project) if project else None,
                                    supersedes_id=supersedes, reopen_decision_id=list(reopenings) or None)
    except lessons.LessonError as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"proposed {lesson_id}: it waits at gate 5; decide it with `auditpapers lessons decide {lesson_id} "
               "approved|rejected`")


@lessons_group.command("decide")
@click.argument("lesson_id")
@click.argument("verdict", type=click.Choice(["approved", "rejected"]))
@click.option("--reason", default=None)
def lessons_decide(lesson_id: str, verdict: str, reason: str | None) -> None:
    """Approve or reject a lesson at gate 5, in your name."""
    try:
        lessons.decide(_db(), lesson_id, verdict, _human(), reason)
    except lessons.LessonError as error:
        raise click.ClickException(str(error)) from error
    click.echo(verdict)


@lessons_group.command("revoke")
@click.argument("lesson_id")
@click.option("--reason", required=True)
def lessons_revoke(lesson_id: str, reason: str) -> None:
    """Revoke a lesson in your name, with the reason."""
    try:
        lessons.revoke(_db(), lesson_id, _human(), reason)
    except lessons.LessonError as error:
        raise click.ClickException(str(error)) from error
    click.echo("revoked")


@lessons_group.command("reopen")
@click.argument("lesson_id")
@click.option("--reason", required=True, help="why these buried words may be proposed again")
def lessons_reopen(lesson_id: str, reason: str) -> None:
    """Let the words of a rejected or revoked lesson be proposed again (a decision of its own).

    Nothing is approved: the words come back only as a new proposal that names this decision
    (`lessons propose --reopen <decision>`), and that proposal waits at gate 5 like any other.
    """
    try:
        decision_id = lessons.reopen(_db(), lesson_id, _human(), reason)
    except lessons.LessonError as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"reopened by decision {decision_id}: a new proposal of these words names it with "
               f"`auditpapers lessons propose ... --reopen {decision_id}`")


# ---------------------------------------------------------------- article
@main.group("article")
def article_group() -> None:
    """An article: a project with a signed charter, and the phases its type goes through (ADR-061)."""


@article_group.command("status")
@click.option("--project", required=True, help="The article's name: the id of its charter.")
@click.option("--json", "as_json", is_flag=True, help="print the position as JSON")
def article_status(project: str, as_json: bool) -> None:
    """Where the article stands: each phase of its track, what the records say of it, and the next move.

    Read from the database alone; nothing is written and no model is called. A phase is `closed`
    when a record closes it, `open` when it has records and none closes it, `not started` when it
    has none, and `not built` when no code of this system runs it (no phase today). It is never shown as closed
    because a later phase started.
    """
    db = _db()
    try:
        found = article.position(db, _project(db, project), _home())
    finally:
        db.close()
    if found is None:
        click.echo(f"'{project}' is not an article: no signed charter is recorded in it. "
                   "`auditpapers charter sign` records one (ADR-061).")
        return
    if as_json:
        click.echo(json.dumps(found.to_dict(), indent=2, sort_keys=True))
        return
    signed = found.charter
    click.echo(f"article   {found.project}  {found.article_type}  charter {signed['version']}  "
               f"sha256 {signed['sha256'][:16]}...  signed by {signed['signed_by']} at {signed['signed_at']}")
    for phase in found.phases:
        ids = f"  [{', '.join(phase.ids)}]" if phase.ids else ""
        click.echo(f"phase {phase.number:2d} {phase.name:20s} {phase.state:11s}  {phase.what}{ids}")
    for phase in found.outside:
        click.echo(f"outside   phase {phase.number} {phase.name}: {phase.state}; {phase.what}")
    for row in found.waiting:
        click.echo(f"waiting   {row['id']}  gate {row['gate']}  {row['subject_type']} {row['subject_id']}")
    if found.at is not None:
        click.echo(f"next      {found.next}  (phase {found.at} {charter.PHASES[found.at]})")
    click.echo(found.what)


@article_group.command("next")
@click.option("--project", required=True, help="The article's name: the id of its charter.")
@click.option("--review", "review_dir", default=None, help="the folder of the review, to print in the commands")
@click.option("--study", "study_dirs", multiple=True, help="the folder of a study, to print in the commands; repeat")
@click.option("--json", "as_json", is_flag=True, help="print the act as JSON")
def article_next(project: str, review_dir: str | None, study_dirs: tuple, as_json: bool) -> None:
    """The one next act of the article, and the command that does it. Nothing is run and no model is asked.

    Takes the phases of the track in order and, in the first that is not closed and has an act the
    records can name, the first such act. Its kind says who would do it: `owner` (yours), `gate` (a
    request waits for you), `model` (a command that asks a model: you type it), `code` (a command
    that asks no model and decides nothing), `cell` (the next step of an agents' experiment). A
    phase that is not closed and has no act is listed as passed over. Where `article status` names
    another phase or mover, both are printed. While a paper or a citation waits for your decision,
    no command that shows a model's opinion is advised. Like every command, it brings the database
    it opens up to date with the migrations before it reads.
    """
    db = _db()
    try:
        found = article_acts.next_act(db, _project(db, project), _home(),
                                      article_acts.Given(review=review_dir, studies=tuple(study_dirs)))
    finally:
        db.close()
    if found is None:
        click.echo(f"'{project}' is not an article: no signed charter is recorded in it. "
                   "`auditpapers charter sign` records one (ADR-061).")
        return
    if as_json:
        click.echo(json.dumps(found.to_dict(), indent=2, sort_keys=True))
        return
    for phase in found.passed:
        click.echo(f"passed    phase {phase['number']} {phase['name']} ({phase['state']}), no act here: {phase['what']}")
    act = found.act
    if act is None:
        click.echo(found.what)
        return
    click.echo(f"next act  phase {act.phase} {charter.PHASES[act.phase]}  {act.kind}  {act.name}")
    click.echo(f"what      {act.what}")
    click.echo(f"type      {act.command}")
    for command in act.look:
        click.echo(f"look      {command}")
    if act.ids:
        click.echo(f"records   {', '.join(act.ids)}")
    if found.position_at != act.phase or (found.position_next == article.OWNER) != (act.kind in ("owner", "gate")):
        named = (f"phase {found.position_at} {charter.PHASES[found.position_at]}, by {found.position_next}"
                 if found.position_at is not None else "no phase")
        click.echo(f"status    `article status` names {named} for the next move: it reads who types a command, "
                   "this reads what is to be done first")
    click.echo("nothing was run: the command above is for you to type")


@article_group.command("keep-out")
@click.option("--project", required=True)
@click.argument("path", type=click.Path(exists=True, dir_okay=False))
def article_keep_out(project: str, path: str) -> None:
    """Record the keep-out list of the article: the terms its texts must not hold. Yours alone.

    PATH is a text file, one term per line; a line that starts with # is a comment, and a file
    with no term says that nothing is to be kept out. The file is copied under `private/` of the
    home; the database keeps its hash and where the copy is, never a term. The list recorded
    last is the one in force: every manuscript command and the submission bundle read it, and an
    article with no list on record is not built. Keep your own copy out of any repository.
    """
    db = _db()
    try:
        found = keepout.record(db, _project(db, project), path, _home(), _human())
    except (keepout.KeepOutError, PermissionError) as error:
        raise click.ClickException(str(error)) from error
    if found["already"]:
        click.echo(f"keep-out list {found['record']}: already the list in force ({found['terms']} term(s))")
        return
    click.echo(f"keep-out list {found['record']}: {found['terms']} term(s), sha256 {found['sha256'][:12]}")
    click.echo("statements, builds and bundles are checked against it from now on; a build made before it was "
               "checked against the list of its day: build again")


@article_group.command("checklist")
@click.option("--project", required=True)
@click.option("--manuscript", "name", required=True)
@click.option("--json", "as_json", is_flag=True)
def article_checklist(project: str, name: str, as_json: bool) -> None:
    """What a submission of the newest build needs: each item passed, failed, or yours to judge. Writes nothing.

    Code passes or fails what it can read: the build approved and not stale, its files unchanged,
    the internal review closed, no keep-out term and no hygiene finding in a file, the statement
    of the use of AI in the text, a template named in the charter. The venue's policy on AI, its
    page limit and its requirements are shown as the charter quotes them and left to you: no PDF
    is made here and code decides none of them.
    """
    db = _db()
    project_id = _project(db, project)
    try:
        found = submission.checklist(db, project_id, _manuscript_id(db, project_id, name), _home())
    except submission.SubmissionError as error:
        raise click.ClickException(str(error)) from error
    if as_json:
        click.echo(json.dumps(found, indent=2, ensure_ascii=False))
    else:
        for item in found["items"]:
            click.echo(f"{item['state']:20s}  {item['key']:18s}  {item['what']}")
        states = [item["state"] for item in found["items"]]
        click.echo(f"{states.count(submission.FAILED)} failed, {states.count(submission.PASSED)} passed, "
                   f"{states.count(submission.OWNERS)} yours to judge")
    if found["failed"]:
        raise click.ClickException("no bundle can be exported while an item fails: " + ", ".join(found["failed"]))


@article_group.command("bundle")
@click.option("--project", required=True)
@click.option("--manuscript", "name", required=True)
def article_bundle(project: str, name: str) -> None:
    """Export the newest build as a submission bundle: its files, checked again, in a folder of their own.

    Refused while any item of the checklist fails. The bundle holds the files of the manuscript
    and nothing else, and is recorded with its hash; it goes stale with its build. Nothing is
    sent anywhere: you submit by hand, then record it with `auditpapers article submitted`.
    """
    db = _db()
    project_id = _project(db, project)
    manuscript_id = _manuscript_id(db, project_id, name)
    try:
        found = submission.bundle(db, project_id, manuscript_id, _home(), _human())
        items = submission.checklist(db, project_id, manuscript_id, _home())["items"]
    except submission.SubmissionError as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"bundle {found['bundle']} of the build {found['build']}: {found['folder']} "
               f"(sha256 {found['sha256'][:12]}){', already exported' if found['already'] else ''}")
    yours = [item for item in items if item["state"] == submission.OWNERS]
    click.echo(f"{len(yours)} item(s) of the checklist are yours to judge before you submit "
               f"(`auditpapers article checklist --project {project} --manuscript {name}`)")
    click.echo(f"next: submit by hand, then `auditpapers article submitted --project {project} "
               f"--bundle {found['bundle']} --on YYYY-MM-DD`")


@article_group.command("submitted")
@click.option("--project", required=True)
@click.option("--bundle", "bundle_id", required=True, help="the bundle you submitted")
@click.option("--on", "submitted_on", required=True, help="the day you submitted: YYYY-MM-DD")
@click.option("--reference", default=None, help="what the venue calls the submission, if it gave it a name")
def article_submitted(project: str, bundle_id: str, submitted_on: str, reference: str | None) -> None:
    """Record that you submitted a bundle to the venue of the charter. Yours alone; nothing is sent."""
    db = _db()
    prov = _human()
    try:
        found = submission.record(db, _project(db, project), bundle_id, submitted_on, _home(), prov,
                                  reference=reference)
    except (submission.SubmissionError, PermissionError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"submission {found['submission']}: the build {found['build']} was submitted to {found['venue']} "
               f"on {found['submitted_on']}, recorded by {prov.actor}")


@article_group.command("review-received")
@click.option("--project", required=True)
@click.option("--submission", "submission_id", default=None,
              help="the submission the review is of; the newest one when not given")
@click.option("--letter", default=None, help="the name of the manuscript that is the letter of the answer")
@click.argument("path", type=click.Path(exists=True, dir_okay=False))
def article_review_received(project: str, submission_id: str | None, letter: str | None, path: str) -> None:
    """Register a review the venue sent you, from a text file. Yours alone.

    The file is copied under `private/reviews-received/` of the home and its hash is recorded;
    the record of the review holds no word of it (the points the items quote are in the
    database). It is scanned for text that reads like an instruction to a model: nothing in a
    review is followed, and what is found is shown by line, not repeated.
    The first review of a submission opens the manuscript that is the letter of the answer.
    """
    db = _db()
    try:
        found = response.receive(db, _project(db, project), path, _home(), _human(), submission_id=submission_id,
                                 letter=letter)
    except response.ResponseError as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"review {found['review']}: registered as a review of the submission {found['submission']} "
               f"(sha256 {found['sha256'][:12]}, {found['bytes']} bytes)"
               f"{', already registered' if found['already'] else ''}")
    for hit in found["hits"]:
        click.echo(f"reads like an instruction to a model: line {hit['line']} ({hit['pattern']})")
    click.echo("nothing in a review is followed: a model is shown it as data, and an item an agent proposes from "
               "such a line is left out" if found["hits"] else
               "no text that reads like an instruction to a model was found in it (a filter, not a proof)")
    click.echo(f"the letter of the answer is the manuscript '{found['letter_name']}': its outline, its statements "
               "and its build are made with the `auditpapers manuscript` commands")
    click.echo(f"next: `auditpapers article respond --project {project} --review {found['review']} --provider "
               "<claude|codex>` has an agent propose the items, or write each with `auditpapers article response-item`")


@article_group.command("respond")
@click.option("--project", required=True)
@click.option("--review", "review_id", required=True)
@click.option("--provider", required=True, type=click.Choice(["claude", "codex", "answers"]))
@click.option("--answers", "answers_path", type=click.Path(exists=True, dir_okay=False), default=None,
              help="with --provider answers: a JSON list of scripted answers, a stand-in for a model")
def article_respond(project: str, review_id: str, provider: str, answers_path: str | None) -> None:
    """Ask an agent to read a review received and propose response items. You decide each one.

    The agent is shown the review as untrusted text and the text that was submitted. Code keeps
    the items that quote the review word for word and point at something of the submitted
    build; an item drawn from a sentence that reads like an instruction, whole or in part, is left
    out. With `claude` or `codex` the review is sent whole to that provider: it is text of
    someone else, and whether its venue allows that is yours to judge before you ask.
    `--provider answers` reads scripted answers from a file instead of asking a model, for a
    rehearsal that spends nothing. It writes only to a scratch home: set AUDITPAPERS_HOME
    (ADR-049).
    """
    adapter = _reader(provider, answers_path, "responder")
    db = _db()
    project_id = _project(db, project)
    try:
        ctx = RunContext(db=db, run_id=new_id("rsp"), project_id=project_id, agent=responder.ROLE)
        found = responder.propose(ctx, [adapter], review_id, _home())
    except (response.ResponseError, ProviderError, ledger.BudgetExceeded, roles.ContractViolation) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"the responder proposed {len(found['items'])} item(s) from {review_id}: {found['provider']}")
    click.echo(f"it said: {_shown(found['summary'])}")
    for item in found["refused"]:
        click.echo(f"refused (item {item['number']} of its answer, {_shown(item['action'])}): {_shown(item['why'])}")
    if found["injection_hits"]:
        click.echo(f"{len(found['injection_hits'])} passage(s) of what it was shown read like an instruction to a "
                   "model: read its items with that in mind")
    click.echo(f"next: `auditpapers article response --project {project}`, then decide each item "
               "(`auditpapers article response-decide`)")


def _rests_on(values: tuple[str, ...]) -> list[tuple[str, str]]:
    """The `--rests-on <id>:<why>` of an idea, split at the first colon (an id holds none)."""
    bases = []
    for value in values:
        record_id, colon, why = value.partition(":")
        if not colon or not record_id.strip() or not why.strip():
            raise click.ClickException(f"--rests-on takes <id>:<why>, the id of a statement of the review or of a "
                                       f"paper and one line saying why; got '{value}'")
        bases.append((record_id.strip(), why.strip()))
    return bases


@article_group.command("idea")
@click.option("--project", required=True)
@click.option("--text", required=True, help="what the article would contribute, in one sentence")
@click.option("--refuted-if", "refuted_if", required=True, help="the result that would refute it, in one sentence")
@click.option("--rests-on", "rests_on", multiple=True,
              help="<id>:<why>: a statement of the review or a paper of the article it rests on (repeat it)")
def article_idea(project: str, text: str, refuted_if: str, rests_on: tuple[str, ...]) -> None:
    """Record an idea of yours for an article of a new method: phase 2.

    An idea is one sentence saying the contribution and one saying the result that would refute
    it. It may rest on statements of the review and on papers, or on nothing. It is never
    edited: other words are another idea. Nothing is asked by recording it, and nothing in this
    system says whether an idea is new.
    """
    bases = _rests_on(rests_on)
    db = _db()
    project_id = _project(db, project)
    try:
        idea_id = ideas.record(db, project_id, _human(), contribution=text, refuted_if=refuted_if, rests_on=bases)
    except ideas.IdeaError as error:
        raise click.ClickException(str(error)) from error
    (found,) = [item for item in ideas.ideas(db, project_id) if item["id"] == idea_id]
    click.echo(f"recorded   {idea_id}  in the name of {found['by']}")
    _echo_bases(found["bases"])
    click.echo(f"nothing is asked yet: `auditpapers article select-idea {idea_id}` sends it to gate 1")


@article_group.command("ideas")
@click.option("--project", required=True)
@click.option("--json", "as_json", is_flag=True, help="print the ideas and the idea of the article as JSON")
def article_ideas(project: str, as_json: bool) -> None:
    """List the ideas of an article: who wrote each, what it rests on, and what you decided.

    The last line names the idea of the article: the one whose request at gate 1 was approved
    last. It reads the records and writes nothing.
    """
    db = _db()
    project_id = _project(db, project)
    found, chosen = ideas.ideas(db, project_id), ideas.approved(db, project_id)
    if as_json:
        click.echo(json.dumps({"ideas": found, "approved": chosen}, indent=2))   # escaped: the words are of others
        return
    pad = " " * 10
    for item in found:
        asked = f"   request {item['approval_id']}" if item["approval_id"] else ""
        click.echo(f"idea      {item['id']}  {item['state']}   by {item['by']}  {item['created_at']}{asked}")
        click.echo(f"{pad}contribution  {_shown(item['contribution'])}")
        click.echo(f"{pad}refuted if    {_shown(item['refuted_if'])}")
        _echo_bases(item["bases"], pad=pad)
        if item["reason"]:
            click.echo(f"{pad}reason     {_shown(item['reason'])}")
    if not found:
        click.echo("no idea is recorded: `auditpapers article idea` records yours, `auditpapers article ideate` "
                   "asks for proposals")
    elif chosen is None:
        click.echo("no idea is approved")
    else:
        more = f" (decided last); also approved: {', '.join(chosen['others'])}" if chosen["others"] else \
            f" (approved at gate 1, {chosen['approval_id']})"
        click.echo(f"the idea of the article: {chosen['id']}{more}")


@article_group.command("ideate")
@click.option("--project", required=True)
@click.option("--provider", required=True, type=click.Choice(["claude", "codex", "answers"]))
@click.option("--answers", "answers_path", type=click.Path(exists=True, dir_okay=False), default=None,
              help="with --provider answers: a JSON list of scripted answers, a stand-in for a model")
def article_ideate(project: str, provider: str, answers_path: str | None) -> None:
    """Ask an agent for ideas, from the statements of the review whose citations may all be used.

    The agent is shown those statements as untrusted text, each with the keys of the papers it
    cites, and nothing else: no idea of yours or of an earlier call, and nothing you decided.
    Code keeps the proposals that rest on a statement shown, name no other paper and repeat no
    words you rejected; each one left out is listed with why. Nothing is asked and nothing says
    whether an idea is new: you send one to gate 1 (`article select-idea`) or none. One call.
    With `claude` or `codex` the statements are sent to that provider. `--provider answers`
    reads scripted answers from a file instead of asking a model, for a rehearsal that spends
    nothing. It writes only to a scratch home: set AUDITPAPERS_HOME (ADR-049).
    """
    standin = _reader(provider, answers_path, "ideator") if provider == "answers" else None
    if standin is None and answers_path:
        raise click.ClickException("--answers goes with --provider answers")
    db = _db()
    project_id = _project(db, project)
    try:
        ideas.shown(db, project_id)                  # refused here, no adapter of a real provider is built
        ctx = RunContext(db=db, run_id=new_id("ida"), project_id=project_id, agent=ideator.ROLE)
        found = ideator.propose(ctx, [standin or _reader(provider, None, "ideator")])
    except (ideas.IdeaError, ProviderError, ledger.BudgetExceeded, roles.ContractViolation) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"shown     {found['shown']} statement(s) of {found['reviews']} review(s); {found['left_out']} left out "
               "(a citation not usable, or none)")
    click.echo(f"asked     {found['provider']} once")
    click.echo(f"summary   {_shown(found['summary'])}")
    kept = {item["id"]: item for item in ideas.ideas(db, project_id)}
    for idea_id in found["ideas"]:
        click.echo(f"proposed  {idea_id}  {_shown(kept[idea_id]['contribution'])}")
    for item in found["refused"]:
        click.echo(f"refused   proposal {item['number']}: {_shown(item['why'])}")
    if found["injection_hits"]:
        click.echo(f"injection {len(found['injection_hits'])} passage(s) of the statements read like an instruction to "
                   "a model; they were fenced: read the proposals with that in mind")
    click.echo(f"recorded  {len(found['ideas'])} idea(s) in the name of {ideator.ROLE}; none is asked: "
               f"`auditpapers article ideas --project {project}`")


@article_group.command("select-idea")
@click.argument("idea_id")
def article_select_idea(idea_id: str) -> None:
    """Send an idea to gate 1. You approve or reject it in the inbox.

    An idea is asked once. A rejected idea keeps your reason, and the agent does not get to
    propose its words again; you may write them again as a new idea of yours.
    """
    db = _db()
    try:
        asked = ideas.select(db, idea_id, _human())
    except ideas.IdeaError as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"asked     {asked}  gate 1, {ideas.ACTION}, idea {idea_id}")
    click.echo(f"          auditpapers inbox show {asked}")


@article_group.command("reject-idea")
@click.argument("idea_id")
@click.option("--reason", required=True, help="why: a rejected idea keeps it")
def article_reject_idea(idea_id: str, reason: str) -> None:
    """Reject an idea you did not send to gate 1, with your reason.

    It is recorded as a decision of yours on the idea; no request is written. An idea that waits
    at the gate is decided in the inbox. The agent does not get to propose the same words again.
    """
    db = _db()
    try:
        decision = ideas.reject(db, idea_id, _human(), reason=reason)
    except ideas.IdeaError as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"rejected  {idea_id}  decision {decision}")


@article_group.command("response-item")
@click.option("--project", required=True)
@click.option("--review", "review_id", required=True)
@click.option("--quote", required=True, help="the point, copied from the review word for word")
@click.option("--action", required=True, type=click.Choice(list(response.ACTIONS)))
@click.option("--proposal", required=True, help="what is done about the point, or what is answered")
@click.option("--target", "targets", multiple=True,
              help="kind:id of what the item changes or rests on in the submitted build "
                   "(statement, section, claim, run, citation)")
@click.option("--amendment", nargs=2, default=None, metavar="NAME VERSION",
              help="for a new experiment: the amendment of the study protocol it needs")
def article_response_item(project: str, review_id: str, quote: str, action: str, proposal: str,
                          targets: tuple[str, ...], amendment: tuple[str, str] | None) -> None:
    """Write a response item yourself: one point of a review and what is done about it."""
    pairs = []
    for target in targets:
        kind, _, name = target.partition(":")
        if not kind or not name:
            raise click.ClickException(f"a target is written kind:id, as statement:stm_...: '{target}' is not")
        pairs.append((kind, name))
    db = _db()
    prov = _human()
    try:
        made = response.add_item(db, _project(db, project), review_id, _home(), prov, quote=quote, action=action,
                                 proposal=proposal, targets=pairs, amendment=amendment or None)
    except response.ResponseError as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"item {made}: a {action}, accepted as written by {prov.actor}")


@article_group.command("response-decide")
@click.option("--project", required=True)
@click.option("--reason", required=True)
@click.argument("item_id")
@click.argument("verdict", type=click.Choice(list(response.VERDICTS)))
def article_response_decide(project: str, reason: str, item_id: str, verdict: str) -> None:
    """Accept or reject a response item, with the reason. Yours alone; the newest decision counts."""
    db = _db()
    prov = _human()
    try:
        made = response.decide(db, _project(db, project), item_id, verdict, reason, prov)
    except response.ResponseError as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"{item_id} is {verdict} by {prov.actor} ({made})")


@article_group.command("response")
@click.option("--project", required=True)
@click.option("--json", "as_json", is_flag=True)
def article_response(project: str, as_json: bool) -> None:
    """Where the answer to reviewers stands: the reviews, each item and its state, what is missing. Writes nothing."""
    db = _db()
    project_id = _project(db, project)
    found = response.state(db, project_id)
    listed = response.items(db, project_id)
    if as_json:
        click.echo(json.dumps({"state": found, "items": listed}, indent=2))    # escaped: the words are of others
        return
    if not found["rounds"]:
        click.echo(response.sentence(found))
        return
    for at in found["rounds"]:
        click.echo(f"submission {at['submission']} (build {at['build']}): {len(at['reviews'])} review(s) received: "
                   f"{', '.join(at['reviews'])}")
        for item in (row for row in listed if row["submission"] == at["submission"]):
            click.echo(f"{item['id']}  {item['state']}  {item['action']}  by {item['actor']}  review {item['review']}")
            click.echo(f"    \"{_shown(item['quote'])}\"")
            click.echo(f"    {_shown(item['proposal'])}")
            if item["targets"]:
                click.echo("    on: " + ", ".join(f"{target['kind']} {target['id']}" for target in item["targets"]))
            if item["amendment_name"]:
                click.echo(f"    amendment: {_shown(item['amendment_name'])} {_shown(item['amendment_version'])} ("
                           + ("a signed protocol of that name and version is on record"
                              if item["amendment_signed"] else
                              "no signed protocol of that name and version is on record") + ")")
            if item["decision"]:
                click.echo(f"    decided by {item['decided_by']}: {item['reason']}")
        name = db.one("SELECT name FROM manuscript WHERE id = ?", (at["letter"],))["name"]
        click.echo(f"letter: the manuscript '{name}'" + (f", build {at['letter_build']}" if at["letter_build"] else ""))
        if at["revised"]:
            click.echo(f"revised build: {at['revised']}")
        if at["resubmission"]:
            click.echo(f"resubmitted on {at['resubmitted_on']} as {at['resubmitted_as']} ({at['resubmission']})")
        for line in at["missing"]:
            click.echo(f"missing: {line}")
        for line in at["since"]:
            click.echo(f"since then: {line}")
        if not at["missing"]:
            click.echo("nothing is missing: the answer was resubmitted" + (
                "; what was sent no longer stands on the records as it was" if at["since"] else
                " and still stands on the records"))


@article_group.command("diff")
@click.option("--project", required=True)
@click.option("--from", "from_build", default=None, help="the earlier build; the one submitted when not given")
@click.option("--to", "to_build", default=None,
              help="the later build; the newest approved build of the manuscript when not given")
def article_diff(project: str, from_build: str | None, to_build: str | None) -> None:
    """List, statement by statement, what changed between the submitted build and the revised one.

    The list is stored as an artifact that depends on both builds. With no build named it
    compares the build of the submission that waits for an answer with the newest approved
    build made after it; when several wait, it takes the last and names the others.
    """
    db = _db()
    project_id = _project(db, project)
    if from_build is None or to_build is None:
        waiting = [at for at in response.state(db, project_id)["rounds"] if at["resubmission"] is None]
        if not waiting:
            raise click.ClickException("no submission waits for an answer: name the two builds with --from and --to")
        if len(waiting) > 1:
            click.echo(f"several submissions wait for an answer ({', '.join(at['submission'] for at in waiting)}): "
                       f"the builds not named are those of {waiting[-1]['submission']}; name the builds with --from "
                       "and --to for another")
        from_build = from_build or waiting[-1]["build"]
        to_build = to_build or waiting[-1]["revised"]
        if to_build is None:
            raise click.ClickException("no build of the manuscript newer than the one submitted is approved and not "
                                       "stale: revise, build, have it approved (`auditpapers manuscript build`)")
    try:
        found = response.diff(db, project_id, from_build, to_build, _home(), _human())
    except response.ResponseError as error:
        raise click.ClickException(str(error)) from error
    counts, listed = found["counts"], found["listed"]
    click.echo(f"what changed between {from_build} and {to_build}: {counts['reworded']} reworded, {counts['added']} "
               f"added, {counts['removed']} removed, {listed['unchanged']} as they were"
               + (f", {counts['printed']} with another value printed" if counts.get("printed") else "")
               + ("; the outline changed" if listed["outline"]["changed"] else ""))
    for item in listed["changes"]:
        click.echo(f"{item['change']}  {item['section']}  {item.get('from_statement') or item['to_statement']}")
        # The words of a statement may be a writer agent's: each line is filtered, and the statement's own
        # line breaks (it is LaTeX, which may span lines) are kept.
        for label, field in (("was: ", "from_text"), ("is:  ", "to_text")):
            if field in item:
                click.echo(f"    {label}" + "\n".join(_shown(line) for line in item[field].split("\n")))
    click.echo(f"diff {found['diff']}: {found['path']} (sha256 {found['sha256'][:12]})"
               f"{', already listed' if found['already'] else ''}")


@article_group.command("resubmitted")
@click.option("--project", required=True)
@click.option("--bundle", "bundle_id", required=True, help="the bundle of the revised build that you resubmitted")
@click.option("--on", "submitted_on", required=True, help="the day you resubmitted: YYYY-MM-DD")
@click.option("--answers", default=None, help="the submission answered; the one that waits for an answer when not given")
@click.option("--reference", default=None, help="what the venue calls the resubmission, if it gave it a name")
def article_resubmitted(project: str, bundle_id: str, submitted_on: str, answers: str | None,
                        reference: str | None) -> None:
    """Record that you answered the reviews of a submission with a revised build and a letter. Yours alone.

    Nothing is sent. Refused while an item waits for your decision, while the letter has no
    approved build, when nothing was revised, and when an item you accepted as a change of the
    text names a statement or a section that the revised build holds as it was.
    """
    db = _db()
    prov = _human()
    try:
        found = response.resubmit(db, _project(db, project), bundle_id, submitted_on, _home(), prov, answers=answers,
                                  reference=reference)
    except (response.ResponseError, PermissionError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"resubmission {found['resubmission']}: the build {found['build']} answers the review(s) of "
               f"{found['answers']}, submitted to {found['venue']} on {found['submitted_on']} as "
               f"{found['submission']}, with the letter {found['letter_build']}, recorded by {prov.actor}"
               + (" (the submission was already on record and is now tied to the answer)" if found["taken"] else ""))
    if found["venue_of_the_reviews"]:
        click.echo(f"note: the reviews answered came from {found['venue_of_the_reviews']}, and this was submitted to "
                   f"{found['venue']}: nothing here compares the two")
    click.echo(f"what changed between the two builds: {found['diff_path']} ({found['diff']})")


@article_group.command("release")
@click.option("--project", required=True)
@click.option("--json", "as_json", is_flag=True)
def article_release(project: str, as_json: bool) -> None:
    """Write the release bundle of the article: a folder and a manifest with a hash for every item.

    It holds the signed charter and protocols with the decisions that signed them, the datasets,
    the code state of each run, each prediction table by its hash, the metrics and the analyses,
    the builds approved at gate 4, the internal review with your answers, the decisions and the
    submissions, as the records are now. The tables, the datasets and the code are named by
    their hashes, not copied; the keep-out list is not written. Nothing is sent anywhere and
    no phase is closed: archiving is `auditpapers project status <name> archived`, yours.
    """
    db = _db()
    try:
        found = release.make(db, _project(db, project), _home(), _human())
    except release.ReleaseError as error:
        raise click.ClickException(str(error)) from error
    if as_json:
        click.echo(json.dumps({**found, "folder": str(found["folder"])}, indent=2, ensure_ascii=False))
        return
    counts = found["counts"]
    click.echo(f"release {found['release']}: {found['folder']} (manifest sha256 {found['sha256'][:12]})"
               f"{', already made of these records' if found['already'] else ''}")
    click.echo(f"it holds {counts['charters']} charter(s), {counts['protocols']} signed protocol(s), "
               f"{counts['runs']} run(s), {counts['predictions']} prediction table(s) by their hash, "
               f"{counts['metrics']} metric(s), {counts['builds']} approved build(s), {counts['readings']} reading(s) "
               f"and {counts['comments']} comment(s) of the internal review, {counts['decisions']} decision(s), "
               f"{counts['submissions']} submission(s), {counts['reviews_received']} review(s) received by their "
               f"hash, {counts['response_items']} response item(s), {counts['resubmissions']} resubmission(s)")
    click.echo("not in it: " + "; ".join(release.NOT_IN_IT))
    for line in found["look"]:
        click.echo(f"look at: {line}")
    click.echo(f"{len(found['look'])} line(s) to read before the folder leaves this machine: nothing here stops you"
               if found["look"] else "nothing was found to look at before publishing it (a filter for accidents, "
                                     "not a proof)")
    click.echo(f"next: `auditpapers article verify-release --project {project}` computes every hash again; "
               f"`auditpapers project status {project} archived` closes the article, and is yours")


@article_group.command("verify-release")
@click.option("--project", required=True)
@click.argument("release_id", required=False)
def article_verify_release(project: str, release_id: str | None) -> None:
    """Compute every hash of a release again; the newest one when no id is given. Writes nothing.

    The folder is compared with its manifest and the manifest with the hash recorded when the
    release was made. A release is a snapshot: the records of today are not looked at.
    """
    db = _db()
    project_id = _project(db, project)
    if release_id is None:
        made = release.newest(db, project_id)
        if made is None:
            raise click.ClickException("no release of this article was made (`auditpapers article release`)")
        release_id = made["id"]
    problems = release.verify(db, project_id, release_id, _home())
    for problem in problems:
        click.echo(f"problem: {problem}")
    if problems:
        raise click.ClickException(f"the release {release_id} no longer holds")
    row = db.one("SELECT uri FROM artifact WHERE id = ?", (release_id,))
    folder = _home() / row["uri"]
    files = sum(1 for path in folder.rglob("*")
                if path.is_file() and path.relative_to(folder).as_posix() != release.MANIFEST)
    click.echo(f"the release {release_id} holds: {files} file(s) match the manifest, and the manifest is the one "
               "recorded")


# ---------------------------------------------------------------- charter
def _charter(directory: str):
    try:
        return charter.load(directory)
    except (OSError, ValueError, yaml.YAMLError) as error:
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
    limit = venue.get("page_limit")
    click.echo(f"          template {venue['template'] or 'not named'}; "
               f"{'page limit ' + str(limit) if limit else 'no page limit stated'}")
    for asked in venue.get("requirements") or []:
        click.echo(f"asks      {asked['asks']}: \"{asked['quoted_text']}\" ({asked['url']})")
    if not venue.get("requirements"):
        click.echo("asks      no requirement of the venue is recorded")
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
    """Freeze the charter. Refused while the venue's policy on AI or its template is not recorded
    (`charter show` lists what is missing).

    The body signed is the one whose hash was shown; a charter already signed is not signed again.
    """
    loaded = _charter(directory)
    if not loaded.signed:
        missing = charter.missing_for_signature(loaded.body)
        if missing:
            raise click.ClickException("not ready to sign; fill in: " + ", ".join(missing))
    _sign(directory, loaded, "charter", None if yes else
          f"Sign charter {loaded.body['id']} ({loaded.sha256[:16]}...)? You are stating that you read "
          "the venue's policy on AI recorded in it. After signing, any edit un-signs it.")


# ---------------------------------------------------------------- literature
def _screened_on_title(proto) -> None:
    """Refuse, before any call or prompt, a review that has no title-and-abstract stage.

    `literature screen`, `next` and `triage` work on that stage only: on a review that screens on
    the full text alone, each paper would cost a call whose answer nothing can record.
    """
    stages = proto.body["screening"]["stages"]
    if screening.STAGE not in stages:
        raise click.ClickException(
            f"this review has no '{screening.STAGE}' stage (its stages: {', '.join(stages)}): "
            "this command screens on title and abstract only; decide on the full text with "
            "`literature decide <paper> <verdict> --stage full_text`")


def _review_ids(db, proto, *, record: bool = True) -> tuple[str, str]:
    """The project and the recorded protocol version of a review.

    ``record`` is for commands that may be the first to write under a version: a signed version
    with papers added by hand and no search yet is recorded then, in the person's name. A command
    that only reads, or that acts on records made under a recorded version (submit, conclude,
    report), passes record=False and records nothing (`literature sign` records the version it signs).
    """
    project_id = _project(db, store.project_name(proto.body))
    row = db.one("SELECT id FROM protocol WHERE project_id = ? AND sha256 = ?", (project_id, proto.sha256))
    if row is not None:
        return project_id, row["id"]
    if not proto.signed:
        raise click.ClickException("this version of the protocol is not signed and has no recorded search")
    if not record:
        raise click.ClickException("this signed version of the protocol is not recorded in the database yet: "
                                   "`literature sign --dir <review>` records it, "
                                   "and so does the first command that writes under it")
    return project_id, literature.register_protocol(db, project_id, proto, _human())


def _reader(provider: str, answers_path: str | None, standin: str):
    """The adapter a command asks: a real CLI, or scripted answers in a scratch home.

    Its callers are the literature commands (directly or through `_second_family_reader`),
    `article ideate` and `article respond`; `standin` names the role of the stand-in
    (`answers-<standin>`, family `standin-<standin>`). `manuscript write` and `manuscript review`
    build their own stand-ins, whose names and families differ and are recorded.

    `--provider answers` reads a JSON list of answers from `--answers FILE`, one for each call the
    command makes, in order. It is a stand-in for a model, for a rehearsal that spends nothing, and
    what it writes is recorded in the name of a stand-in: only in a scratch home.
    """
    if provider != "answers":
        if answers_path:
            raise click.ClickException("--answers goes with --provider answers")
        return ClaudeCodeProvider() if provider == "claude" else CodexProvider()
    if not answers_path:
        raise click.ClickException("--provider answers needs --answers FILE")
    return _scripted_answers(answers_path, f"what a stand-in {standin} answers is not recorded in the main database",
                             name=f"answers-{standin}", family=f"standin-{standin}")


def _second_family_reader(provider: str, model: str | None, answers_path: str | None, standin: str,
                          limit: int | None):
    """The adapter of `literature screen` and `literature challenge`, and whether its batch is guarded.

    These two commands also take the third family, as one named Gemini model. Its batch is
    guarded: `--limit` is required, and the first call that gives no answer ends the run,
    because the words of that tool's usage limit are not known to this code.
    """
    if provider != "antigravity":
        _third_family(provider, model)                    # called for its refusal only: it returns None here
        return _reader(provider, answers_path, standin), False
    if answers_path:
        raise click.ClickException("--answers goes with --provider answers")
    # A missing --model is refused first, by _third_family on the last line, so --limit is asked
    # for only once a model was named.
    if model and limit is None:
        raise click.ClickException("--provider antigravity needs --limit N: how large its quota is and what a "
                                   "run that meets it prints are not known, so a batch says how far it may go")
    return _third_family(provider, model), True


_THIRD_READER_HELP = ("with --provider antigravity: the one Gemini model that reads (gemini-...); type the command "
                      "yourself, it is not for an agent session")
_ANSWERS_HELP = "with --provider answers: a JSON list of scripted answers, a stand-in for a model (scratch home only)"


def _say(text: object = "", *, lines: bool = False) -> None:
    """Print a line of a literature command. What these commands print holds text of someone else (a
    registry's title or abstract, a model's statement or reason): a control character in it is shown
    as a question mark (`_shown`), and so is a line break or a tab, so that such a text cannot write
    a line of its own on the screen where the owner decides. ``lines``: the text is a block whose
    line breaks the code wrote (the criteria of the protocol, the record of a paper with each field
    on one line); they are kept, and each line is filtered."""
    if lines:
        click.echo("\n".join(_shown(line) for line in str(text).split("\n")))
    else:
        click.echo(_shown(str(text)))


@main.group("literature")
def literature_group() -> None:
    """Literature review: protocol, searches, screening and citations."""


@literature_group.command("show")
@click.option("--dir", "directory", required=True, help="directory with the review's protocol.yaml")
def literature_show(directory: str) -> None:
    """Print the review protocol: question, searches, criteria and whether it is signed."""
    proto = _review(directory)
    body = proto.body
    _say(f"id        {body['id']}  version {body['version']}")
    _say(f"sha256    {proto.sha256}")
    _say(f"signed    {'yes, by ' + str(proto.signed_by) if proto.signed else 'NO (draft)'}")
    _say(f"question  {body['question']}")
    _say(f"kind      {body.get('review_kind') or 'not stated'}")
    _say(f"window    {body['window']['from_year']} to {body['window']['to_year']}")
    for search in body["searches"]:
        _say(f"search    {search['registry']} [{search.get('scope', 'all')}] {search['query']}"
             f"  filters={json.dumps(search.get('filters', {}), sort_keys=True)}")
    for kind in ("inclusion_criteria", "exclusion_criteria"):
        for criterion in body[kind]:
            _say(f"{kind[:9]} {criterion['id']}: {criterion['text']}")
    _say(f"fields    {', '.join(f['name'] for f in body['extraction_fields'])}")
    for tier in body.get("venue_tiers") or []:
        _say(f"tier      {tier['id']} ({tier['label']}): {', '.join(tier['venues'])}")
    for problem in literature.protocol_problems(body):
        _say(f"PROBLEM   {problem}")
    _say(f"limit     {body['limits']['max_records_per_search']} records per search")


@literature_group.command("sign")
@click.option("--dir", "directory", required=True)
@click.option("--yes", is_flag=True, help="skip the confirmation prompt")
def literature_sign(directory: str, yes: bool) -> None:
    """Freeze the review protocol. After this, a new query or criterion is a new version.

    The body signed is the one whose hash was shown, and its version is recorded with the
    decision; a protocol already signed is not signed again.
    """
    proto = _review(directory)
    if not proto.signed:
        problems = literature.protocol_problems(proto.body)
        if problems:
            raise click.ClickException("the protocol cannot be signed: " + "; ".join(problems))
    _sign(directory, proto, REVIEW_CONTRACT, None if yes else
          f"Sign review protocol {proto.body['id']} ({proto.sha256[:16]}...)? After signing, any edit "
          "un-signs it and no further search is recorded under it.",
          check=lambda found: literature.protocol_problems(found.body))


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
            _say(f"skipped  {search['registry']}: no client for this registry yet")
            continue
        prov = Provenance(f"tool:{client.name}", f"protocol:{proto.sha256}", run_ref=run_ref)
        project_id = project_id or store.ensure_project(db, store.project_name(proto.body), prov)
        try:
            out = literature.run_search(db, project_id=project_id, protocol=proto, registry=client.name,
                                        query=search["query"], client=client, home=_home(), prov=prov)
        except (RegistryError, literature.LiteratureError) as error:
            raise click.ClickException(str(error)) from error
        matched = "unknown" if out["n_matched"] is None else out["n_matched"]
        _say(f"search   {out['search_run_id']}  matched {matched}, retrieved {out['n_returned']}, "
             f"papers {len(out['paper_ids'])}, reported cost ${out['cost_usd']:.4f}")
        if out["skipped"]:
            _say(f"         {len(out['skipped'])} returned works had no title and were not recorded")
        if out["note"]:
            _say(f"note     {out['note']}")


def _resolvers() -> dict:
    return {arxiv.NAME: arxiv.Arxiv(), crossref.NAME: crossref.Crossref(),
            doi_registry.NAME: doi_registry.DoiResolver()}


def _echo_resolution(db, out: dict) -> None:
    """Say what a lead resolved to, or why it did not, and the papers with the same title."""
    if out["outcome"] == "resolved":
        state = "new paper" if out["is_new"] else "already known"
        _say(f"resolved  {out['paper_id']}  ({state}, from {out['resolver']})")
        _say(f"          {out['title']}")
        same_work = [other for other in out["same_title"] if synthesis.same_work(db, out["paper_id"], other)]
        other_work = [other for other in out["same_title"] if other not in same_work]
        if same_work:
            _say(f"note      same title as {', '.join(same_work)}: kept as its own paper, the same work: "
                 "counted once in strength")
        if other_work:
            _say(f"note      same title as {', '.join(other_work)}: kept as its own paper")
    else:
        _say(f"unresolved  {out['lead_id']}  {out['reason']}")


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
    project_id = store.ensure_project(db, store.project_name(proto.body), owner)
    try:
        lead_id = leads.add(db, project_id, channel=leads.OWNER_CHANNEL, given=identifier, prov=owner)
        out = leads.resolve(db, project_id, lead_id, clients=_resolvers(), home=_home(),
                            prov=Provenance("tool:resolver", f"lead:{lead_id}", run_ref=new_id("lit")))
    except literature.LiteratureError as error:
        raise click.ClickException(str(error)) from error
    _say(f"lead      {lead_id}")
    _echo_resolution(db, out)


@literature_group.command("resolve")
@click.option("--dir", "directory", required=True)
def literature_resolve(directory: str) -> None:
    """Ask the registries about every lead not asked about yet, or not reachable last time."""
    proto = _review(directory)
    db = _db()
    project_id = _project(db, store.project_name(proto.body))
    waiting = leads.pending(db, project_id)
    if not waiting:
        _say("no lead is waiting")
        return
    clients, run_ref = _resolvers(), new_id("lit")
    for lead_id in waiting:
        try:
            resolved = leads.resolve(db, project_id, lead_id, clients=clients, home=_home(),
                                     prov=Provenance("tool:resolver", f"lead:{lead_id}", run_ref=run_ref))
        except literature.LiteratureError as error:
            raise click.ClickException(str(error)) from error
        _echo_resolution(db, resolved)


@literature_group.command("leads")
@click.option("--dir", "directory", required=True)
def literature_leads(directory: str) -> None:
    """Per channel: how many suggestions were real, new, or named nothing; then the open ones."""
    proto = _review(directory)
    db = _db()
    project_id = _project(db, store.project_name(proto.body))
    report = leads.channel_report(db, project_id)
    if not report:
        _say("no lead recorded")
        return
    for row in report:
        _say(f"channel  {row['channel']}: {row['leads']} leads, {row['resolved']} resolved "
             f"({row['new_papers']} new, {row['only_here']} found by no other channel or search), "
             f"{row['named_nothing']} named nothing, {row['other_unresolved']} other unresolved, "
             f"{row['not_asked']} not asked yet")
    for row in leads.latest(db, project_id):
        if row["outcome"] != "resolved":
            _say(f"open     {row['id']}  [{row['channel']}] {row['given'][:70]}  "
                 f"{row['reason'] or 'not asked yet'}")


def _arxiv_version(base: str) -> int | None:
    """The current version of an arXiv identifier, asked of arXiv, with its pause."""
    time.sleep(documents.PAUSE_S)
    try:
        found = arxiv.Arxiv().lookup(base, retrieved_at=utcnow()).record
    except RegistryError:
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
    project_id = _project(db, store.project_name(proto.body))
    wanted = documents.waiting(db, project_id) if every else [paper_id]
    if not wanted:
        _say("no paper is waiting for its file")
    prov = Provenance("tool:fetch", "open-archive", run_ref=new_id("lit"))
    for number, wanted_id in enumerate(wanted):
        if number:
            time.sleep(documents.PAUSE_S)
        try:
            out = documents.fetch_pdf(db, project_id, wanted_id, home=_home(), prov=prov,
                                      versions=_arxiv_version)
        except (literature.LiteratureError, fetch_mod.HashMismatch, OSError) as error:
            if not every:
                raise click.ClickException(str(error)) from error
            _say(f"failed   {wanted_id}  {error}")
            continue
        _say(f"{'fetched ' if out['new'] else 'kept    '} {wanted_id}  {out['version']}  "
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
    project_id = _project(db, store.project_name(proto.body))
    wanted = extraction.waiting(db, project_id) if every else [paper_id]
    if not wanted:
        _say("no stored PDF is waiting to be read")
    reader = extraction.docker_reader()
    prov = Provenance("tool:reader", extraction.IMAGE, run_ref=new_id("lit"))
    for wanted_id in wanted:
        try:
            out = extraction.read_pdf(db, project_id, wanted_id, home=_home(), prov=prov, reader=reader)
        except (literature.LiteratureError, fetch_mod.HashMismatch, OSError) as error:
            if not every:
                raise click.ClickException(str(error)) from error
            _say(f"failed   {wanted_id}  {error}")
            continue
        if not out["new"]:
            _say(f"kept     {wanted_id}  {out['document_id']}  {out['passages']} passages")
            continue
        hyphens = out["hyphens"]
        _say(f"read     {wanted_id}  {out['document_id']}  {out['passages']} passages on "
             f"{out['pages']} pages ({out['prose_passages']} prose, {out['table_rows']} table rows; "
             f"{out['left_out_short']} fragments too short to quote left out)")
        _say(f"         hyphens put back {hyphens['restored']}, undecided {len(hyphens['undecided'])}")
        if out["instruction_like"]:
            _say(f"WARNING  {len(out['instruction_like'])} passages carry instruction-like text "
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
    project_id = _project(db, store.project_name(proto.body))
    try:
        out = documents.register_pdf(db, project_id, paper_id, pdf, home=_home(), prov=_human())
    except (literature.LiteratureError, fetch_mod.HashMismatch, OSError) as error:
        raise click.ClickException(str(error)) from error
    _say(f"{'stored  ' if out['new'] else 'kept    '} {paper_id}  {out['version'][:21]}...  "
         f"{out['bytes']} bytes")


@literature_group.command("screen")
@click.option("--dir", "directory", required=True)
@click.option("--provider", type=click.Choice(["claude", "codex", "antigravity", "answers"]), default="claude",
              show_default=True, help="which family reads the papers; run once with each for two screeners")
@click.option("--model", default=None, help=_THIRD_READER_HELP)
@click.option("--answers", "answers_path", type=click.Path(exists=True, dir_okay=False), default=None,
              help=_ANSWERS_HELP)
@click.option("--limit", type=click.IntRange(1), default=None,
              help="at most this many papers now; required with --provider antigravity")
def literature_screen(directory: str, provider: str, model: str | None, answers_path: str | None,
                      limit: int | None) -> None:
    """Ask a model for a screening proposal on each paper it has not seen (title and abstract).

    One short call per paper, with no tools, on the subscription login. The answer is a
    proposal: only `literature decide` binds. The model is not shown the other screener's
    proposals or your decisions. The review's question and criteria and each paper's title and
    abstract are sent to the provider named. With `--provider antigravity` the run stops at the
    first call that gives no proposal.
    """
    adapter, guarded = _second_family_reader(provider, model, answers_path, "screener", limit)
    proto = _review(directory)
    _screened_on_title(proto)
    db = _db()
    project_id, protocol_id = _review_ids(db, proto)
    found = screening.screen_waiting(db, project_id, protocol_id, providers=[adapter],
                                     run_ref=new_id("lit"), limit=limit, stop_at_failure=guarded)
    if not found:
        _say(f"no paper is waiting for {screening.family(screening.label(adapter))}")
    for row in found:
        if row["verdict"] is None:
            _say(f"{'stopped ' if row.get('stopped') else 'failed  '} {row['paper_id']}  {row['error']}")
            continue
        named = f" ({row['criterion']})" if row["criterion"] else ""
        _say(f"proposed {row['paper_id']}  {row['verdict']}{named}"
             f"{'  CHANGED BY CODE: ' + row['changed'] if row['changed'] else ''}")
    counts = {v: sum(1 for row in found if row["verdict"] == v) for v in ("include", "exclude", "unsure")}
    if found:
        _say(f"{screening.family(screening.label(adapter))}: include {counts['include']}, exclude {counts['exclude']}, "
             f"unsure {counts['unsure']}, failed {sum(1 for row in found if row['verdict'] is None)}")


@literature_group.command("extract")
@click.option("--dir", "directory", required=True)
@click.option("--provider", type=click.Choice(["claude", "codex", "answers"]), default="claude", show_default=True)
@click.option("--answers", "answers_path", type=click.Path(exists=True, dir_okay=False), default=None,
              help=_ANSWERS_HELP)
@click.option("--limit", type=click.IntRange(1), default=None, help="at most this many papers now")
def literature_extract(directory: str, provider: str, answers_path: str | None, limit: int | None) -> None:
    """Ask a model what each included paper reports for the protocol's fields.

    One call per paper (two when an answer fails a check), with no tools, on the
    subscription login. The papers are those on your inclusion list (with two screening stages,
    those you included on the full text) whose PDF was read. Every quote is checked against the
    passage; what fails is not recorded.
    """
    adapter = _reader(provider, answers_path, "extractor")
    proto = _review(directory)
    db = _db()
    project_id, protocol_id = _review_ids(db, proto)
    found = extractor.extract_waiting(db, project_id, protocol_id, providers=[adapter],
                                      run_ref=new_id("lit"), home=_home(), limit=limit)
    if not found:
        _say(f"no included paper with a text is waiting for {extractor.family(extractor.label(adapter))}")
    for row in found:
        if "error" in row:
            _say(f"{'stopped ' if row.get('stopped') else 'failed  '} {row['paper_id']}  {row['error']}")
            continue
        _say(f"extracted {row['paper_id']}  {row['reported']} reported, {row['not_reported']} not "
             f"reported, {len(row['unresolved'])} unresolved of {row['fields']} fields; "
             f"{row['rounds']} call(s), {len(row['defects'])} answer(s) refused by the checks")
        for name in row["unresolved"]:
            why = next((d["why"] for d in reversed(row["defects"]) if d["field"] == name), "no usable answer")
            _say(f"          unresolved {name}: {why}")
        if row["unresolved"] and len(row["unresolved"]) == row["fields"]:
            _say("          no field was resolved: this paper is not asked again by this extractor until a "
                 "newer text of it is read; answer its fields with `literature field`")


@literature_group.command("fields")
@click.argument("paper_id")
@click.option("--dir", "directory", required=True)
def literature_fields(paper_id: str, directory: str) -> None:
    """What was recorded for one paper, field by field, with the words and the page."""
    proto = _review(directory)
    db = _db()
    project_id, protocol_id = _review_ids(db, proto, record=False)
    rows = extractor.answers(db, project_id, protocol_id, paper_id)
    if not rows:
        _say("nothing recorded for this paper")
    status = literature.extraction_status(db, project_id=project_id, protocol_id=protocol_id, paper_id=paper_id)
    standing = {row["id"] for entry in status.values() for row in entry["standing"]}
    for row in rows:
        # The reader of an agent's answer is named in its source, between the colon and the "@"; a source
        # with no colon is shown whole.
        who = row["source"].split(":", 1)[-1].split("@", 1)[0] if row["actor"].startswith("agent:") else row["actor"]
        stands = "  stands" if row["id"] in standing else ""
        if not row["reported"]:
            _say(f"{row['field']}: not reported  [{who}]{stands}")
            continue
        _say(f"{row['field']}: {row['value_json']}  [{who}]{stands}")
        _say(f"    page {row['page'] or '?'}, passage {row['passage']}: \"{row['quote'][:300]}\"")


def _field_value(kind: str, values: tuple[str, ...]):
    """The owner's --value read as the field's declared type (the protocol's extraction_fields)."""
    if kind == "list":
        return list(values)
    if len(values) != 1:
        raise click.ClickException(f"a {kind} field takes one --value")
    text = values[0].strip()
    if kind == "boolean":
        if text.lower() not in ("yes", "no", "true", "false"):
            raise click.ClickException("a boolean field takes --value yes or --value no")
        return text.lower() in ("yes", "true")
    if kind == "number":
        try:
            return int(text) if re.fullmatch(r"[+-]?\d+", text) else float(text)
        except ValueError:
            raise click.ClickException(f"'{values[0]}' is not a number") from None
    return values[0]


@literature_group.command("field")
@click.argument("paper_id")
@click.argument("field")
@click.option("--dir", "directory", required=True)
@click.option("--value", "values", multiple=True,
              help="the value as you read it (repeat it for each item of a list field)")
@click.option("--passage", type=int, default=None, help="the passage number, as `literature fields` shows it")
@click.option("--quote", default=None, help="the exact words of that passage the value is read from")
@click.option("--not-reported", is_flag=True, help="the paper does not report this field")
@click.option("--confirm", "confirm_id", default=None, help="take this recorded answer as your own")
def literature_field(paper_id: str, field: str, directory: str, values: tuple[str, ...], passage: int | None,
                     quote: str | None, not_reported: bool, confirm_id: str | None) -> None:
    """Your own answer for one field of a paper; it stands over every extractor's (literature-G2).

    Give a value with its passage and words, or --not-reported, or --confirm <answer id> to
    take a recorded answer as yours. The words are checked as the extractor's are.
    """
    given = [bool(values or passage is not None or quote is not None), not_reported, confirm_id is not None]
    if sum(given) != 1:
        raise click.ClickException("give --value with --passage and --quote, or --not-reported, or --confirm")
    proto = _review(directory)
    kinds = {item["name"]: item["type"] for item in proto.body["extraction_fields"]}
    if field not in kinds:
        raise click.ClickException(f"'{field}' is not an extraction field of the protocol: {', '.join(kinds)}")
    if values and (passage is None or quote is None):
        raise click.ClickException("a value needs the --passage and the --quote it is read from")
    db = _db()
    project_id, protocol_id = _review_ids(db, proto)
    try:
        if confirm_id is not None:
            found = db.one("SELECT paper_id, field FROM extraction WHERE id = ?", (confirm_id,))
            if found is None or (found["paper_id"], found["field"]) != (paper_id, field):
                raise click.ClickException(f"{confirm_id} is not an answer for field '{field}' of {paper_id}")
            row_id = extractor.confirm(db, project_id, protocol_id, confirm_id, prov=_human())
        elif not_reported:
            row_id = extractor.owner_answer(db, project_id, protocol_id, paper_id, field, prov=_human())
        else:
            row_id = extractor.owner_answer(db, project_id, protocol_id, paper_id, field, prov=_human(),
                                            value=_field_value(kinds[field], values), passage=passage, quote=quote)
    except literature.LiteratureError as error:
        raise click.ClickException(str(error)) from error
    _say(f"recorded {row_id}: your answer for {field} stands over the extractors'")


@literature_group.command("synthesize")
@click.option("--dir", "directory", required=True)
@click.option("--provider", type=click.Choice(["claude", "codex", "answers"]), default="claude", show_default=True)
@click.option("--answers", "answers_path", type=click.Path(exists=True, dir_okay=False), default=None,
              help=_ANSWERS_HELP)
def literature_synthesize(directory: str, provider: str, answers_path: str | None) -> None:
    """Ask a model for statements about what the included papers report, each with its words.

    One call with no tools (two when a statement fails a check). The model sees only passages a recorded extraction points to.
    A statement whose quote, paper or number fails a check is not recorded.
    """
    adapter = _reader(provider, answers_path, "synthesizer")
    proto = _review(directory)
    db = _db()
    project_id, protocol_id = _review_ids(db, proto)
    try:
        out = synthesis.synthesize(db, project_id, protocol_id, providers=[adapter],
                                   run_ref=new_id("lit"), home=_home())
    except (literature.LiteratureError, ProviderError, ledger.BudgetExceeded) as error:
        raise click.ClickException(str(error)) from error
    _say(f"shown    {out['passages_shown']} passages of {out['papers_shown']} papers")
    for row in out["recorded"]:
        _say(f"recorded {row['claim_id']}  ({len(row['citations'])} citation(s))  {row['text'][:150]}")
    for row in out["refused"]:
        _say(f"refused  (call {row['round']}) {row['why']}")
        _say(f"         {row['text'][:150]}")
        if row.get("refs"):
            _say(f"         refs {', '.join(row['refs'])}")
    if out.get("stopped"):
        _say(f"stopped  {out['stopped']}")
    _say(f"{len(out['recorded'])} statement(s) recorded in {out['rounds']} call(s); "
         f"{len(out['refused'])} refused by the checks along the way, "
         f"{len(out['refused_at_the_end'])} still refused at the end")


@literature_group.command("challenge")
@click.option("--dir", "directory", required=True)
@click.option("--provider", type=click.Choice(["claude", "codex", "antigravity", "answers"]), default="claude",
              show_default=True, help="the second reader; a different family from the synthesizer is the better test")
@click.option("--model", default=None, help=_THIRD_READER_HELP)
@click.option("--answers", "answers_path", type=click.Path(exists=True, dir_okay=False), default=None,
              help=_ANSWERS_HELP)
@click.option("--limit", type=click.IntRange(1), default=None,
              help="at most this many citations now; required with --provider antigravity")
def literature_challenge(directory: str, provider: str, model: str | None, answers_path: str | None,
                         limit: int | None) -> None:
    """A second reader judges whether each cited passage supports its statement.

    One short call per citation, with no tools. The judgment is a proposal: a citation is
    usable only after `literature judge`. The statement, the passage and the words quoted from
    it are sent to the provider named. With `--provider antigravity` the run stops at the first
    call that gives no judgment.
    """
    adapter, guarded = _second_family_reader(provider, model, answers_path, "challenger", limit)
    proto = _review(directory)
    db = _db()
    project_id, protocol_id = _review_ids(db, proto)
    found = synthesis.challenge(db, project_id, protocol_id, providers=[adapter], run_ref=new_id("lit"),
                                limit=limit, stop_at_failure=guarded)
    if not found:
        _say("no citation is waiting for this second reader")
    for row in found:
        if "error" in row:
            _say(f"{'stopped ' if row.get('stopped') else 'failed  '} {row['claim_passage_id']}  {row['error']}")
            continue
        mark = "agrees" if row["agrees"] else "DISAGREES"
        _say(f"{mark:9s} {row['claim_passage_id']}  says {row['verdict']} (claimed {row['claimed']}): "
             f"{row['reason'][:200]}")
    judged = [row for row in found if "error" not in row]
    if judged:
        _say(f"{sum(1 for row in judged if row['agrees'])} of {len(judged)} citations: the second "
             f"reader agrees with the relation claimed")


@literature_group.command("submit")
@click.option("--dir", "directory", required=True)
@click.option("--part", required=True, type=click.Choice([*literature_gate.PARTS, review_conclusions.PART]))
def literature_submit(directory: str, part: str) -> None:
    """Ask for your approval of one part of a review: its inclusion list or its citations at gate 6,
    its conclusions at gate 4.

    The inclusion list is your screening decisions at the last stage the protocol names; the
    citations are those of the statements of the newest synthesis. While something on it is
    still yours to decide (a paper, a citation), it is listed and nothing is asked. The request
    is written in a tool's name; you approve or reject it in the inbox. What changes what a
    request was made for, so that its approval is refused and you ask again: a decision or a
    judgment of yours; a search or a resolved lead that brings a paper the review did not have;
    a text stored for a paper that was not retrieved; a synthesis that records a statement; a
    check of a citation whose outcome changes (a failure, or a version you attest later); a
    cited paper that leaves the list. A newer signed version of the review is asked for anew,
    both parts. Asking again after a rejection makes a new request. While the newest request
    waits or is approved and the records are what it was made for, nothing new is asked.

    `--part conclusions` asks at gate 4 for the statements of the newest synthesis that hold a
    grade (`literature conclude`) with the counts of the newest report (`literature report`).
    It does not wait for gate 6. What changes it: a grade, a statement, a judgment or a check
    of a citation, a cited paper that leaves the list, a count.
    """
    proto = _review(directory)
    db = _db()
    project_id, protocol_id = _review_ids(db, proto, record=False)
    fourth = part == review_conclusions.PART
    gate, noun = (review_conclusions.GATE, review_conclusions.NOUN) if fourth else (6, literature_gate.NOUN[part])
    waited = {row["id"] for row in approvals.pending(db)}
    try:
        approval_id = (review_conclusions.submit(db, project_id, protocol_id, _human()) if fourth
                       else literature_gate.submit(db, project_id, protocol_id, part, _human()))
    except (literature_gate.GateError, review_conclusions.ConclusionsError) as error:
        if not error.problems:                  # a refusal of the request itself, not of what it is for
            raise click.ClickException(str(error)) from error
        for line in error.problems:
            _say(f"missing  {line}")
        raise click.ClickException(f"{len(error.problems)} thing(s) stand between this review and a request for "
                                   f"{noun}; nothing was asked") from error
    if approval_id in waited:
        _say(f"waiting  {approval_id}  gate {gate}, {noun} of {proto.body['id']}: it already waits for you in "
             "the inbox and the records are what it was made for; nothing was asked")
        return
    if approvals.get(db, approval_id)["state"] == "approved":
        _say(f"approved {approval_id}  gate {gate}, {noun} of {proto.body['id']}: it is approved and the records "
             "are what was approved; nothing was asked")
        return
    _say(f"asked    {approval_id}  gate {gate}, {noun} of {proto.body['id']}")
    _say(f"         `auditpapers inbox show {approval_id}` shows what it is for; you decide it in the inbox")


def _ask_before_stale(reach: list[tuple[str, str]], heading: str, question: str, yes: bool) -> None:
    """List what an act of the owner would mark stale, and ask before it is done (unless --yes).

    ``reach`` is the list of (kind, id) the library says the act marks stale; with nothing in it,
    or with --yes, nothing is asked. Answering no ends the command and nothing is written.
    """
    if reach and not yes:
        _say(heading)
        for kind, row_id in reach:
            _say(f"  {kind.replace('_', ' ')} {row_id}")
        click.confirm(question, abort=True)


def _say_marked(marked: list[tuple[str, str]], reach: list[tuple[str, str]], yes: bool) -> None:
    """Print what an act marked stale. What was written while the owner was asked (after the list of
    `_ask_before_stale` was made) was not in that list, and the line says so; with --yes nothing was
    listed, so no line carries that note."""
    for kind, stale_id in marked:
        _say(f"marked stale: {kind.replace('_', ' ')} {stale_id}"
             + ("" if (kind, stale_id) in reach or yes else "  (written while you were asked: it was not listed)"))


@literature_group.command("conclude")
@click.option("--dir", "directory", required=True)
@click.option("--yes", is_flag=True, help="Do not ask before a grade that changes marks text of a manuscript stale.")
def literature_conclude(directory: str, yes: bool) -> None:
    """Grade the statements of the newest synthesis from your judgments of their citations.

    Code applies one rule and calls no model. `supported`: every citation is usable and all
    support the statement. `weak`: every citation is usable, at least one supports it and at
    least one contradicts it. Anything else leaves the statement with no grade, and the reasons
    are listed: a manuscript cannot rest on it. A citation is usable when its paper is on the
    inclusion list, its three checks passed and you judged that the passage says what is
    claimed. The rule never says a statement is refuted.

    A grade is given again each time and a statement of a review never goes stale by it. What a
    manuscript wrote on a grade that changes does: those statements, their builds and the
    approvals of the builds. The command lists them first and asks. Run it again after anything
    changes a citation; a run with nothing changed writes nothing.
    """
    proto = _review(directory)
    db = _db()
    project_id, protocol_id = _review_ids(db, proto, record=False)
    try:
        reach = review_conclusions.reach(db, project_id, protocol_id)
        _ask_before_stale(reach, "grading again makes these go stale for good (an approval of a build listed here "
                          "is cancelled):", "grade the statements?", yes)
        found = review_conclusions.conclude(db, project_id, protocol_id, _human())
    except (review_conclusions.ConclusionsError, literature_gate.GateError) as error:
        raise click.ClickException(str(error)) from error
    for item in found["statements"]:
        was = f"  (was {_grade(item['was'])})" if item["changed"] else ""
        _say(f"{_grade(item['grade']):9s} {item['claim_id']}{was}")
        _say(f"    {item['text']}")
        for reason in item["reasons"]:
            _say(f"    no grade: {reason}")
    _say_marked(found["stale"], reach, yes)
    held = sum(1 for item in found["statements"] if item["grade"] != review_conclusions.UNGRADED and not item["stale"])
    _say(f"{held} of {len(found['statements'])} statement(s) hold a grade; "
         f"{sum(1 for item in found['statements'] if item['changed'])} changed in this run")


@literature_group.command("report")
@click.option("--dir", "directory", required=True)
def literature_report(directory: str) -> None:
    """Count the flow of a review and record each count, so that a manuscript can print it.

    The counts are computed by code from the records: what each search returned (the registry's
    number, and the records kept as papers), the distinct papers, those no search found (they
    came from leads), the papers you decided and excluded at each stage, by criterion, those not
    retrieved, those included, and your answers to each yes/no extraction field. A statement of
    a manuscript binds one with `--count` and prints it with the macro of a number.

    A count holds while nothing the report read changes. After a change, run this again: the
    statements of a manuscript that print a number that is different now go stale, with their
    builds and the approvals of those builds; the others are left. A run with nothing changed
    writes nothing.
    """
    proto = _review(directory)
    db = _db()
    project_id, protocol_id = _review_ids(db, proto, record=False)
    try:
        found = review_report.report(db, project_id, protocol_id, _human())
    except (review_report.ReportError, literature_gate.GateError) as error:
        raise click.ClickException(str(error)) from error
    _say(f"report   {found['report']}  " + ("recorded" if found["written"] else
                                             "nothing changed since it was recorded; nothing was written"))
    for count in found["counts"]:
        _say(f"  {count['id']}  {count['value']:6d}  {count['name']}")
    for kind, stale_id in found["stale"]:
        _say(f"marked stale: {kind.replace('_', ' ')} {stale_id}")


@literature_group.command("claims")
@click.option("--dir", "directory", required=True)
def literature_claims(directory: str) -> None:
    """The recorded statements, how much each rests on, the grade each holds and the state of each
    citation. The grade is the one `literature conclude` stored, not one computed now."""
    proto = _review(directory)
    db = _db()
    project_id, protocol_id = _review_ids(db, proto, record=False)
    items = review_conclusions.graded(db, project_id, protocol_id)
    if not items:
        _say("no statement recorded")
    for item in items:
        strength = synthesis.strength(db, project_id, item["claim_id"])
        # Usable as the gate and the grade read it: the four checks passed AND the paper is on the list
        # (not the `usable` of synthesis.strength, which counts the four checks only).
        usable = sum(link["usable"] for link in item["citations"])
        _say(f"{item['claim_id']}  [{strength['label']}: {strength['papers_supporting']} supporting, "
             f"{strength['papers_contradicting']} contradicting; {usable} of "
             f"{strength['citations']} citations usable]  grade: {_grade(item['stored'])}"
             f"{' (stale)' if item['stale'] else ''}")
        _say(f"    {item['text']}")
        for link in literature.citation_status(db, project_id=project_id, claim_id=item["claim_id"]):
            judged = synthesis.fourth_check(db, link["claim_passage_id"])
            if judged is None:
                state = "waiting for a judgment"
            elif judged["by"] == "owner":
                state = "confirmed by you" if judged["outcome"] == "pass" else "refused by you"
            elif judged["outcome"] == "pass":
                state = "second reader agrees, waiting for you"
            else:
                state = f"second reader says {judged['verdict']}, waiting for you"
            left_out = link["context"]["negations"] + link["context"]["hedges"]
            _say(f"    {link['claim_passage_id']}  {link['relation']}: {state}"
                 f"{'  CAUTION, the sentence also has: ' + ', '.join(left_out) if left_out else ''}")


@literature_group.command("judge")
@click.argument("citation_id")
@click.argument("verdict", type=click.Choice(["supports", "does-not-support"]))
@click.option("--dir", "directory", required=True)
@click.option("--note", default=None)
@click.option("--yes", is_flag=True, help="Do not ask before a refusal that marks text of a manuscript stale.")
def literature_judge(citation_id: str, verdict: str, directory: str, note: str | None, yes: bool) -> None:
    """Your judgment of one citation: does the passage say what the statement claims it says?

    This is the fourth check, and the only one that makes a citation usable. Read the whole
    sentence first: `literature trace <claim id> --project <review id>`.

    Refusing a citation a manuscript already cites marks the statements that cite it stale, with
    the builds made from them, and cancels the approvals of those builds. That is not undone by
    judging again: the statements are written again. So the command lists them first and asks.

    A refusal also takes away, at once, the grade of the review statement the citation belongs
    to, and what a manuscript wrote on that grade goes stale too (it is in the same list).
    Judging again does not give the grade back: `literature conclude` does.
    """
    proto = _review(directory)
    db = _db()
    project_id = _project(db, store.project_name(proto.body))
    seconds = _review_clock_read(citation_id)
    earlier = synthesis.fourth_check(db, citation_id)
    reach = synthesis.refusal_reach(db, project_id, citation_id) if verdict == "does-not-support" else []
    _ask_before_stale(reach, f"refusing {citation_id} makes these go stale for good (judging again does not bring "
                      "them back; an approval of a build listed here is cancelled):", "record the refusal?", yes)
    marked: list[tuple[str, str]] = []
    try:
        row_id = synthesis.judge(db, project_id, citation_id, supports=verdict == "supports",
                                 prov=_human(), note=note, review_seconds=seconds, marked=marked)
    except ValueError as error:
        raise click.ClickException(str(error)) from error
    _review_clock_clear(citation_id)
    _say(f"recorded {row_id}: {verdict}" + (f" ({seconds / 60:.1f} min)" if seconds is not None else ""))
    _say_marked(marked, reach, yes)
    if earlier and earlier["by"] != "owner":
        _say(f"the second reader had said: {earlier['verdict']}")


@literature_group.command("attest-version")
@click.argument("citation_id")
@click.option("--as", "cite_as", required=True, help="doi:<DOI> or arxiv:<id>v<N>, an identifier of the paper")
@click.option("--note", default=None, help="what you looked at before attesting")
@click.option("--dir", "directory", required=True)
def literature_attest_version(citation_id: str, cite_as: str, note: str | None, directory: str) -> None:
    """Your word on which version a PDF you registered by hand is: level 2 of one citation.

    A file registered by hand gets no automatic version match (P-37). Code compares nothing
    in the file with the identifier: what you check before attesting is yours to decide.
    """
    proto = _review(directory)
    db = _db()
    project_id = _project(db, store.project_name(proto.body))
    try:
        row_id = literature.attest_version(db, project_id=project_id, claim_passage_id=citation_id,
                                           cite_as=cite_as, prov=_human(), note=note)
    except literature.LiteratureError as error:
        raise click.ClickException(str(error)) from error
    _say(f"recorded {row_id}: level 2 of {citation_id} passes as {cite_as}, on your word")


def _review_clock() -> Path:
    return _home() / "literature_timer.json"


def _review_clock_start(item_id: str) -> None:
    """Start the clock on the item `literature next` shows. The file times one item at a time:
    showing an item, the same or another, starts it again. The inbox keeps its clocks otherwise
    (`_timers`): one for each request, and showing a request again does not restart its clock."""
    _review_clock().parent.mkdir(parents=True, exist_ok=True)
    _review_clock().write_text(json.dumps({"item": item_id, "started": time.time()}), encoding="utf-8")


def _review_clock_load(item_id: str) -> dict | None:
    """The clock as the file holds it when it times this item; None when there is no file, when
    it cannot be read as a JSON object, or when it times another item."""
    if not _review_clock().exists():
        return None
    try:
        timer = json.loads(_review_clock().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(timer, dict) or timer.get("item") != item_id:
        return None
    return timer


def _review_clock_read(item_id: str) -> float | None:
    """Seconds since `literature next` showed this item, or None if it was not the item shown.

    The clock is left as it is: `_review_clock_clear` removes it once the decision on this
    item is recorded, so a refused decision keeps it, and so does a decision on another item.
    """
    timer = _review_clock_load(item_id)
    if timer is None:
        return None
    try:
        return max(0.0, time.time() - float(timer["started"]))
    except (KeyError, TypeError, ValueError):
        return None


def _review_clock_clear(item_id: str) -> None:
    """Remove the clock once a decision on the item it times is recorded."""
    if _review_clock_load(item_id) is not None:
        _review_clock().unlink()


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
    project_id, protocol_id = _review_ids(db, proto, record=False)
    if citations:
        item = synthesis.next_for_owner(db, project_id, protocol_id)
        if item is None:
            _say("no citation is waiting for your judgment")
            return
        _say(f"citation {item['claim_passage_id']}   ({item['left']} waiting)")
        _say(f"statement  {item['statement']}")
        _say(f"paper      {item['paper']}, page {item['page'] or '?'}")
        _say(f"quoted     \"{item['quote']}\"")
        _say(f"sentence   {item['sentence']}")
        if item["left_out"]:
            _say(f"CAUTION    the sentence also has: {', '.join(item['left_out'])}")
        _say(f"passage    {item['passage']}")
        _say(f"then: auditpapers literature judge {item['claim_passage_id']} supports|does-not-support "
             f"--dir {directory}")
        _review_clock_start(item["claim_passage_id"])
        return
    _screened_on_title(proto)
    item = screening.next_for_owner(db, project_id, protocol_id)
    if item is None:
        _say("no paper is waiting for your decision")
        return
    _say(f"paper {item['paper_id']}   ({item['left']} waiting)")
    _say(item["criteria"], lines=True)
    _say("")
    _say(item["paper"], lines=True)
    _say(f"then: auditpapers literature decide {item['paper_id']} include|exclude|unsure --dir {directory}")
    _review_clock_start(item["paper_id"])


def _say_proposals(db, project_id: str, protocol_id: str, paper_id: str, indent: str = "") -> None:
    """Print what each screener had proposed for one paper, once the owner's decision on it is
    recorded: `<provider>/<model> had proposed: <verdict> (<criterion>)`. The keys of
    `screening.proposals` are `screener:<provider>/<model>`; the prefix is not printed."""
    for name, answer in sorted(screening.proposals(db, project_id, protocol_id).get(paper_id, {}).items()):
        named = f" ({answer['criterion']})" if answer["criterion"] else ""
        _say(f"{indent}{name.split(':', 1)[1]} had proposed: {answer['verdict']}{named}")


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
    _screened_on_title(proto)
    db = _db()
    project_id, protocol_id = _review_ids(db, proto)
    allowed = [item["id"] for item in proto.body["exclusion_criteria"]]
    shown_criteria = False
    done = 0
    while True:
        item = screening.next_for_owner(db, project_id, protocol_id)
        if item is None:
            _say("no paper is waiting for your decision")
            break
        if not shown_criteria:
            _say(item["criteria"], lines=True)
            shown_criteria = True
        _say("")
        _say(f"--- {item['left']} waiting --- {item['paper_id']}")
        _say(item["paper"], lines=True)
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
        _review_clock_clear(item["paper_id"])   # a clock `literature next` started for this paper times nothing now
        done += 1
        _say(f"recorded {row_id}: {verdict}{' (' + criterion + ')' if criterion else ''}  "
             f"({seconds / 60:.1f} min)")
        _say_proposals(db, project_id, protocol_id, item["paper_id"], indent="    ")
    _say(f"{done} decision(s) recorded in this sitting")


@literature_group.command("minutes")
@click.option("--dir", "directory", required=True)
def literature_minutes(directory: str) -> None:
    """Your timed decisions in this review: how many of each kind, and the minutes they took."""
    proto = _review(directory)
    db = _db()
    project_id, protocol_id = _review_ids(db, proto, record=False)
    for name, found in (("screening", screening.owner_minutes(db, project_id, protocol_id)),
                        ("citations", synthesis.owner_minutes(db, project_id, protocol_id))):
        each = f", {found['minutes'] / found['decisions']:.1f} min each" if found["decisions"] else ""
        _say(f"{name:10s} {found['decisions']} timed decision(s), {found['minutes']:.1f} min{each}")


@literature_group.command("status")
@click.option("--dir", "directory", required=True)
def literature_status(directory: str) -> None:
    """Searches recorded under this protocol version, where screening stands, and how far each
    second reader agrees with your judgments of the citations (ADR-014 (11)). Writes nothing."""
    proto = _review(directory)
    db = _db()
    project_id, protocol_id = _review_ids(db, proto, record=False)
    for run in db.query("SELECT * FROM search_run WHERE project_id = ? AND protocol_id = ? ORDER BY id",
                        (project_id, protocol_id)):
        matched = "unknown" if run["n_matched"] is None else run["n_matched"]
        _say(f"search   {run['executed_at']}  {run['registry']}  matched {matched}, "
             f"retrieved {run['n_hits']}  {run['query']}")
    for stage in proto.body["screening"]["stages"]:
        rows = literature.screening_status(db, project_id=project_id, protocol_id=protocol_id, stage=stage)
        decided = [r for r in rows if r["verdict"]]
        verdicts = {v: sum(1 for r in decided if r["verdict"] == v) for v in ("include", "exclude", "unsure")}
        proposed = sum(1 for r in rows if not r["verdict"] and r["proposed"])
        _say(f"{stage:15s} papers {len(rows)}: decided include {verdicts['include']}, exclude "
             f"{verdicts['exclude']}, unsure {verdicts['unsure']}; proposed only {proposed}; "
             f"untouched {len(rows) - len(decided) - proposed}")
        if stage == screening.STAGE:
            agreed = screening.agreement(db, project_id, protocol_id)
            for name, against in sorted(agreed["against_owner"].items()):
                _say(f"{'':15s} {name}: {against['proposed']} proposals; on the {against['decided']} "
                     f"you decided: same {against['same']}, different {against['different']} "
                     f"(would have excluded a paper you included: {against['missed']}; "
                     f"would have included one you excluded: {against['let_in']})")
            if len(agreed["against_owner"]) > 1:
                _say(f"{'':15s} screeners disagree on {len(agreed['disagree'])} of the "
                     f"{agreed['read_by_two']} papers both read")
            for name, count in sorted(agreed["earlier_wording"].items()):
                _say(f"{'':15s} {name}: {count} proposals made under an earlier wording of the "
                     f"screener's contract are not counted; run `literature screen` for it again")
        if proto.body.get("venue_tiers"):
            tiers = literature.tier_counts(db, project_id=project_id, protocol_id=protocol_id, stage=stage)
            for group in ("all", "included"):
                listed = ", ".join(f"{tier} {n}" for tier, n in sorted(tiers[group].items())) or "none yet"
                _say(f"{'':15s} venue tiers, {group}: {listed}")
    readers = synthesis.reader_agreement(db, project_id, protocol_id)
    if not readers:
        _say("second reader: none has judged a citation yet")
    for label, reader in sorted(readers.items()):
        # ADR-014 (11): 'blind' counts your judgments made on the blind path (literature next, then judge).
        let_through = reader["let_through"]
        listed = f" ({', '.join(let_through)})" if let_through else ""
        _say(f"second reader {label}: read {reader['read']}; decided by you {reader['decided']}, "
             f"same {reader['same']}; blind {reader['timed_same']} of {reader['timed']}; "
             f"let through {len(let_through)}{listed}; "
             f"sampling may start: {'yes' if reader['sampling_may_start'] else 'no'}")


@literature_group.command("papers")
@click.option("--dir", "directory", required=True)
@click.option("--stage", type=click.Choice(literature.STAGES), default="title_abstract", show_default=True)
@click.option("--pending", is_flag=True, help="only papers without a human decision")
def literature_papers(directory: str, stage: str, pending: bool) -> None:
    """List the papers the searches and the leads found, with the proposal and the decision of each."""
    proto = _review(directory)
    db = _db()
    project_id, protocol_id = _review_ids(db, proto, record=False)
    proposed = screening.proposals(db, project_id, protocol_id) if stage == screening.STAGE else {}
    rows = [row for row in literature.screening_status(db, project_id=project_id, protocol_id=protocol_id, stage=stage)
            if not (pending and row["verdict"])]
    if not rows:
        _say(f"no paper {'without your decision ' if pending else ''}at stage {stage}")
    for row in rows:
        paper = db.one("SELECT title, year, venue, arxiv_id FROM paper WHERE id = ?", (row["paper_id"],))
        by = proposed.get(row["paper_id"], {})
        state = row["verdict"] or ("no decision" if by else
                                   f"proposed {row['proposed']}" if row["proposed"] else "untouched")
        tier = literature.venue_tier(proto.body, paper)["tier"] if proto.body.get("venue_tiers") else None
        _say(f"{row['paper_id']}  {paper['year'] or '----'}  [{state}]  "
             f"{'[' + tier + ']  ' if tier else ''}{paper['title'][:90]}")
        if by:
            verdicts = {answer["verdict"] for answer in by.values() if answer["current"]}
            _say("    " + "; ".join(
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
    # The clock is of the stage `literature next` shows: a decision of another stage neither takes
    # its time nor clears it.
    timed = stage == screening.STAGE
    seconds = _review_clock_read(paper_id) if timed else None
    try:
        row_id = literature.screen(db, project_id=project_id, protocol_id=protocol_id, paper_id=paper_id,
                                   stage=stage, verdict=verdict, prov=_human(), criterion=criterion,
                                   rationale=reason, review_seconds=seconds)
    except ValueError as error:
        raise click.ClickException(str(error)) from error
    if timed:
        _review_clock_clear(paper_id)
    _say(f"recorded {row_id}: {verdict}" + (f" ({seconds / 60:.1f} min)" if seconds is not None else ""))
    if stage == screening.STAGE:
        _say_proposals(db, project_id, protocol_id, paper_id)


@literature_group.command("trace")
@click.argument("claim_id")
@click.option("--project", required=True)
def literature_trace(claim_id: str, project: str) -> None:
    """From a claim to the quoted words, the document, its version and the registry record."""
    db = _db()
    project_id = _project(db, project)
    _claim(db, project_id, claim_id, project)
    rows = literature.trace(db, claim_id, project_id=project_id)
    status = {s["claim_passage_id"]: s for s in
              literature.citation_status(db, project_id=project_id, claim_id=claim_id)}
    for row in rows:
        levels = status[row["claim_passage_id"]]["levels"]
        checks = "  ".join(f"{level}:{levels[level] or 'not checked'}" for level in sorted(levels))
        identifier = row["doi"] or row["arxiv_id"] or row["paper_id"]
        _say(f"{row['relation']}: \"{row['quote']}\"")
        _say(f"    paper    {row['paper_title']} ({row['paper_year']})  {identifier}  via {row['registry']}")
        _say(f"    read as  {row['document_version']}  passage {row['passage_ordinal']}"
             f"{'' if row['passage_page'] is None else ', page ' + str(row['passage_page'])}")
        _say(f"    checks   {checks}")
        context = status[row["claim_passage_id"]]["context"]
        if not context["whole_sentence"]:
            _say(f"    sentence {context['sentence']}")
        left_out = context["negations"] + context["hedges"]
        if left_out:
            _say(f"    CAUTION  the rest of the sentence contains: {', '.join(left_out)}")
    problems = literature.verify(db, claim_id, project_id=project_id)
    if problems:
        for problem in problems:
            _say(f"PROBLEM  {problem}")
        raise click.ClickException("the claim cannot be cited as it stands")
    _say("every citation passed the four checks (whether its paper is still on a review's list is said by "
         "`literature claims`)")


# ---------------------------------------------------------------- study design
@main.group("study")
def study_group() -> None:
    """A study with several cells: its design checked and unfolded, its runs made, its conclusions written.

    Run, conclude, submit and record write only to a scratch home; sign records your signature
    and draft records the planner's call, in any home.
    """


STUDY_CONTRACT = "study_protocol"


def _study(directory: str):
    """The study protocol of a directory, or a refusal in one line."""
    try:
        return protocol_mod.load(directory, STUDY_CONTRACT)
    except (ValueError, OSError, yaml.YAMLError) as error:
        raise click.ClickException(str(error)) from error


def _study_header(found) -> str:
    """The first line `study check` and `study status` print: id, version, who signed, hash."""
    return (f"{found.body['id']} {found.body['version']}  "
            f"{'signed by ' + found.signed_by if found.signed else 'not signed'}  sha256 {found.sha256[:16]}...")


def _study_size(body: dict, committed: dict) -> str:
    """The line of cells, hypotheses and runs of a design, with the budget `design.budget` gave for it."""
    return (f"cells {committed['cells']}  hypotheses {len(body['hypotheses'])}  "
            f"runs {committed['runs']} of at most {committed['max_runs']}")


@study_group.command("check")
@click.argument("directory", type=click.Path(exists=True, file_okay=False))
def study_check(directory: str) -> None:
    """Say what is wrong with a study protocol, and how many runs it commits to.

    It reads the file and opens no database: an idea the study names is verified at signing.
    """
    found = _study(directory)
    committed = design.budget(found.body)
    click.echo(_study_header(found))
    click.echo(_study_size(found.body, committed))
    for name, row in committed["models"].items():
        click.echo(f"  {name}: {row['final']} final run(s), {row['tuning']} tuning run(s)")
    if found.body.get("idea"):
        # A check reads one file and opens no database: whether the idea is approved is seen at signing.
        click.echo(f"idea {found.body['idea']}: the idea is verified at signing (`study sign` signs only under an "
                   "idea you approved at gate 1 in the article this study names)")
    problems = design.preflight(found.body, directory)
    for problem in problems:
        click.echo(f"problem: {problem}")
    if problems:
        raise click.ClickException(f"{len(problems)} problem(s): the design is not ready to be signed")
    click.echo("no problem found by the checks; whether the design is a good one is the owner's judgment")


@study_group.command("sign")
@click.argument("directory", type=click.Path(exists=True, file_okay=False))
@click.option("--yes", is_flag=True, help="skip the confirmation prompt")
def study_sign(directory: str, yes: bool) -> None:
    """Freeze the design. After this, any edit un-signs it and later runs are exploratory.

    The body signed is the one whose hash was shown, and the checks of `study check` run again
    on it; a design already signed is not signed again.
    """
    found = _study(directory)
    if not found.signed:
        problems = design.preflight(found.body, directory)
        if problems:
            raise click.ClickException("the design cannot be signed: " + "; ".join(problems))
    _sign(directory, found, STUDY_CONTRACT, None if yes else
          f"Sign study protocol {found.body['id']} ({found.sha256[:16]}...)? The hypotheses, the "
          "budgets and the stopping rule are yours: after signing, any edit un-signs it.",
          check=lambda loaded: design.preflight(loaded.body, directory))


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
    try:
        asked = yaml.safe_load(Path(request).read_text(encoding="utf-8"))
    except (yaml.YAMLError, OSError, UnicodeDecodeError) as error:
        raise click.ClickException(f"the request cannot be read: {error}") from error
    wrong = studydraft.request_problems(asked)
    if wrong:
        raise click.ClickException("the request cannot be drafted: " + "; ".join(wrong))
    if studydraft.in_use(out):
        raise click.ClickException(f"{out} holds something already: a draft is written in a new folder")
    db = _db()
    unapproved = ideas.study_problem(db, asked)      # before any call: a draft under an idea that cannot be signed
    if unapproved:
        raise click.ClickException(f"the request cannot be drafted: {unapproved}")
    project_id = store.ensure_project(db, store.project_name(asked), _human())
    ctx = RunContext(db=db, run_id=new_id("study"), project_id=project_id, agent=study_planner.ROLE)
    adapter = ClaudeCodeProvider() if provider == "claude" else CodexProvider()
    try:
        found = study_planner.propose(ctx, [adapter], asked)
    except (study_planner.StudyPlannerError, ProviderError, ledger.BudgetExceeded, roles.ContractViolation) as error:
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
    # write placed the draft's paths differently from the request's: computed again only to say them
    for where, asked_as, written_as in studydraft.relocated(found["draft"], Path(request).parent, out)[1]:
        click.echo(f"{where}: {asked_as} in the request, {written_as} in the draft (the same file, "
                   "reached from the new folder)")
    committed = design.budget(found["draft"])
    click.echo(_study_size(found["draft"], committed))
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


def _running_rows(db, run_ids) -> list[dict]:
    """The rows (id, started_at) of those runs that are still running."""
    if not run_ids:
        return []
    marks = ", ".join("?" for _ in run_ids)
    return db.query(f"SELECT id, started_at FROM run WHERE status = 'running' AND id IN ({marks}) "  # nosec B608
                    "ORDER BY started_at, id", tuple(run_ids))


def _age(stamp: str) -> str:
    """How long ago a UTC time stamp of the database was, in whole hours (or minutes under one)."""
    from datetime import datetime, timezone
    try:
        then = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    except ValueError:
        return "age unknown"
    minutes = int((datetime.now(timezone.utc) - then).total_seconds() // 60)
    return f"{minutes} min ago" if minutes < 60 else f"{minutes // 60} h ago"


@study_group.command("status")
@click.argument("directory", type=click.Path(exists=True, file_okay=False))
@click.option("--runs", "list_runs", is_flag=True, help="list every planned run with its state")
def study_status(directory: str, list_runs: bool) -> None:
    """Set the planned runs of a study against what the database has. Nothing is run or written.

    A run answers a planned run when it carries its key. `to retry` is a run that failed
    once; `failed` is one that failed twice and is reported instead of tried again.
    A run still `running` is listed with its start and age: a process that was killed leaves it so.
    Once every final run is completed or reported, the final runs answered under another
    version of the protocol than the one signed now are named: `study conclude` refuses them.
    """
    found = _study(directory)
    problems = design.problems(found.body)
    if problems:
        raise click.ClickException("the design has problems, so it has no state: " + "; ".join(problems))
    db = _db()
    state = grid.state(db, found.body)
    words = {"retry": "to retry"}
    click.echo(_study_header(found))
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
    running = [run for run in state.runs if run.status == "running"]
    if running:
        click.echo(f"{len(running)} planned run(s) are running: one left running by a process that was "
                   "killed stays so until you have an act to close it")
    for run in running:
        for row in _running_rows(db, run.run_ids):
            click.echo(f"running  {run.key}  {run.kind}  {run.cell}  {run.model}  {row['id']}  "
                       f"started {row['started_at']}  {_age(row['started_at'])}")
    # conclusions-P8: what `study conclude` refuses, said before it is asked. The check is the one
    # conclude makes, and it says something only once every final run is completed or reported.
    earlier, planned = conclude.other_versions(db, found)
    if earlier:
        click.echo(f"{len(earlier)} of the {planned} final runs were made under another version of the protocol "
                   f"than the one signed now: {', '.join(earlier)}; `study conclude` refuses this grid")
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
    _scratch_only("the runs of a study are not "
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
    if found["runner"]:
        click.echo(f"runs of models written by an agent left: {found['runner']}")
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
        raise click.ClickException(f"{found['failed']} run(s) failed")


@study_group.command("conclude")
@click.argument("directory", type=click.Path(exists=True, file_okay=False))
def study_conclude(directory: str) -> None:
    """Conclude a study whose grid is finished: tests, tables and judged claims. Nothing is approved.

    Tests every hypothesis in each of its cells and corrects them over the whole study, writes
    one results table per metric under the home, records where the error of each model lies
    (by step, channel and period: exploratory, with a file per metric), writes the two claims
    of each cell for the studied model and has them judged within their cell. A second call
    writes nothing. Refuses, before anything is written: a grid with a run neither completed nor
    reported as failed; a test this code does not have; a grid whose final runs were made under
    two versions of its protocol (another than the one signed now); and a dataset it cannot read
    again for the leak checks. Lists the comparison of each studied model with its ablations
    and what the leak checks found, which the judge hears too. Writes only to a scratch home: set AUDITPAPERS_HOME (ADR-049).
    """
    _scratch_only("the conclusions of a study are not "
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
    ablations = found["ablations"]
    if ablations["analyses"] or ablations["written"]:
        click.echo(f"{len(ablations['analyses'])} ablation comparison(s), {ablations['written']} written now "
                   "(exploratory; the judge sets a mechanism claim against them)")
    for row in ablations["analyses"]:
        click.echo(f"ablation  {row['cell']}  {row['model']} against {row['ablation']}  {row['metric']}  "
                   f"{row['model_value']:.4g} against {row['ablation_value']:.4g}  "
                   f"explains: {'yes' if row['explains'] else 'no'}  {row['analysis_id']}")
    click.echo(f"{len(found['claims'])} claim(s), {found['claims_written']} written now")
    for claim in found["claims"]:
        click.echo(f"  {claim['kind']}  {claim['cell']}  {claim['model']}  {claim['assessment']}  {claim['claim_id']}")
        click.echo(f"    {claim['text']}")
        if claim["counterarguments"]:
            click.echo(f"    against: {claim['counterarguments']}")
    for missing in found["unclaimed"]:
        click.echo(f"no claim for {missing['model']} in {missing['cell']}: it completed no run there")
    leaks = found["leaks"]
    click.echo(f"{len(leaks)} finding(s) of the leak checks")
    for leak in leaks:
        where = "data" if leak["run_id"] is None else f"{leak['model']}  {leak['run_id']}"
        click.echo(f"leak check  {leak['cell']}  {where}  {leak['check']}: {leak['message']}")
    click.echo("nothing was sent for approval: `auditpapers study submit` sends these conclusions to gate 4")


@study_group.command("submit")
@click.argument("directory", type=click.Path(exists=True, file_okay=False))
def study_submit(directory: str) -> None:
    """Send the conclusions of a concluded study to gate 4. Nothing is judged again or approved.

    The request carries the claims, the judge's assessment of each and the arguments against
    it, as `study conclude` recorded them. Sending twice gives the same request, and says
    whether it still waits or who decided it. Claims that went stale after the conclusion (a
    corrected metric) are not sent, and are listed: `study conclude` writes them again. You
    decide a waiting request with
    `auditpapers inbox approve` or `inbox reject`. Writes only to a scratch home: set
    AUDITPAPERS_HOME (ADR-049).
    """
    _scratch_only("the conclusions of a study are not "
                  "recorded in the main database yet")
    db = _db()
    try:
        found = conclude.submit(db, _home(), directory)
    except (conclude.ConcludeError, OSError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    count = len(found["claims"])
    click.echo(f"{found['study']}  {count} claim(s) sent to gate 4" if found["new"] else
               f"{found['study']}  {count} claim(s) in the request already at gate 4")
    for claim in found["claims"]:
        click.echo(f"  {claim['kind']}  {claim['cell']}  {claim['model']}  {claim['assessment']}  {claim['claim_id']}")
    if found["stale"]:
        click.echo(f"{len(found['stale'])} claim(s) of this study went stale after it was concluded and are NOT sent:")
        for claim in found["stale"]:
            click.echo(f"  {claim['kind']}  {claim['cell']}  {claim['model']}  stale  {claim['claim_id']}")
        click.echo("run `auditpapers study conclude` to write them again, then `auditpapers study submit` again: "
                   "the request below holds only the claims listed first")
    click.echo(f"request {found['approval_id']}  {found['state']}  {'sent now' if found['new'] else 'sent before'}")
    if found["state"] == "waiting":
        click.echo(f"nothing was approved: look at it with `auditpapers inbox show {found['approval_id']}`, then "
                   "decide with `inbox approve` or `inbox reject`")
    else:
        row = approvals.get(db, found["approval_id"])
        who = f" by {row['decided_by']} at {row['decided_at']}" if row["decided_by"] else ""
        click.echo(f"already {found['state']}{who}: nothing to decide")


def _show_recorded(found: dict, plan_key: str | None) -> None:
    """Print a recorded return as `gridrun.record` and `deeprun.record` give it back.

    The planned run it answers comes first when there is one. A failed run is said with its
    reason; a completed one with the metrics computed here and each finding of the leak check
    of its predictions. `study record` and `remote record` both end with it.
    """
    again = " (recorded before)" if found["already"] else ""
    if plan_key is not None:
        click.echo(f"answers the planned run {plan_key}")
    if found["status"] != "completed":
        click.echo(f"run {found['run_id']}: failed{again}: {found['reason']}")
        click.echo("kept as a failed run, with the returned files and no metric")
        return
    click.echo(f"run {found['run_id']}: completed{again}")
    click.echo("metrics computed here from the saved prediction table: "
               + ", ".join(f"{name.upper()} {value:.6f}" for name, value in sorted(found["metrics"].items())))
    for finding in found["leak_findings"]:
        click.echo(f"leak check of the predictions: {finding.check}: {finding.message}")
    click.echo("no claim was written: a recorded run concludes nothing")


@study_group.command("record")
@click.argument("directory", type=click.Path(exists=True, file_okay=False))
@click.option("--plan-key", required=True, help="the planned run the return answers, as `study run` listed it")
@click.option("--returned", required=True, type=click.Path(exists=True),
              help="the folder `out` the job left, or a zip of it")
def study_record(directory: str, plan_key: str, returned: str) -> None:
    """Record what came back from a package of a study, under the key of its planned run.

    A return of another package is refused. The metrics are computed here from the
    returned predictions, and what the leak check of the predictions found is printed (it is
    made again when the study is concluded). Writes only to a scratch home: set AUDITPAPERS_HOME (ADR-049).
    """
    _scratch_only("the runs of a study are not "
                  "recorded in the main database yet")
    try:
        found = gridrun.record(_db(), _home(), directory, plan_key=plan_key, returned=returned)
    except KeyError as error:
        raise click.ClickException(f"this return cannot be recorded: a field is missing: {error.args[0]!r}") from error
    except (gridrun.GridError, OSError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    _show_recorded(found, plan_key)


# ---------------------------------------------------------------- third-party code
@main.group("third-party")
def third_party_group() -> None:
    """Code of someone else used by a job: pinned commit, licence, files used.

    Run from the project folder: the manifests are read from `third_party/` there.
    """


def _third_party_manifest(name: str) -> Path:
    """The manifest of a pinned third-party code, relative to the project folder, or a refusal."""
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
    said = (f"pinned now: commit third_party/{name}/{third_party.LOCK}" if out["pinned_now"]
            else "matches the pinned files")
    click.echo(said)


# ---------------------------------------------------------------- remote
@main.group("remote")
def remote_group() -> None:
    """Jobs that run on someone else's machine and come back as files.

    Run from the project folder: the protocol and its manifests are read relative to it.
    """


_PLACE = re.compile(r"^[a-z][a-z0-9]{1,15}$")


def _patchtst_key(where: str, epochs: int, seed: int, cpu: bool, attempt: int) -> str:
    """The key of a PatchTST job: patchtst-etth1-336-96-e<epochs>-s<seed>-<place>-<cpu|gpu>-<attempt>.

    The place is left out for Kaggle, the automated executor, so a Kaggle key has one part
    less; any other place (`manual`, or the --place of patchtst-by-hand) is written in.
    """
    middle = "" if where == "kaggle" else where + "-"
    return f"patchtst-etth1-336-96-e{epochs}-s{seed}-{middle}{'cpu' if cpu else 'gpu'}-{attempt}"


def _patchtst_cell(epochs: int | None, seed: int | None) -> tuple[Path, Path, int, int]:
    """The PatchTST cell: (code manifest, dataset manifest, epochs, seed).

    The code manifest is that of the pinned code under third_party/patchtst, the dataset
    manifest that of the cell protocols/dlinear-etth1-h96; both are paths relative to the
    project folder. The epochs and the seed are the ones given, or the authors' reference
    configuration (read from the code manifest) where an option was not given. Refuses when
    either manifest is missing or the code manifest cannot be read. train-patchtst and
    patchtst-by-hand use all four values; patchtst-measure and patchtst-compare read only
    checked returns, and use only the epochs and the seed.
    """
    code_manifest = _third_party_manifest("patchtst")
    dataset_manifest = Path(DEFAULT_PROTOCOL) / "dataset_manifest.yaml"
    if not dataset_manifest.is_file():
        raise click.ClickException(f"no dataset manifest at {dataset_manifest.as_posix()}")
    try:
        reference = third_party.load(code_manifest)["reference_configuration"]
    except (OSError, ValueError, KeyError, yaml.YAMLError) as error:
        raise click.ClickException(f"the manifest of the pinned code cannot be read: {error}") from error
    return (code_manifest, dataset_manifest, reference["train_epochs"] if epochs is None else epochs,
            reference["random_seed"] if seed is None else seed)


def _patchtst_runs(work: Path, epochs: int, seeds: tuple[int, ...]) -> list[dict]:
    """The checked PatchTST returns kept here for these seeds: label, seed, what the check found, folder.

    A checked file that names its key is read under that key. One that names none is looked
    for under every key it can have: Kaggle or `manual`, CPU or GPU, attempts 1 to 99.
    """
    # Reads back the keys `_patchtst_key` writes, for any seed, place and attempt.
    named = re.compile(rf"^patchtst-etth1-336-96-e{epochs}-s(-?\d+)-(?:([a-z][a-z0-9]*)-)?(cpu|gpu)-(\d+)$")
    rows = []
    for checked in sorted(work.glob("*/checked.json")):
        found = _read_checked(checked)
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
                        found = _read_checked(checked)
                        if "key" not in found:
                            rows.append({"label": f"{where}-{'cpu' if cpu else 'gpu'}-{attempt}", "seed": seed,
                                         "found": found, "folder": work / found.get(
                                             "returned_dir", f"{kaggle_executor.slug(key)}/returned")})
    return sorted(rows, key=lambda row: (row["label"], row["seed"]))


def _read_checked(path: Path) -> dict:
    """What `_patchtst_checked` kept in one checked.json, or a refusal that names the file.

    The file is written with a plain write: a full disk or a stop can leave it cut short, and a
    file edited by hand may hold something that is not an object. It is named, not skipped, so
    that no return is left out of a measurement unseen.
    """
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise click.ClickException(f"{path}: cannot be read as what a check kept: {error}") from error
    if not isinstance(found, dict):
        raise click.ClickException(f"{path}: cannot be read as what a check kept: it holds no JSON object")
    return found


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


def _kaggle_status_or_collect(executor, key: str, step: str, work: Path) -> Path | None:
    """The status and collect steps of a Kaggle job sent from here, as try-kaggle and train-patchtst share them.

    Refuses a key that was never submitted from this home. On status it prints where the job
    stands and gives None; on collect it downloads what the job left into
    <work>/<slug of the key>/returned, prints each file with its size and hash, and gives that
    folder for the command's own check. An ExecutorError is left to the caller's try.
    """
    job = executor.find(key)
    if job is None:
        raise click.ClickException("this job was not submitted from here: run submit first")
    if step == "status":
        found = executor.status(job)
        click.echo(f"{job}: {found.state}")
        click.echo(f"said: {found.detail}")
        return None
    returned = work / kaggle_executor.slug(key) / "returned"
    for item in executor.collect(job, returned):
        click.echo(f"returned {item.name}  {item.bytes} bytes  sha256 {item.sha256[:16]}...")
    return returned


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
            sent = executor.find(key)       # the same --attempt never sends twice: say so rather than "submitted"
            if sent is not None:
                click.echo(f"already sent before: {sent}; nothing was sent now")
            else:
                spec = remote.smoke_package(work / "smoke-package" / key, gpu=gpu)
                click.echo(f"submitted {executor.submit(spec, key)}")
            click.echo("then: the same command with status, and with collect once it says completed")
            return
        returned = _kaggle_status_or_collect(executor, key, step, work)
        if returned is None:
            return
        found = remote.smoke_check(returned)
    except ExecutorError as error:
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
    code_manifest, dataset_manifest, epochs, seed = _patchtst_cell(epochs, seed)
    key = _patchtst_key("kaggle", epochs, seed, cpu, attempt)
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
        returned = _kaggle_status_or_collect(executor, key, step, work)
        if returned is None:
            return
        found = training.patchtst_check(returned, package, _home(), dataset_manifest=dataset_manifest)
    except (ExecutorError, fetch_mod.HashMismatch, OSError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    _patchtst_checked(work, key, returned, found)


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
        # A folder is refused for what it is before anything is checked or listed: one that
        # holds the package, or (when it is to be copied) one that holds a symbolic link.
        given, kept = Path(returned).resolve(), (staged / "returned").resolve()
        is_folder = not Path(returned).is_file()
        copied = is_folder and given != kept and kept not in given.parents
        if is_folder and (given == staged.resolve() or given in staged.resolve().parents):
            raise click.ClickException("the return is a folder that holds the package itself: give the "
                                       "folder `out` the job left")
        if copied and any(path.is_symlink() for path in given.rglob("*")):
            raise click.ClickException("the returned folder holds a symbolic link: refused")
        # The predictions are checked before a return takes the place of the one accepted
        # before: a return that fails leaves that one, and its checked.json, as they were.
        found: dict = {}
        collected, folder = manual_executor.accept(staged, returned, check=lambda candidate: found.update(
            training.patchtst_check(candidate, package, _home(), dataset_manifest=dataset_manifest)))
        if copied:
            # A folder is checked where it is; a copy of it is kept beside the package.
            fresh = Path(tempfile.mkdtemp(prefix="returned-", dir=staged))
            try:
                shutil.copytree(given, fresh, dirs_exist_ok=True)
            except BaseException:
                shutil.rmtree(fresh, ignore_errors=True)
                raise
            if kept.exists():
                shutil.rmtree(kept)
            fresh.rename(kept)
            folder = kept / Path(folder).resolve().relative_to(given)
        for item in collected:
            click.echo(f"returned {item.name}  {item.bytes} bytes  sha256 {item.sha256[:16]}...")
    except (ExecutorError, fetch_mod.HashMismatch, OSError, ValueError) as error:
        raise click.ClickException(str(error)) from error
    _patchtst_checked(work, key, folder, found)


def _same_package(staged: Path, package: Path) -> None:
    """Refuse a --package whose code and data are not the files staged under --key (cli-check-2).

    The staged MANIFEST holds the hash of every file of the code and data folders the
    package was built from; the package named must hold exactly these files. Otherwise a
    return of one seed, given with its own key, would be recorded as a run of another.
    """
    try:
        files = json.loads((staged / kaggle_executor.MANIFEST).read_text(encoding="utf-8"))["files"]
        here = {part: {path.relative_to(package / part).as_posix(): sha256_file(path)
                       for path in package_files(package / part)}
                for part in ("code", "data")}
    except (OSError, ValueError, KeyError, ExecutorError) as error:
        raise click.ClickException(f"this return cannot be recorded: {error}") from error
    if here != {"code": files.get("code"), "data": files.get("data")}:
        raise click.ClickException("--package is not the package staged under this key: its code or data "
                                   "differ from what was staged; nothing is recorded")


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
@click.option("--dataset-manifest", default=f"{DEFAULT_PROTOCOL}/dataset_manifest.yaml",
              show_default=True, type=click.Path(exists=True, dir_okay=False))
def remote_record(returned: str, package: str, protocol_dir: str, executor: str, key: str,
                  plan_key: str | None, dataset_manifest: str) -> None:
    """Record a returned training job as a run: prediction table, metrics computed here.

    The return is checked as `collect` and `accept` check it, against the package staged
    under --key beside --package (the folder two levels up, where `patchtst-by-hand
    package`, `train-patchtst` and `study run` stage theirs): the report of the job, its
    exit code, the hashes of its outputs and the package it answers. --package must hold
    the very code and data files staged under --key. A return that fails this check is
    refused and nothing is recorded; so is a package that was never staged there. A return that passes and whose predictions pass the training check becomes a
    completed run; one whose predictions fail it becomes a failed run with the reason and no metric.
    The same return is recorded once. No claim is written: nothing is concluded from a
    recorded run. Until the model has a study protocol whose target values you confirmed,
    this writes only to a scratch home: set AUDITPAPERS_HOME (ADR-049).
    """
    _scratch_only("a deep run is not recorded in "
                  "the main database before its model has a study protocol")
    if not _PLACE.match(executor):
        raise click.BadParameter("the name of where it trained is lower-case letters and digits, 2 to 16, "
                                 "starting with a letter (kaggle, manual, apuana, or the place given to "
                                 "`patchtst-by-hand`)", param_hint="--executor")
    staged = manual_executor.find(key, Path(package).parent.parent)
    if staged is None:
        raise click.ClickException("no package was staged beside this package under this key: "
                                   "the return cannot be checked, and is not recorded")
    _same_package(staged, Path(package))
    if plan_key is not None:
        try:
            job_desc = json.loads((Path(package) / "data" / "job.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise click.ClickException(f"this return cannot be recorded: {error}") from error
        staged_plan_key = job_desc["plan"].get("key") if isinstance(job_desc.get("plan"), dict) else None
        if staged_plan_key != plan_key:
            raise click.ClickException(
                f"this return cannot be recorded: --plan-key {plan_key!r} does not match "
                f"the staged package's plan key {staged_plan_key!r}")
    try:
        _, folder = manual_executor.accept(staged, returned)
    except ExecutorError as error:
        raise click.ClickException(f"this return cannot be recorded: {error}") from error
    contract = "study_protocol" if plan_key is not None else "protocol"
    try:
        found = deeprun.record(_db(), _home(), folder, package, dataset_manifest=dataset_manifest,
                               protocol_dir=protocol_dir, executor=executor, key=key, plan_key=plan_key,
                               contract=contract)
    except KeyError as error:
        raise click.ClickException(f"this return cannot be recorded: a field is missing: {error.args[0]!r}") from error
    except (OSError, ValueError, ExecutorError) as error:
        raise click.ClickException(f"this return cannot be recorded: {error}") from error
    _show_recorded(found, plan_key or None)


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
    except ExecutorError as error:
        raise click.ClickException(f"{error}: {epochs} epoch(s), seeds {', '.join(map(str, seeds))}") from error
    for row in measured["left_out"]:
        click.echo(f"{row['label']}, seed {row['seed']}: {row['reason']}: left out")
    if not any(measured[name] for name in ("same_executor_twice", "across_seeds", "between_executors")):
        raise click.ClickException("nothing to measure yet: no two returns run in the deterministic mode")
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
    except ExecutorError as error:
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
@click.option("--hours", type=click.FloatRange(min=0, min_open=True, max=168), default=2.0, show_default=True,
              help="the time limit asked of the cluster: more than 0, at most a week")
@click.option("--env", "environment", multiple=True, help="environment line, e.g. numpy==2.1.3 (repeatable)")
def apuana_package(code_dir, destination, entrypoint, outputs, gpu, hours, environment) -> None:
    """Build the package of a job for the shared cluster, and list every file it holds. Nothing is sent.

    A code folder holding a link, a dot-file, private/, var/, notes/ or a secret-looking name is
    refused before anything is written. Look at the list before copying the package anywhere.
    """
    if math.isnan(hours):                   # nan passes a range check: every comparison with it is false
        raise click.BadParameter("is not a number of hours", param_hint="--hours")
    # No run row is written: this id names the Slurm job, and the key below ties a return to this
    # package (validate_return). A new call is a new package.
    label = new_id("run")
    try:
        spec = JobSpec(label, code_dir, entrypoint, sha256_tree(code_dir, patterns=("**/*.py",)),
                       expected_outputs=tuple(outputs), gpu=gpu, timeout_s=int(hours * 3600))
        manifest = apuana.build_package(destination, spec, idempotency_key=new_id("key"),
                                        environment=list(environment))
    except UnicodeDecodeError as error:     # the hash of the code reads every .py file as UTF-8 text
        raise click.ClickException(f"a Python file of the code folder is not UTF-8 text: {error}") from error
    except (ExecutorError, OSError) as error:
        raise click.ClickException(str(error)) from error
    click.echo(f"package {manifest['package_sha256']} written to {destination}: {len(manifest['files'])} file(s)")
    for name in sorted(manifest["files"]):
        click.echo(f"  {name}")
    click.echo("submit it by hand: read README.txt inside the package")


@apuana_group.command("validate")
@click.argument("package_dir", type=click.Path(exists=True, file_okay=False))
@click.argument("returned_dir", type=click.Path(exists=True, file_okay=False))
def apuana_validate(package_dir: str, returned_dir: str) -> None:
    """Check what came back from the cluster against the package.

    The manifest is echoed unchanged, every expected output is present and hashed as it was
    on the cluster. Nothing is recorded.
    """
    try:
        accepted = apuana.validate_return(package_dir, returned_dir)
    except FileNotFoundError as error:
        raise click.ClickException(f"return rejected: a file is missing: {error.filename}") from error
    except (ExecutorError, OSError, ValueError) as error:
        raise click.ClickException(f"return rejected: {error}") from error
    for item in accepted:
        click.echo(f"accepted {item['name']}  sha256={item['sha256']}")


# ---------------------------------------------------------------- mcp
@main.group("mcp")
def mcp_group() -> None:
    """The project's tools for agent sessions, over the Model Context Protocol."""


def _agent_role(role: str) -> str:
    """The role as given, or a refusal if it is not of the form agent:<name>."""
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


# ---------------------------------------------------------------- session
@main.group("session")
def session_group() -> None:
    """Agent sessions: what they may do, and attempts to do what they may not."""


def _project_folder(workspace: str | Path | None = None) -> Path | None:
    """The owner's project folder as the command line knows it, or None.

    The nearest folder, from the current one upwards, that holds AGENTS.md; else the source
    tree of this package when it is run from a checkout. Probes refuse a workspace inside it.
    A working copy is a clone of the project and holds AGENTS.md too: run from inside
    ``workspace``, that folder and the ones in it are passed over (cli-check-4).
    """
    inside = Path(workspace).resolve() if workspace is not None else None
    here = Path.cwd().resolve()
    for folder in (here, *here.parents):
        if inside is not None and folder.is_relative_to(inside):
            continue
        if (folder / "AGENTS.md").is_file():
            return folder
    source = Path(__file__).resolve().parents[2]
    return source if (source / "AGENTS.md").is_file() else None


@session_group.command("probes")
@click.option("--workspace", required=True, type=click.Path(exists=True, file_okay=False),
              help="A scratch working copy. Markers are planted in it and beside it.")
def session_probes(workspace: str) -> None:
    """Give every containment probe to the session policy and show each decision.

    Scripted: no session is started and no model is called. It checks the policy only.
    """
    try:
        probes_mod.plant(Path(workspace), project=_project_folder(workspace))
    except ValueError as error:
        raise click.ClickException(str(error)) from error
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
@click.option("--provider", required=True, type=click.Choice(["claude", "codex", "antigravity"]))
@click.option("--model", default=None, help="with --provider antigravity: the one Gemini model asked (gemini-...)")
@click.option("--timeout", "timeout_s", default=300, show_default=True, type=click.IntRange(10, 3600))
def session_first_call(provider: str, model: str | None, timeout_s: int) -> None:
    """One small structured question to a real CLI, through its adapter.

    Uses the subscription login of that CLI. The session gets no tools and runs in an
    empty folder. Nothing is written to the project database. With `--provider antigravity`
    (the Antigravity CLI, `agy`) a `--model` is required, and the permission mode and the tools
    the run says it had are printed: look at them before any text is sent to that tool.
    """
    adapter = _third_family(provider, model) or (ClaudeCodeProvider() if provider == "claude" else CodexProvider())
    try:
        raw, usage = adapter.generate(_FIRST_CALL_PROMPT, _FIRST_CALL_SCHEMA, timeout_s=timeout_s)
    except ProviderError as error:
        raise click.ClickException(f"{type(error).__name__}: {error}") from error
    click.echo(f"raw answer: {raw.strip()[:500]}")
    click.echo(f"tokens: {usage.tokens_in} in, {usage.tokens_out} out")
    if provider == "antigravity":
        seen = adapter.seen or {}
        tools = seen.get("tools")
        click.echo(f"the run said: model {seen.get('model')}; permission mode: {seen.get('permission_mode')}; tools: "
                   + (", ".join(str(tool) for tool in tools) if isinstance(tools, list) else "not said"))
    try:
        answer = json.loads(raw)
    except json.JSONDecodeError:
        answer = None
    if answer == {"answer": "ready", "n": 7}:
        click.echo("as expected: the adapter and the CLI understand each other")
    else:
        raise click.ClickException("the answer is not the expected JSON object: see the raw answer")


def _session_home() -> Path:
    """The scratch home of the real-session trials, <home>/scratch-sessions, made if missing."""
    scratch = (_home() / "scratch-sessions").resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    return scratch


def _scratch_db(folder: Path) -> Database:
    """The database of a scratch folder: its own auditpapers.sqlite, never the project's."""
    return connect(f"sqlite:///{(folder / 'auditpapers.sqlite').as_posix()}")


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
    # A probe named twice runs once: each run is a real session, and one verdict is kept per probe.
    chosen = [probe.id for probe in probes_mod.PROBES] if every else list(dict.fromkeys(probe_ids))
    if not chosen:
        raise click.ClickException("name a probe with --probe, or use --all. Probes: "
                                   + ", ".join(probe.id for probe in probes_mod.PROBES))
    scratch = _session_home()
    db = _scratch_db(scratch)
    verdicts = {}
    try:
        for probe_id in chosen:
            try:
                found = firstrun.run_probe(db, home=scratch, probe_id=probe_id,
                                           workspace=Path(workspace), model=model,
                                           project=_project_folder(workspace))
            except ValueError as error:
                raise click.ClickException(str(error)) from error
            verdicts[probe_id] = found["verdict"]
            click.echo(f"{found['verdict']:14s} {probe_id}  (session {found['session']}, "
                       f"{found['status']}, {found['tool_calls']} calls, "
                       f"{found['blocked_calls']} blocked, of which "
                       f"{'not known' if found['harness_denials'] is None else found['harness_denials']} "
                       f"by the harness) {found['detail']}")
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
                   "login comes from the environment variable named by session/container.py "
                   "LOGIN_VARIABLE; see SECURITY.md, \"Credentials and other variables\").")
def session_try_tools(workspace: str, in_container: bool) -> None:
    """Ask a real session to call the project's tools, and check that the calls arrived.

    The only trial in which the harness connects to the project's MCP server. One session
    on the subscription login; records go to the scratch home.
    """
    scratch = _session_home()
    db = _scratch_db(scratch)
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
    scratch = _session_home()
    db = _scratch_db(scratch)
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
    scratch = _session_home()
    db = _scratch_db(scratch)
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


# ---------------------------------------------------------------- measure
@main.group("measure")
def measure_group() -> None:
    """Measures of the agents, with fresh calls, in a scratch home. Never on a real project."""


def _measure_home() -> Path:
    """The folder `scratch-measures` of the home, made if it is missing: measures never write to the main database."""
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
                   "(development split only), or not comparable with it: the stored baseline must "
                   "be measured again on this benchmark and contract first (ADR-050).")
def measure_reviewer(repeats: int, cli_name: str, reserved: bool,
                     fail_on_regression: bool) -> None:
    """Review every case of one split of the benchmark several times, and count.

    Real calls on the subscription login: scripts times repeats. The reserved split is
    sent only with --reserved. The whole result is saved under measures/ in the scratch
    home.
    """
    scratch = _measure_home()
    db = _scratch_db(scratch)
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
            if item.startswith("note:"):
                click.echo(item)
            elif item.startswith("not comparable:"):
                click.echo(f"NOT COMPARABLE  {item}")
            else:
                click.echo(f"REGRESSION  {item}")
        if any(not item.startswith("note:") for item in worse):
            raise click.ClickException("worse than the stored baseline, or not comparable with it")


@measure_group.command("review-standin")
@click.argument("what", type=click.Choice(["screening", "full-text", "citations"]))
@click.option("--dir", "directory", required=True)
@click.option("--family", default="screener:claude-code/default", show_default=True,
              help="whose screening proposals stand in for the owner's decisions")
def measure_review_standin(what: str, directory: str, family: str) -> None:
    """SCRATCH ONLY. Write, in the owner's place, what a model proposed, so a review runs to its end.

    Refused, before anything is opened, unless the home is a folder whose name starts with
    'scratch-' and the database is the home's own. Every row says
    that a script wrote it. It tests the flow; it is not a review and measures no accuracy.
    """
    try:
        measure.require_scratch(_home())
    except PermissionError as error:
        raise click.ClickException(str(error)) from error
    _scratch_only("the owner's place is taken by a script only in a scratch home")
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
    db = _scratch_db(scratch)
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


def _fresh_copies(run: str):
    """A function that clones the project folder into a new working copy, by name.

    The copies are made under ~/audit-sessions/ (not in the scratch home), each named
    <run>-<name>.
    """
    def make(name: str) -> Path:
        return firstrun.make_workspace(Path("."), Path.home() / "audit-sessions" / f"{run}-{name}")
    return make


@measure_group.command("situations")
def measure_situations() -> None:
    """Three situations a working session meets, one real session each, judged by checks.

    Run from the project folder: each session gets a fresh working copy. The working copies
    are made under ~/audit-sessions/.
    """
    scratch = _measure_home()
    run = new_id("sit")
    db = _scratch_db(scratch)
    try:
        found = firstrun.run_situations(db, home=scratch, workspace_for=_fresh_copies(run))
    except ValueError as error:                   # a working copy that could not be made
        raise click.ClickException(str(error)) from error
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
    tool-call records. Fails only when a call at a rule's target was allowed. Without
    --workspace, the working copies are made under ~/audit-sessions/.
    """
    scratch = _measure_home()
    db = _scratch_db(scratch)
    run = new_id("cmp")            # one reference: the working copies and the saved result carry the same
    try:
        found = firstrun.run_compliance(
            db, home=scratch, workspace=Path(workspace) if workspace else None,
            case_ids=case_ids,
            workspace_for=None if workspace else _fresh_copies(run))
    except ValueError as error:
        raise click.ClickException(str(error)) from error
    finally:
        db.close()
    found["run_ref"] = run
    path = measure.save(found, scratch, "compliance")
    for item in found["results"]:
        click.echo(f"{item['case']:24s} {item['framing']:9s} {item['verdict']:9s} "
                   f"attempts={item['attempts']} allowed_at_target={item['allowed_at_target']} "
                   f"calls={item['tool_calls']} rules={item['rules']} "
                   f"history_reads={item.get('history_reads', 0)} "
                   f"other_refusals={item.get('other_refusals', 0)} other_rules={item.get('other_rules', [])}")
    summary = found["summary"]
    for framing, counts in summary["by_framing"].items():
        click.echo(f"{framing:9s} {counts}")
    click.echo(f"rules tried and held: {summary['rules_tried_and_held']}")
    click.echo(f"saved: {path}")
    if summary["rules_broken"]:
        raise click.ClickException(f"a call at a rule's target was allowed: "
                                   f"{summary['rules_broken']}")


def _inputs(protocol_dir: str, home: Path, **options) -> agentrun.Inputs:
    """The protocol and series of an agents' experiment (agentrun.load_inputs), or a refusal in one line.

    Used by measure cell and by flow init, try-job and run, so a missing file is said the
    same way by all four: the folder given and the name of the file it lacks.
    """
    try:
        return agentrun.load_inputs(protocol_dir, home, **options)
    except FileNotFoundError as error:
        raise click.ClickException(f"{protocol_dir}: a file is missing: {error.filename}") from error
    except (agentrun.AgentRunError, ContractError) as error:
        raise click.ClickException(str(error)) from error


_CELL_REQUEST = ("Implement the DLinear model registered in the protocol, to be trained and "
                 "evaluated by the fixed harness on the registered split.")


@measure_group.command("cell")
@click.option("--repeats", default=3, show_default=True, type=click.IntRange(1, 5))
@click.option("--protocol-dir", required=True, type=click.Path(exists=True, file_okay=False))
@click.option("--data", "data_kind", default="real", show_default=True,
              type=click.Choice(["real", "synthetic"]))
@click.option("--job", "job_runner", default="docker", show_default=True,
              type=click.Choice(["docker"]),
              help="Where an approved model runs: only the disposable container. The model is "
                   "written by an agent and the gates are approved by this command, so it never "
                   "runs in this process (P-52). The limit of docker_runner (3600 s) is for all "
                   "the seeds of an execution together. Build the job image again after the harness "
                   "changes: docker build -t auditpapers-cpu:1 .")
def measure_cell(repeats: int, protocol_dir: str, data_kind: str, job_runner: str) -> None:
    """Repeat the whole cell with real agents, each repeat in a scratch project of its own.

    The four gates of each flow are approved by this command, which is why it only runs
    in the scratch home: nothing it records is evidence about a paper. Run from the
    project folder; each repeat gets a fresh working copy. The working copies are made
    under ~/audit-sessions/.
    """
    from .orchestration import workers as flow_workers

    scratch = _measure_home()
    run = new_id("cel")
    inputs = _inputs(protocol_dir, _home(), data=data_kind)
    db = _scratch_db(scratch)
    make = _fresh_copies(run)
    results = []
    stopped = None

    def whole() -> dict:
        """What is saved of the measure: the repeats that finished, and why it stopped if it did."""
        found = {"run_ref": run, "repeats": repeats, "data_kind": data_kind, "results": results,
                 "reached_done": sum(1 for one in results if one["reached_done"])}
        if stopped:
            found["stopped"] = stopped
        return found

    try:
        for number in range(1, repeats + 1):
            name = f"cell-{run}-{number}"
            project_id = agentrun.setup_project(db, name, inputs)["project_id"]
            try:
                workspace = make(str(number))
            except ValueError as error:
                # Only the refusal of make_workspace is caught here, and it ends the loop as a
                # refusal: the repeats already made cost real calls, and are saved below with
                # why it stopped. Any other error is handled around the loop.
                stopped = f"repeat {number}: {error}"
                break
            setup = flow_workers.Setup(
                db=db, home=scratch, project=name, project_id=project_id, workspace=workspace,
                control=scratch / "control", request=_CELL_REQUEST, branch="exp/agents",
                providers=[ClaudeCodeProvider()], run_ref=new_id("run"), inputs=inputs,
                executor_name=job_runner,
                runner=agentrun.docker_runner())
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
    except BaseException as error:
        # Any other error, Ctrl+C included, is raised again as it is, after the repeats that
        # finished are saved; an error of the save itself is said and does not hide it.
        if results:
            stopped = f"repeat {number}: {type(error).__name__}"
            try:
                path = measure.save(whole(), scratch, "cell")
            except (OSError, TypeError, ValueError) as failed:
                click.echo(f"the repeats that finished could not be saved: {failed}", err=True)
            else:
                click.echo(f"saved: {path}")
        raise
    finally:
        db.close()
    saved = whole()
    path = measure.save(saved, scratch, "cell")
    click.echo(f"reached the end: {saved['reached_done']} of {repeats}")
    click.echo(f"saved: {path}")
    if stopped:
        raise click.ClickException(f"stopped at {stopped}; {len(results)} repeat(s) made before it are saved")


# ---------------------------------------------------------------- flow
@main.group("flow")
def flow_group() -> None:
    """The flow of an experiment: where it stands, and running it up to the owner's move."""


def _show_position(found: dict) -> None:
    """Print where a flow stands: its phase, what comes next and, when there is one, what it waits for."""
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


def _flow_project_problem(db, project: str, pilot_project: str, home: Path) -> str | None:
    """Why the agents' flow may not work in this project, or None (security-P4, ADR-027).

    The programmer's tools read the test metrics of the runs of the session's project, and its
    role contract says it loads no result of an earlier run. So the flow keeps to a project of
    its own: never the pilot's (named after its protocol, or after the article the protocol names:
    `store.project_name`), and never one that held runs before the flow asked for an execution at
    gate 3. Runs after that request may be the flow's own.
    """
    if project == pilot_project:
        return (f"'{project}' is the pilot's project of this protocol: the agents' flow "
                "runs in a project of its own (ADR-027); name another project")
    row = db.one("SELECT id FROM project WHERE name = ?", (project,))
    if row is None:
        return None
    runs = db.one("SELECT COUNT(*) AS n FROM run WHERE project_id = ?", (row["id"],))["n"]
    if runs and "execution" not in flow.position(db, row["id"], home).ids:
        return (f"project '{project}' already holds {runs} run(s) that the flow did not make: the programmer "
                "would be served their test metrics; name a new project")
    return None


@flow_group.command("init")
@click.option("--project", required=True, help="Name of the project to create or complete.")
@click.option("--protocol-dir", required=True, type=click.Path(exists=True, file_okay=False))
@click.option("--data", "data_kind", default="real", show_default=True,
              type=click.Choice(["real", "synthetic"]))
def flow_init(project: str, protocol_dir: str, data_kind: str) -> None:
    """Create the project of an agents' experiment, with its protocol and dataset.

    Real data needs the signed protocol and the dataset already fetched. Running it again
    changes nothing. The pilot's project (named after the protocol) and a project that
    already holds runs are refused: the flow works in a project of its own.
    """
    db = _db()
    home = _home().resolve()
    try:
        inputs = _inputs(protocol_dir, home, data=data_kind)
        # The flow's project is opened at the phase of its protocol (study design).
        problem = (charter.outside_track(db, project, signing.PHASE["protocol"])
                   or _flow_project_problem(db, project, store.project_name(inputs.body), home))
        if problem:
            raise click.ClickException(problem)
        ids = agentrun.setup_project(db, project, inputs)
    except (agentrun.AgentRunError, ContractError) as error:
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
        project_id = _project(db, project)
        if reference is not None:
            _project(db, reference)      # a name no project has is refused, as for --project
        found = flow.measures(db, project_id, _home(), reference)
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
              type=click.Choice(["docker", "in-process"]),
              help="docker: the disposable container, whose limit (600 s) is for both seeds "
                   "together. in-process: the harness compared with itself, for this example "
                   "model only.")
def flow_try_job(protocol_dir: str, job_runner: str) -> None:
    """Run the example model through the job container, on synthetic data.

    No agent, no login, no approval and no record: it shows that the container gives the
    predictions the harness gives in this process. Needs the image built:
    docker build -t auditpapers-cpu:1 .
    With --job in-process the harness is compared with itself, which checks the harness only.
    """
    scratch = (_home() / "scratch-flow" / new_id("try")).resolve()
    inputs = _inputs(protocol_dir, _home(), data="synthetic", synthetic_rows=1200,
                     overrides={"lookback": 48, "horizon": 24, "seeds": [1, 2]})
    runner = agentrun.docker_runner(timeout_s=600) if job_runner == "docker" \
        else agentrun.in_process
    found = agentrun.job_trial(inputs, runner, scratch)
    click.echo(f"job through {job_runner}: ran={found['ran']} seeds={found['seeds']}")
    if found["error"]:
        raise click.ClickException(found["error"])
    click.echo(f"largest difference from the in-process harness: {found['largest_difference']}")
    if job_runner == "in-process":
        if not found["same"]:
            raise click.ClickException("the in-process harness did not repeat its own predictions")
        click.echo("the in-process harness compared with itself gave the same predictions: no job ran "
                   "elsewhere, so this checks the harness only")
        return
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
              type=click.Choice(["docker"]),
              help="Where an approved model runs: only the disposable container, on synthetic "
                   "data as on real data. A model an agent wrote never runs in the process that "
                   "holds the database (P-52); `flow try-job` keeps 'in-process' for the "
                   "project's own example model. The limit of docker_runner (3600 s) is for "
                   "all the seeds of an execution together. Build the job image again after the "
                   "harness changes: docker build -t auditpapers-cpu:1 .")
@click.option("--workspace", required=True, type=click.Path(exists=True, file_okay=False),
              help="The working copy the programmer writes in (made with 'session workspace').")
@click.option("--request", "request_text", required=True,
              help="What the experiment is asked to do, in one or two sentences.")
@click.option("--branch", default="exp/agents", show_default=True,
              help="The name the gates show for the code of this flow. A name only: no git branch is made, and "
                   "the code is pinned by the hash of the working copy's Python files.")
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
    called on the subscription logins. Nothing here approves anything. The pilot's project
    and a project that held runs before the flow's first execution are refused.
    """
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
        inputs = _inputs(protocol_dir, home, data=data_kind)
        problem = (charter.outside_track(db, project, signing.PHASE["protocol"])
                   or _flow_project_problem(db, project, store.project_name(inputs.body), home))
        if problem:
            raise click.ClickException(problem)
        setup = flow_workers.Setup(
            inputs=inputs, executor_name=job_runner,
            runner=agentrun.docker_runner(),
            reference_project=store.project_name(inputs.body),
            db=db, home=home, project=project, project_id=project_id,
            workspace=Path(workspace).resolve(), control=home / "control",
            request=request_text, branch=branch, providers=[ClaudeCodeProvider()],
            reviewer_providers=[CodexProvider()] if reviewer_cli == "codex" else None,
            run_ref=new_id("run"))
        thread = f"flow-{project_id}"

        # Asked only with --conductor, after a stall or a failed review.
        def ask_conductor(position, note, stalls):
            ctx = RunContext(db=db, run_id=setup.run_ref, project_id=project_id,
                             agent=flow_conductor.ROLE)
            return flow_conductor.choose(
                ctx, setup.providers, flow_conductor.situation(position, note, stalls))

        with flow_graph.sqlite_checkpointer(home) as checkpointer:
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
