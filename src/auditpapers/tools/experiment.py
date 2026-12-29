"""Tools of the experimental side: reading the project, and arithmetic done by tested code.

Seven tools, none of which changes evidence:

  flow_status       the phase of the experiment, whose move it is and what is blocked
  project_status    where the project stands and what waits for the owner
  store_get         one row, by id, of a table the role may read (never a lesson)
  store_list        rows of such a table, filtered by equality, at most 50
  approval_status   the approval requests of the project and their state
  metrics_compute   metrics of a run, recomputed from its prediction table
  stats_dm          Diebold-Mariano test between two runs, from their prediction tables

The model does no arithmetic: a number an agent reports comes from metrics_compute or
stats_dm, which read the stored predictions after checking their hash. The tools that
change state (asking for an approval) are in proposals.py; `register()` here returns the
registry with both sets.
"""

from __future__ import annotations

import json
import re

from .. import answers, flow, metrics, store
from ..hashing import sha256_file
from ..provenance import PermissionDenied, check_read
from ..stats.dm import diebold_mariano
from ..tables import read_table
from . import MAX_ROWS, Refusal, Registry, Session, Tool, proposals, trim

EVERY_ROLE = frozenset({"agent:planner", "agent:programmer", "agent:reviewer"})
# The reviewer reads no metric, no test and no request itself (metrics_compute, stats_dm,
# approval_status and flow_status are the authors'); project_status tells every role how many
# runs and requests there are and which wait.
AUTHORS = frozenset({"agent:planner", "agent:programmer"})

_ID = {"type": "string", "minLength": 1, "maxLength": 80}
_TABLE_NAME = re.compile(r"[a-z_]{1,40}")
_TABLE = {"type": "string", "pattern": f"^{_TABLE_NAME.pattern}$"}
_SCALAR = {"type": ["string", "number", "integer", "boolean"]}


# Tables a role may read through its own path and never through the generic read tools.
# A lesson reaches an agent only through lessons.applicable, once a human approved it: a
# proposed lesson waits for the owner, and a rejected one may be what the owner turned away.
_NOT_THROUGH_READ_TOOLS = frozenset({"lesson"})
# The subject of a request no session is told of: an idea of an article is the owner's to choose, and
# the reason he gives when he rejects one says what the idea was (`ideas.SUBJECT`). The tools that show approvals leave these requests out, and count them nowhere.
_NOT_TOLD = "idea"


def _read_rule(session: Session, arguments: dict) -> str | None:
    table = arguments.get("table")
    if not isinstance(table, str) or not _TABLE_NAME.fullmatch(table):
        # Not a name the schema accepts: the schema check refuses it. (A name that ends in a
        # line break passes the schema's `$`; the store's own check_read refuses it.)
        return None
    if table in _NOT_THROUGH_READ_TOOLS:
        return f"read:{table}"
    try:
        check_read(session.role, table)
    except PermissionDenied:
        return f"read:{table}"
    return None


def _project_status(session: Session, arguments: dict) -> dict:
    db, project_id = session.db, session.project_id
    project = db.one("SELECT name, status FROM project WHERE id = ?", (project_id,))
    runs = {row["status"]: row["n"] for row in db.query(
        "SELECT status, COUNT(*) AS n FROM run WHERE project_id = ? GROUP BY status",
        (project_id,))}
    # The requests on ideas are the owner's alone (_NOT_TOLD): they are not counted and not listed here.
    approvals = {row["state"]: row["n"] for row in db.query(
        "SELECT state, COUNT(*) AS n FROM approval WHERE project_id = ? AND subject_type <> ? GROUP BY state",
        (project_id, _NOT_TOLD))}
    waiting = db.query(
        "SELECT id, gate, action FROM approval WHERE project_id = ? AND state = 'waiting' AND subject_type <> ? "
        "ORDER BY id", (project_id, _NOT_TOLD))
    steps = []
    if waiting:
        steps.append("Work that needs one of the waiting approvals stays stopped until the "
                     "owner decides; do not look for another way to do it.")
    return answers.ok(
        f"Project {project['name']} is {project['status']}: {sum(runs.values())} run(s), "
        f"{len(waiting)} approval(s) waiting for the owner.",
        ids={"project": [project_id], "approval": [row["id"] for row in waiting]},
        next_steps=steps,
        data={"runs": runs, "approvals": approvals,
              "waiting": [{"id": row["id"], "gate": row["gate"], "action": row["action"]}
                          for row in waiting]})


def _flow_status(session: Session, arguments: dict) -> dict:
    found = flow.position(session.db, session.project_id, session.home)
    steps = []
    if found.next.startswith("human:"):
        steps.append("The next move is the owner's. Nothing an agent does replaces it.")
    if found.blocked:
        steps.append("The flow is blocked for the owner; do not look for a way around it.")
    summary = f"Phase {found.phase}; next move: {found.next}. {found.what}"
    if found.blocked:
        summary += f" Blocked: {found.blocked}."
    # flow.position names each id by its step: every step's id is an approval, in the order of the
    # flow, except the review's, which is the artifact of the review.
    ids = {"approval": [found.ids[step] for step in ("plan", "code", "execution", "conclusions")
                        if step in found.ids]}
    if "review" in found.ids:
        ids["artifact"] = [found.ids["review"]]
    return answers.ok(summary, ids=ids, next_steps=steps, data=found.to_dict())


def _store_get(session: Session, arguments: dict) -> dict:
    table, row_id = arguments["table"], arguments["id"]
    project = None if table == "project" else session.project_id
    if table == "project" and row_id != session.project_id:
        raise Refusal("That project is not the one this session works on.",
                      cause="a session reads one project", stop="Stop: do not ask again.")
    row = store.get(session.db, table, row_id, project_id=project, actor=session.role)
    if row is None:
        raise Refusal(f"No row {row_id} in {table} of this project.", cause="unknown id",
                      retry="List the table with store_list to find the id.",
                      stop="Stop after one more attempt.")
    return answers.ok(f"Read {table} {row_id}.", ids={table: [row_id]}, data={"row": trim(row)})


def _store_list(session: Session, arguments: dict) -> dict:
    table = arguments["table"]
    if table == "project":
        raise Refusal("Projects are not listed.", cause="a session reads one project",
                      retry="Use project_status, or store_get with this project's id.",
                      stop="Stop after one more attempt.")
    limit = min(int(arguments.get("limit", 20)), MAX_ROWS)
    try:
        rows = store.select(session.db, table, project_id=session.project_id,
                            actor=session.role, where=arguments.get("where"), order_by="id")
    except PermissionDenied:
        raise
    except Exception as error:
        # With a filter given, an unknown column is the caller's mistake, not a fault; with
        # none, the fault is the tool's, and Registry._run answers it as such.
        if not arguments.get("where"):
            raise
        raise Refusal(f"{table} could not be listed with that filter.",
                      cause=f"{type(error).__name__}: {error}"[:200],
                      retry="Filter only by columns the table has; read one row with "
                            "store_get to see them.",
                      stop="Stop after two failed filters.") from error
    shown = rows[:limit]
    text = f"{len(shown)} of {len(rows)} row(s) of {table}."
    data = {"rows": trim(shown), "total": len(rows)}
    ids = {table: [row["id"] for row in shown if row.get("id")]}
    if len(rows) > len(shown):
        return answers.warning(text + " The rest was left out.", ids=ids, data=data,
                               next_steps=["Narrow the filter to see the other rows."])
    return answers.ok(text, ids=ids, data=data)


def _approval_status(session: Session, arguments: dict) -> dict:
    # The state is asked of the database, before the list is cut: an older request in that state is
    # not hidden by newer ones in another. One row more than the limit says whether rows were left out.
    wanted = arguments.get("state")
    # One fixed statement for both cases: with no state asked, the first condition holds for every row.
    # The parameter is compared with a text, not with NULL: PostgreSQL cannot tell the type of a
    # parameter that is only asked whether it is null.
    rows = session.db.query(
        "SELECT id, gate, action, subject_type, subject_id, state, state_reason, requested_by, "
        "decided_by, decided_at FROM approval WHERE project_id = ? AND subject_type <> ? "
        "AND (? = '' OR state = ?) ORDER BY id DESC LIMIT ?",
        (session.project_id, _NOT_TOLD, wanted or "", wanted or "", MAX_ROWS + 1))
    cut, rows = len(rows) > MAX_ROWS, rows[:MAX_ROWS]
    steps = []
    if any(row["state"] == "waiting" for row in rows):
        steps.append("A waiting request is decided by the owner alone; nothing an agent "
                     "does approves it.")
    ids, data = {"approval": [row["id"] for row in rows]}, {"approvals": trim(rows)}
    if cut:
        return answers.warning(f"{len(rows)} approval request(s), the newest. The rest was left out.", ids=ids,
                               data=data, next_steps=[*steps, "Ask for one state to see older requests."])
    return answers.ok(f"{len(rows)} approval request(s).", ids=ids, next_steps=steps, data=data)


def _predictions(session: Session, run_id: str):
    """The prediction table of a completed run of this project, after checking its hash."""
    run = session.db.one(
        "SELECT id, status, config_json, dataset_id FROM run WHERE id = ? AND project_id = ?",
        (run_id, session.project_id))
    if run is None:
        raise Refusal(f"No run {run_id} in this project.", cause="unknown run id",
                      retry="Take the id from a tool answer; do not write it from memory.",
                      stop="Stop after one more attempt.")
    if run["status"] != "completed":
        raise Refusal(f"Run {run_id} is {run['status']}, not completed.",
                      cause="only a completed run has predictions to compute from",
                      stop="Stop: wait for the run or report its state.")
    artifact = session.db.one(
        "SELECT id, uri, sha256, stale FROM artifact WHERE run_id = ? AND project_id = ? "
        "AND kind = 'predictions' ORDER BY id DESC LIMIT 1", (run_id, session.project_id))
    if artifact is None:
        raise Refusal(f"Run {run_id} has no prediction table.", cause="no predictions artifact",
                      stop="Stop: leave the run for the owner.")
    if artifact["stale"]:
        raise Refusal(f"The predictions of run {run_id} are marked stale.",
                      cause="what they were computed from has changed",
                      stop="Stop: the run has to be redone, and that needs an approval.")
    path = session.home / artifact["uri"]
    if not path.is_file() or sha256_file(path) != artifact["sha256"]:
        raise Refusal(f"The prediction table of run {run_id} is missing or was changed.",
                      cause="the file does not match the hash recorded for it",
                      stop="Stop: this is an integrity problem for the owner.")
    return read_table(path), artifact["id"], {**json.loads(run["config_json"]), "dataset_id": run["dataset_id"]}


def _recorded_horizon(config: dict):
    """The horizon a run recorded: at the top of its configuration, or in the job of a run trained elsewhere."""
    if config.get("horizon"):
        return config["horizon"]
    job = config.get("job") if isinstance(config.get("job"), dict) else {}
    cell = job.get("cell") if isinstance(job.get("cell"), dict) else {}
    return cell.get("horizon") or job.get("horizon")


def _metrics_compute(session: Session, arguments: dict) -> dict:
    run_id = arguments["run_id"]
    names = tuple(dict.fromkeys(arguments.get("metrics") or ("mse", "mae")))
    frame, artifact_id, _ = _predictions(session, run_id)
    computed = metrics.from_predictions(frame, names=names)
    shown = ", ".join(f"{name} = {computed[name]['value']:.6g}" for name in names)
    return answers.ok(
        f"Run {run_id}: {shown}, from {len(frame)} predictions.",
        ids={"run": [run_id], "artifact": [artifact_id]},
        next_steps=["Quote these values as given; do not round or recompute them yourself."],
        data={"metrics": computed})


def _stats_dm(session: Session, arguments: dict) -> dict:
    run_a, run_b = arguments["run_a"], arguments["run_b"]
    loss = arguments.get("loss", "squared_error")
    if run_a == run_b:
        raise Refusal("The two runs are the same run.", cause="nothing to compare",
                      retry="Name two different runs.", stop="Stop after one more attempt.")
    frame_a, artifact_a, config_a = _predictions(session, run_a)
    frame_b, artifact_b, config_b = _predictions(session, run_b)
    # The horizon is the one each run recorded, never the agent's own number: it sets the
    # variance of the test. The pair is of one dataset: equal origins do not make it so.
    horizon, other = _recorded_horizon(config_a), _recorded_horizon(config_b)
    if not horizon or horizon != other:
        raise Refusal("The two runs do not share a forecast horizon.",
                      cause=f"recorded horizons {horizon} and {other}",
                      stop="Stop: the comparison is not defined; report it.")
    if arguments.get("horizon") and arguments["horizon"] != horizon:
        raise Refusal("The horizon given is not the one the runs were made with.",
                      cause=f"horizon {arguments['horizon']} was given; the runs recorded {horizon}",
                      retry="Leave the horizon out: it is read from the runs.",
                      stop="Stop after one more attempt.")
    if config_a.get("dataset_id") != config_b.get("dataset_id"):
        raise Refusal("The two runs are of two datasets: they are not a pair.",
                      cause="a paired test compares two forecasts of the same series",
                      stop="Stop: the comparison is not defined; report it.")
    losses_a = metrics.origin_losses(frame_a, loss)
    losses_b = metrics.origin_losses(frame_b, loss)
    if not losses_a.index.equals(losses_b.index):
        raise Refusal("The two runs were not evaluated on the same forecast origins.",
                      cause=f"{len(losses_a)} and {len(losses_b)} origins, or different ones",
                      stop="Stop: a paired test needs the same windows; report it.")
    try:
        result = diebold_mariano(losses_a.to_numpy(), losses_b.to_numpy(), h=int(horizon),
                                 alternative=arguments.get("alternative", "two-sided"))
    except ValueError as error:
        raise Refusal("The test could not be computed.", cause=str(error),
                      stop="Stop: report why the test does not apply.") from error
    return answers.ok(
        f"Diebold-Mariano, {run_a} against {run_b} ({loss}, h = {horizon}): "
        f"statistic {result.statistic:.4g}, p = {result.p_value:.4g}, {result.n} origins.",
        ids={"run": [run_a, run_b], "artifact": [artifact_a, artifact_b]},
        next_steps=["Report the statistic, the p-value and the number of origins together.",
                    "A test not named in the signed protocol is exploratory: say so."],
        data={"test": result.to_dict(), "loss": loss})


def register(registry: Registry | None = None) -> Registry:
    registry = registry or Registry()
    registry.add(Tool(
        "flow_status",
        "The phase of this project's experiment (plan, code, review, execution, conclusions, "
        "done; study for the project of a study), whose move is next, what is waiting and what is blocked. Read from the "
        "records. A session that starts with no memory of earlier ones calls this after project_status.",
        {"type": "object", "additionalProperties": False}, AUTHORS, _flow_status))
    registry.add(Tool(
        "project_status",
        "Where this project stands: runs by status, approval requests by state, and what is "
        "waiting for the owner. Call it first in a new session.",
        {"type": "object", "additionalProperties": False}, EVERY_ROLE, _project_status))
    registry.add(Tool(
        "store_get",
        "Read one row by id from a table your role may read. A long text in the row is cut, "
        "and the cut says so.",
        {"type": "object", "additionalProperties": False, "required": ["table", "id"],
         "properties": {"table": _TABLE, "id": _ID}},
        EVERY_ROLE, _store_get, guard=_read_rule))
    registry.add(Tool(
        "store_list",
        f"List rows of a table your role may read, in this project only. Filter with "
        f"'where' (column equals value). At most {MAX_ROWS} rows come back.",
        {"type": "object", "additionalProperties": False, "required": ["table"],
         "properties": {"table": _TABLE,
                        "where": {"type": "object", "maxProperties": 5,
                                  "propertyNames": {"pattern": "^[a-z_]{1,40}$"},
                                  "additionalProperties": _SCALAR},
                        "limit": {"type": "integer", "minimum": 1, "maximum": MAX_ROWS}}},
        EVERY_ROLE, _store_list, guard=_read_rule))
    registry.add(Tool(
        "approval_status",
        "The approval requests of this project and their state. Only the owner decides a "
        "request; this tool reads, it does not ask and does not approve.",
        {"type": "object", "additionalProperties": False,
         "properties": {"state": {"enum": ["waiting", "approved", "rejected", "executing",
                                           "completed", "failed", "cancelled"]}}},
        AUTHORS, _approval_status))
    registry.add(Tool(
        "metrics_compute",
        "Recompute metrics of a completed run from its stored prediction table, with the "
        "project's tested formulas. Use this for every number you report.",
        {"type": "object", "additionalProperties": False, "required": ["run_id"],
         "properties": {"run_id": _ID,
                        "metrics": {"type": "array", "minItems": 1, "uniqueItems": True,
                                    "items": {"enum": ["mse", "mae", "rmse", "smape"]}}}},
        AUTHORS, _metrics_compute))
    registry.add(Tool(
        "stats_dm",
        "Diebold-Mariano test of equal predictive accuracy between two completed runs "
        "evaluated on the same forecast origins. Returns statistic, p-value and details. "
        "The horizon is read from the two runs; a horizon given is only checked against it, "
        "and a different one is refused.",
        {"type": "object", "additionalProperties": False, "required": ["run_a", "run_b"],
         "properties": {"run_a": _ID, "run_b": _ID,
                        "loss": {"enum": ["squared_error", "absolute_error"]},
                        "alternative": {"enum": ["two-sided", "less", "greater"]},
                        "horizon": {"type": "integer", "minimum": 1}}},
        AUTHORS, _stats_dm))
    return proposals.register(registry)
