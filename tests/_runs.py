"""A run row for tests that need one: the rows it hangs from are made once per project."""

from _util import tool

from auditpapers import store
from auditpapers.ids import utcnow


def _once(db, table, project, row):
    found = db.one(f"SELECT id FROM {table} WHERE project_id = ? AND name = ?", (project, row["name"]))
    return found["id"] if found else store.insert(db, table, {"project_id": project, **row}, tool())


def a_run(db, project, *, status="completed", **more) -> str:
    """One run of `project`, with whatever else is given (for instance `plan_key`)."""
    dataset = _once(db, "dataset", project, {"name": "Series", "kind": "synthetic", "sha256": "d" * 64,
                                             "license": "none", "origin": "tests", "split_json": {}})
    protocol = _once(db, "protocol", project, {"name": "p", "version": "1", "sha256": "9" * 64,
                                               "signed": False, "body_json": {}})
    experiment = _once(db, "experiment", project, {"name": "e", "protocol_id": protocol, "branch": None})
    model = _once(db, "model", project, {"name": "M", "role": "paper", "config_json": {}})
    return store.insert(db, "run", {
        "project_id": project, "experiment_id": experiment, "model_id": model, "dataset_id": dataset,
        "status": status, "seed": 1, "config_json": {}, "config_sha256": "f" * 64, "code_commit": None,
        "code_tree_sha256": "c" * 64, "code_dirty": 0, "env_json": {}, "executor": "local-cpu",
        "started_at": utcnow(), "finished_at": None if status == "running" else utcnow(), **more}, tool())
