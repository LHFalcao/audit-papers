"""The pilot: one small, complete, traceable experiment, without agents.

Baseline and paper model on the pre-registered subset. Predictions are saved,
metrics are recomputed from the saved tables, every claim is linked to its
evidence, the leakage detector runs on the pipeline and a one-page report is
written.

Two results are kept apart:
  system   did the pipeline execute, preserve evidence and keep the chain intact?
  science  reproduced / partial / not reproduced / inconclusive
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import audit, contracts, leakage, lineage, localrun, metrics, report, store
from . import protocol as protocol_mod
from .codestate import code_state, environment
from .data import fetch
from .data.ett import ETT_COLUMNS, load_ett
from .data.synthetic import make_series
from .data.windows import prepare, proportional_split
from .db import Database
from .hashing import sha256_bytes, sha256_file
from .ids import new_id, utcnow
from .models.dlinear import DLinear
from .models.naive import repeat_last, seasonal_naive
from .provenance import Provenance
from .stats.contract import Design, Unit
from .stats.contract import run as run_stat

ACTOR = "tool:pilot"
_ALLOWED_OVERRIDES = {"lookback", "horizon", "max_epochs", "seeds"}
COMPONENT = "trend decomposition"   # what names the paper's model; the Linear ablation removes it
SEASON = 24   # hourly data: one day
# The factor DLinear.fit multiplies the learning rate by after each epoch, by the name a protocol gives
# its schedule (training.lr_schedule.kind). A schedule not named here is one the pilot cannot train with.
LR_DECAY_BY_SCHEDULE = {"halve_each_epoch": 0.5}


class PilotError(RuntimeError):
    """The pilot cannot run or cannot be trusted as configured."""


@dataclass
class PilotOutcome:
    """What one pilot run did: the rows it wrote, its numbers against the targets, and its two results.

    ``runs`` holds one entry per model and seed run (the extra runs carry ``exploratory`` true);
    ``targets`` one entry per registered target, with the mean obtained and whether it is within the
    tolerance; ``claims`` the ids of the claims written. ``deviations`` lists every way the run departs
    from the signed protocol. The two results are kept apart: ``system_ok`` with ``system_notes`` says
    whether the pipeline kept its evidence and chain intact, ``classification`` what it found about the
    paper. ``extras`` is the summary of the extra runs, or None when none were asked for.
    """

    pipeline_id: str
    project_id: str
    experiment_id: str
    data_kind: str
    protocol_sha256: str
    protocol_signed: bool
    dataset_sha256: str
    code: dict
    runs: list[dict] = field(default_factory=list)
    targets: list[dict] = field(default_factory=list)
    claims: list[str] = field(default_factory=list)
    leak: dict = field(default_factory=dict)
    leak_variant: str | None = None
    analysis: dict | None = None
    deviations: list[str] = field(default_factory=list)
    classification: str = "inconclusive"
    system_ok: bool = False
    system_notes: list[str] = field(default_factory=list)
    report_path: str | None = None
    extras: dict | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _classification(outcome: PilotOutcome, leakage_passed: bool) -> str:
    central = [t for t in outcome.targets if t["central"]]
    repeat = [t for t in outcome.targets if t["model"] == "Repeat"]
    if not outcome.system_ok or not leakage_passed or outcome.deviations or not central or not repeat:
        return "inconclusive"
    # run_pilot also records a Repeat outside its tolerance as a deviation, so on a pilot the
    # line above returns first; the rule stays here so that it holds for any outcome.
    if not all(t["within"] for t in repeat):
        return "inconclusive"
    if all(t["within"] for t in central):
        return "reproduced"
    if any(t["within"] for t in central):
        return "partial"
    return "not reproduced"


def _runs_as_written(body: dict) -> None:
    """Refuse, before any run, a protocol the pilot does not run as it is written.

    The pilot runs DLinear against the one baseline Repeat and nothing else: the contract of a
    protocol lets the model, a target, a baseline and a comparison name any model, and lets a
    target read a metric the protocol does not compute. A protocol that does would either have
    every run made and recorded before failing with no claim, no analysis and no report, or be
    run as something else under its hash. It trains with the schedules of
    ``LR_DECAY_BY_SCHEDULE`` and always shuffles the training batches: the contract accepts any
    schedule and either order, and a protocol that registers another would be trained otherwise
    than it says and recorded under its hash.

    ``body`` has been validated by `protocol.load`: the contract requires the fields read here.
    """
    if body["model"]["name"] != "DLinear":
        raise PilotError(f"the pilot trains DLinear; the protocol registers the model {body['model']['name']!r}")
    models = sorted({target["model"] for target in body["targets"]} - {"DLinear", "Repeat"})
    if models:
        raise PilotError(f"the pilot runs DLinear and Repeat only; the protocol has a target of {', '.join(models)}")
    unlisted = sorted({target["metric"] for target in body["targets"]} - set(body["metrics"]))
    if unlisted:
        raise PilotError(f"a target names {', '.join(unlisted)}, which the protocol's metrics do not list")
    baselines = [item["name"] for item in body["baselines"]]
    if baselines[0] != "Repeat":
        raise PilotError(f"the pilot's baseline is Repeat; the protocol registers {baselines[0]!r}")
    if len(baselines) > 1:
        raise PilotError(f"the pilot runs one baseline, Repeat; the protocol registers {len(baselines)}: "
                         f"{', '.join(map(str, baselines))}")
    comparison = body["confirmatory_analysis"]["comparison"]
    if list(comparison) != ["DLinear", "Repeat"]:
        raise PilotError(f"the pilot compares DLinear with Repeat; the protocol registers {list(comparison)}")
    schedule = body["training"]["lr_schedule"].get("kind")
    if schedule not in LR_DECAY_BY_SCHEDULE:
        raise PilotError(f"the pilot trains with the learning-rate schedule {', '.join(sorted(LR_DECAY_BY_SCHEDULE))}; "
                         f"the protocol registers {schedule!r}")
    if body["training"]["shuffle_train"] is not True:
        raise PilotError("the pilot shuffles the training batches every epoch; the protocol's shuffle_train is "
                         f"{body['training']['shuffle_train']}")


def _read_from_folder(protocol_dir: Path, read, *args):
    """What ``read(*args)`` returns from the protocol folder, or `PilotError` when it cannot be read.

    A missing file, a body outside its contract, a syntax error and a damaged lock all reach here
    as OSError or ValueError; nothing else is turned into a refusal.
    """
    try:
        return read(*args)
    except (OSError, ValueError) as error:
        raise PilotError(f"the protocol folder {protocol_dir} cannot be read: {error}") from error


def run_pilot(
    db: Database,
    protocol_dir: str | Path,
    home: str | Path,
    *,
    data: str = "real",
    leak: str | None = None,
    synthetic_rows: int = 2400,
    overrides: dict | None = None,
    extras: bool = False,
    repo_root: str | Path | None = None,
    log=None,
) -> PilotOutcome:
    """Run the protocol in ``protocol_dir`` once, record every step, and return what it did.

    The phases run in this order: refuse a protocol the pilot does not run as written; load the data
    (the pinned dataset from the bronze layer, or a synthetic series); register the project, dataset,
    protocol, experiment and models; run the leakage checks on the pipeline; run Repeat and DLinear for
    every seed; run the extra models; set each target against its mean; write the claims with their
    evidence; run the confirmatory test; decide the two results (system, then science); and write the
    report as an artifact that depends on every claim.

    ``data`` is "real" or "synthetic"; real data needs a signed protocol and human-verified targets.
    ``leak`` plants a named temporal leak in the preparation, to see the detector fire. ``overrides``
    changes lookback, horizon, max_epochs or seeds, on synthetic data only, and is recorded as a
    deviation. ``extras`` adds the runs outside the protocol (the Linear ablation, and SeasonalNaive
    when the lookback holds a season); they are exploratory and are never the evidence of a claim.
    ``repo_root`` is the source tree whose commit and clean state are recorded (the package's own
    tree when None). ``log`` is called with one line after each run.
    """
    log = log or (lambda message: None)
    home = Path(home)
    protocol_dir = Path(protocol_dir)
    proto = _read_from_folder(protocol_dir, protocol_mod.load, protocol_dir)
    body = proto.body
    _runs_as_written(body)
    paper = _read_from_folder(protocol_dir, contracts.load_yaml, protocol_dir / body["paper"], "paper_manifest")
    manifest = _read_from_folder(protocol_dir, contracts.load_yaml, protocol_dir / body["dataset"],
                                 "dataset_manifest")
    channels = list(body["task"]["features"])
    overrides = dict(overrides or {})
    unknown = set(overrides) - _ALLOWED_OVERRIDES
    if unknown:
        raise PilotError(f"unknown overrides: {sorted(unknown)}")
    deviations: list[str] = []

    # -- data ---------------------------------------------------------------
    if data == "real":
        if overrides:
            raise PilotError("overrides are not accepted on real data: change the protocol and sign it again")
        if not proto.signed:
            raise PilotError(
                "the protocol is not signed. Review protocols/<id>/protocol.yaml and run "
                "`auditpapers protocol sign` before running on real data."
            )
        if not paper["human_verified"]:
            raise PilotError(
                "the published target values have not been confirmed by a human. Check them against "
                "the pinned PDF and set human_verified: true in the paper manifest before running on real data."
            )
        if channels != ETT_COLUMNS:
            # The names label the predictions and the loader gives the values: they must be the same list.
            raise PilotError(
                f"the features of the protocol are not the columns the loader of the dataset returns, in "
                f"its order: {channels} is written, {ETT_COLUMNS} is read"
            )
        path = fetch.locate(home, manifest)
        if path is None:
            raise PilotError("dataset not found in the bronze layer: run `auditpapers data fetch` first")
        _, values = load_ett(path)
        if len(values) != manifest["shape"]["rows"]:
            raise PilotError(f"dataset has {len(values)} rows, manifest says {manifest['shape']['rows']}")
        split = proto.split
        dataset_sha = manifest["sha256"]
        dataset_row = {"name": manifest["name"], "kind": "real", "license": manifest["license"],
                       "origin": manifest["origin"]["url"], "split_json": split.to_dict()}
    elif data == "synthetic":
        values = make_series(synthetic_rows, len(channels), seed=0)
        split = proportional_split(len(values))
        dataset_sha = sha256_bytes(np.ascontiguousarray(values).tobytes())
        dataset_row = {"name": f"synthetic-{synthetic_rows}", "kind": "synthetic", "license": "generated",
                       "origin": f"auditpapers.data.synthetic.make_series(n_rows={synthetic_rows}, seed=0)",
                       "split_json": split.to_dict()}
        deviations.append("synthetic data: exercises the system and says nothing about the paper")
    else:
        raise PilotError("data must be 'real' or 'synthetic'")

    training = dict(body["training"])
    lookback = int(overrides.get("lookback", proto.lookback))
    horizon = int(overrides.get("horizon", proto.horizon))
    training["max_epochs"] = int(overrides.get("max_epochs", training["max_epochs"]))
    seeds = [int(s) for s in overrides.get("seeds", body["seeds"])]
    kernel = int(body["model"].get("moving_average_kernel", 25))
    if kernel < 1 or kernel % 2 == 0:
        raise PilotError(f"model.moving_average_kernel is {kernel}: the moving average needs a positive odd "
                         "width. Nothing is run.")
    if overrides:
        deviations.append(f"parameters changed from the protocol: {json.dumps(overrides, sort_keys=True)}")
    if not proto.signed:
        deviations.append("protocol not signed")
    if leak:
        deviations.append(f"temporal leak planted on purpose: {leak}")

    # -- registration -------------------------------------------------------
    pipeline_id = new_id("pip")
    prov = Provenance(ACTOR, f"protocol:{proto.sha256}", run_ref=pipeline_id)
    code = code_state(repo_root)
    env = environment()
    with db.tx():
        project_id = store.ensure_project(db, store.project_name(body), prov)
        dataset_id = store.get_or_create(db, "dataset", {"project_id": project_id, "sha256": dataset_sha}, dataset_row, prov)
        protocol_id = store.get_or_create(
            db, "protocol", {"project_id": project_id, "sha256": proto.sha256},
            {"name": body["id"], "version": body["version"], "signed": proto.signed, "body_json": body}, prov,
        )
        experiment_id = store.insert(
            db, "experiment",
            {"project_id": project_id, "name": f"pilot-{data}{'-leak-' + leak if leak else ''}",
             "protocol_id": protocol_id, "protocol_signed": proto.signed, "branch": None}, prov,
        )
        model_ids = {
            "DLinear": store.get_or_create(db, "model", {"project_id": project_id, "name": "DLinear"},
                                      {"role": "paper", "config_json": body["model"]}, prov),
            "Repeat": store.get_or_create(db, "model", {"project_id": project_id, "name": "Repeat"},
                                     {"role": "baseline", "config_json": body["baselines"][0]}, prov),
        }
    # `outcome.deviations` is the same list as the local `deviations`: the deviation appended below when
    # Repeat misses its tolerance reaches the outcome, the classification and the report through it.
    outcome = PilotOutcome(pipeline_id, project_id, experiment_id, data, proto.sha256, proto.signed,
                           dataset_sha, code, leak_variant=leak, deviations=deviations)

    # -- leakage: pipeline-level checks before anything is trained ----------
    def prepare_fn(array: np.ndarray):
        return prepare(array, split, lookback, horizon, leak=leak)

    prepared = prepare_fn(values)
    leak_report = leakage.run_all(values, prepare_fn, split, channels)
    test_origins = prepared.origins("test")
    if len(test_origins) == 0:
        raise PilotError("the test range holds no complete window for this lookback and horizon")
    x_test, y_test = prepared.inputs(test_origins), prepared.targets(test_origins)
    frames: dict[str, object] = {}

    setting = localrun.Setting(
        home=home, actor=ACTOR, source=f"protocol:{proto.sha256}", project_id=project_id,
        experiment_id=experiment_id, dataset_id=dataset_id, dataset_sha256=dataset_sha,
        protocol_sha256=proto.sha256, code=code, env=env, values=values, split=split, prepared=prepared,
        test_origins=test_origins, y_test=y_test, channels=channels, lookback=lookback, horizon=horizon,
        metric_names=tuple(body["metrics"]), metric_scale=body.get("metric_scale", localrun.SCALE),
        leak_variant=leak, error=PilotError)

    def execute(model_name: str, seed: int, predict, *, run_kernel: int | None = None, trained: bool = False,
                exploratory: bool = False) -> dict:
        config = {"model": model_name, "seed": seed, "lookback": lookback, "horizon": horizon,
                  "kernel": run_kernel, "training": training if trained else None,
                  "data_kind": data, "leak_variant": leak, "overrides": overrides}
        # One run, recorded the way every local run is: `localrun.execute`.
        made = localrun.execute(db, setting, model_name=model_name, model_id=model_ids[model_name], seed=seed,
                                config=config, predict=predict)
        leak_report.add("predictions", made.pop("leak_findings"))
        frames[made["run_id"]] = made.pop("frame")
        info = {**made, "exploratory": exploratory}
        outcome.runs.append(info)
        log(f"{model_name} seed={seed}: " + ", ".join(f"{k}={v:.4f}" for k, v in info["metrics"].items()))
        return info

    # -- runs ---------------------------------------------------------------
    def trainer(seed: int, run_kernel: int):
        def train_and_predict():
            model = DLinear(lookback, horizon, kernel=run_kernel, seed=seed)
            history = model.fit(
                prepared, max_epochs=training["max_epochs"], batch_size=training["batch_size"],
                learning_rate=training["learning_rate"], patience=training["early_stopping_patience"],
                seed=seed, lr_decay=LR_DECAY_BY_SCHEDULE[training["lr_schedule"]["kind"]],
                drop_last=training["drop_last_train"],
            )
            return model.predict(x_test), history.summary()
        return train_and_predict

    execute("Repeat", 0, lambda: (repeat_last(x_test, horizon), None))
    for seed in seeds:
        execute("DLinear", seed, trainer(seed, kernel), run_kernel=kernel, trained=True)

    # -- extra runs outside the protocol: always exploratory, never the evidence of a claim.
    # The mechanism claim of ADR-038 is judged against the ablation and depends on it. ------
    if extras:
        # `execute` reads `model_ids` when it is called, so the extra models added here can be run by it.
        with db.tx():
            if lookback >= SEASON:
                model_ids["SeasonalNaive"] = store.get_or_create(
                    db, "model", {"project_id": project_id, "name": "SeasonalNaive"},
                    {"role": "baseline", "config_json": {"name": "SeasonalNaive", "period": SEASON}}, prov)
            model_ids["Linear"] = store.get_or_create(
                db, "model", {"project_id": project_id, "name": "Linear"},
                {"role": "ablation", "config_json": {"name": "Linear", "ablates": COMPONENT,
                                                     "moving_average_kernel": 1}}, prov)
        if "SeasonalNaive" in model_ids:
            execute("SeasonalNaive", 0, lambda: (seasonal_naive(x_test, horizon, SEASON), None), exploratory=True)
        for seed in seeds:
            # Width 1 makes the trend the input up to rounding, so the seasonal branch sees only
            # rounding residue: in effect one linear map, with both branches still trained.
            execute("Linear", seed, trainer(seed, 1), run_kernel=1, trained=True, exploratory=True)
        extra = [r for r in outcome.runs if r["exploratory"]]
        summary = {}
        for name in sorted({r["model"] for r in extra} | {"DLinear"}):
            group = [r for r in outcome.runs if r["model"] == name]
            summary[name] = {metric: {"mean": float(np.mean([r["metrics"][metric] for r in group])),
                                      "std": float(np.std([r["metrics"][metric] for r in group])),
                                      "n_runs": len(group)} for metric in body["metrics"]}
        store.insert(db, "analysis", {
            "project_id": project_id, "experiment_id": experiment_id, "kind": "exploratory",
            "test": "ablation_and_extra_baseline",
            "design_json": {"models": sorted(summary), "seeds": seeds, "run_ids": [r["run_id"] for r in extra]},
            "result_json": summary, "protocol_sha256": proto.sha256,
            "deviation": "runs outside the pre-registered protocol (ablation without decomposition, seasonal-naive baseline)",
        }, prov)
        # Set before the claims are written: the mechanism claim reads the ablation's mean from here.
        outcome.extras = summary

    outcome.leak = leak_report.to_dict()
    if not leak_report.passed:
        store.insert(db, "observation", {
            "project_id": project_id, "observed_at": utcnow(),
            "text": "temporal-leakage detector fired: " + "; ".join(f.message for f in leak_report.findings),
        }, prov)

    # -- targets, claims, evidence -----------------------------------------
    by_model: dict[str, list[dict]] = {}
    for item in outcome.runs:
        if not item["exploratory"]:
            by_model.setdefault(item["model"], []).append(item)
    for target in body["targets"]:
        runs = by_model.get(target["model"], [])
        values_ = [r["metrics"][target["metric"]] for r in runs]
        obtained = float(np.mean(values_))
        entry = {
            "cell_id": target["cell_id"], "model": target["model"], "metric": target["metric"],
            "published": target["published"], "tolerance": target["tolerance"], "central": target["central"],
            # Population standard deviation (ddof=0), as in the exploratory summary above; the report says so.
            "obtained": obtained, "std": float(np.std(values_)) if len(values_) > 1 else 0.0,
            "min": float(np.min(values_)), "max": float(np.max(values_)), "n_runs": len(values_),
            "comparable": data == "real",
            "within": data == "real" and metrics.within_tolerance(obtained, target["published"], target["tolerance"]),
            "metric_ids": [r["metric_ids"][target["metric"]] for r in runs], "claim_id": None,
            "mechanism_claim_id": None,
        }
        outcome.targets.append(entry)

    baseline_failed = data == "real" and any(t["model"] == "Repeat" and not t["within"] for t in outcome.targets)
    if baseline_failed:
        deviations.append("Repeat missed its registered tolerance; DLinear targets cannot be interpreted")
        for entry in outcome.targets:
            if entry["model"] == "DLinear":
                entry["comparable"] = False

    def write_claim(kind: str, cell_id: str, text: str, metric_ids: list[str],
                    also_depends_on: tuple | list = ()) -> str:
        """One claim with its evidence. `also_depends_on`: metrics it is judged against, not evidence."""
        claim_id = store.insert(db, "claim", {"project_id": project_id, "experiment_id": experiment_id,
                                              "kind": kind, "cell_id": cell_id, "text": text}, prov)
        for metric_id in metric_ids:
            store.insert(db, "claim_evidence", {"project_id": project_id, "claim_id": claim_id,
                                                "metric_id": metric_id, "relation": "supports"}, prov)
        for metric_id in [*metric_ids, *also_depends_on]:
            store.insert(db, "dependency", {
                "project_id": project_id, "dependent_type": "claim", "dependent_id": claim_id,
                "depends_on_type": "metric", "depends_on_id": metric_id}, prov)
        outcome.claims.append(claim_id)
        return claim_id

    if leak_report.passed:
        with db.tx():
            for entry in outcome.targets:
                text = (
                    f"{entry['model']}: {entry['metric'].upper()} = {entry['obtained']:.4f} "
                    f"(mean of {entry['n_runs']} run(s), std {entry['std']:.4f}) "
                    f"on {dataset_row['name']}, horizon {horizon}, lookback {lookback}. "
                )
                if entry["comparable"]:
                    where = "within" if entry["within"] else "outside"
                    text += (
                        f"Published: {entry['published']}. Tolerance: "
                        f"{metrics.describe_tolerance(entry['published'], entry['tolerance'])}. "
                        f"Result {where} the tolerance."
                    )
                elif baseline_failed:
                    text += "Repeat missed its registered tolerance; this target cannot be interpreted."
                else:
                    text += "Synthetic data: the number is not comparable to the published value."
                # ADR-038: two claims per cell, each naming the cell. The reproduction claim is judged
                # against the tolerance; the mechanism claim, written for the paper's model, against
                # the ablation.
                entry["claim_id"] = write_claim("reproduction", entry["cell_id"], text, entry["metric_ids"])
                if entry["model"] == "DLinear":
                    ablated = [r for r in outcome.runs if r["model"] == "Linear"]
                    text = (
                        f"DLinear: the {COMPONENT} explains the {entry['metric'].upper()} of "
                        f"{entry['obtained']:.4f} (mean of {entry['n_runs']} run(s)) on {dataset_row['name']}, "
                        f"horizon {horizon}, lookback {lookback}. "
                    )
                    if ablated:
                        without = outcome.extras["Linear"][entry["metric"]]
                        text += f"Without it (Linear): {without['mean']:.4f} (mean of {without['n_runs']} run(s))."
                    else:
                        text += "No ablation was run."
                    if baseline_failed:
                        text += " Repeat missed its registered tolerance; this target cannot be interpreted."
                    elif not entry["comparable"]:
                        text += " Synthetic data: the number is not comparable to the published value."
                    entry["mechanism_claim_id"] = write_claim(
                        "mechanism", entry["cell_id"], text, entry["metric_ids"],
                        also_depends_on=[r["metric_ids"][entry["metric"]] for r in ablated])

    # -- statistical analysis ----------------------------------------------
    plan = body["confirmatory_analysis"]
    reference_seed = plan.get("seed", seeds[0])
    dl = next((r for r in outcome.runs if r["model"] == "DLinear" and r["seed"] == reference_seed), None)
    dl = dl or next(r for r in outcome.runs if r["model"] == "DLinear")
    rp = next(r for r in outcome.runs if r["model"] == "Repeat")
    loss_a = metrics.origin_losses(frames[dl["run_id"]], plan["loss"])
    loss_b = metrics.origin_losses(frames[rp["run_id"]], plan["loss"])
    if not loss_a.index.equals(loss_b.index):
        raise PilotError("forecast origins of the two models differ; the comparison is not paired")
    design = Design(
        models=("DLinear", "Repeat"),
        units=tuple(Unit(str(t), dataset_row["name"], "forecast_origin") for t in loss_a.index),
        paired=True, horizon=horizon,
    )
    try:
        stat = run_stat(design, {"DLinear": loss_a.to_numpy(), "Repeat": loss_b.to_numpy()}, alpha=plan["alpha"])
        stat["seed"] = dl["seed"]
    except (ValueError, ArithmeticError) as error:
        stat = {"test": plan["test"], "error": str(error), "design": design.to_dict()}
    analysis_deviations = list(deviations)
    if dl["seed"] != reference_seed:
        analysis_deviations.append(f"reference seed {reference_seed} not among the seeds run")
    if not leak_report.passed:
        analysis_deviations.append("leakage detected in the pipeline")
    confirmatory = not analysis_deviations and "error" not in stat
    deviation = None if confirmatory else ("; ".join(analysis_deviations) or stat.get("error", "unspecified"))
    store.insert(db, "analysis", {
        "project_id": project_id, "experiment_id": experiment_id,
        "kind": "confirmatory" if confirmatory else "exploratory",
        "test": plan["test"], "design_json": design.to_dict(), "result_json": stat,
        "protocol_sha256": proto.sha256,
        "deviation": deviation,
    }, prov)
    outcome.analysis = {**stat, "kind": "confirmatory" if confirmatory else "exploratory", "deviation": deviation}

    # -- the two results ----------------------------------------------------
    # A failure means the system cannot be trusted; a warning is reported and leaves it accepted.
    failures = []
    for claim_id in outcome.claims:
        problems = lineage.verify(db, claim_id, project_id=project_id, home=home)
        failures += [f"lineage of {claim_id}: {p}" for p in problems]
    chain_ok, broken = audit.verify(db)
    if not chain_ok:
        failures.append(f"audit log chain broken at entry {broken}")
    if leak and leak_report.passed:
        failures.append(f"the planted leak '{leak}' was NOT detected")
    warnings = []
    if code["dirty"]:
        warnings.append("no clean commit: results are tied to the source-tree hash only")
    outcome.system_notes = failures + warnings
    outcome.system_ok = not failures

    outcome.classification = _classification(outcome, leak_report.passed)

    # -- report -------------------------------------------------------------
    text = report.pilot_report(outcome, body, dataset_row["name"], lookback, horizon)
    report_path = home / "reports" / f"{pipeline_id}.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(text, encoding="utf-8")
    with db.tx():
        report_id = store.insert(db, "artifact", {
            "project_id": project_id, "run_id": None, "kind": "report",
            "uri": report_path.relative_to(home).as_posix(), "sha256": sha256_file(report_path),
            "format": "markdown", "bytes": report_path.stat().st_size,
        }, prov)
        for claim_id in outcome.claims:
            store.insert(db, "dependency", {
                "project_id": project_id, "dependent_type": "artifact", "dependent_id": report_id,
                "depends_on_type": "claim", "depends_on_id": claim_id}, prov)
    outcome.report_path = report_path.as_posix()
    return outcome
