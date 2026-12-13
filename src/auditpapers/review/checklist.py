"""Deterministic time-series checklist.

Static analysis of a forecasting script with the standard library `ast`.
It looks for the classic ways a forecasting experiment leaks the future:

  TS001 scaler_leak       scaling statistics computed on more than the training rows
  TS002 random_split      shuffled or random train/test split, or k-fold on a time series
  TS003 future_feature    features built from future rows (negative shift, centered
                          rolling window, backward fill, two-sided interpolation)
  TS004 no_seed           randomness used without a fixed seed
  TS005 test_selection    model selection or early stopping driven by the test set
  TS006 window_mismatch   lookback or horizon different from the specification
  TS007 metric_adequacy   a metric that is undefined or unstable for the data (MAPE)
  TS012 boundary_leak     a target shifted forward and a positional cut with no gap: the
                          last training labels are values of the test period

Every finding carries a failure scenario: the situation in which the defect gives a wrong
result, so that the finding can be checked and is not an opinion (SCENARIOS, one per rule).

The checks are name- and pattern-based. They are cheap, repeatable and blind
to anything they have no rule for: a leak hidden behind a misleading variable
name or an off-by-one in hand-written windowing passes unnoticed. The
reviewer benchmark measures exactly that, and it is why this checklist is a
baseline for the reviewer and not the reviewer.
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass

SEVERITIES = ("critical", "major", "minor")

_LOOKBACK_NAMES = {"seq_len", "lookback", "look_back", "input_len", "input_length", "context_length", "window_size"}
_HORIZON_NAMES = {"pred_len", "horizon", "forecast_horizon", "output_len", "prediction_length", "pred_length"}
_STAT_NAMES = ("mean", "mu", "std", "sigma", "avg", "minimum", "maximum", "vmin", "vmax", "scale")
_SEED_CALLS = {"seed", "manual_seed", "manual_seed_all", "seed_everything", "set_seed", "set_random_seed"}
_RANDOM_ROOTS = {"random", "torch", "tf", "tensorflow"}
# Layers that behave differently in training and in evaluation.
_MODE_LAYERS = {"Dropout", "Dropout1d", "Dropout2d", "AlphaDropout", "BatchNorm1d", "BatchNorm2d",
                "TransformerEncoderLayer", "TransformerDecoderLayer", "Transformer"}
_EVAL_WORDS = ("test", "val", "eval")

# The situation in which each defect gives a wrong result. `{horizon}` and `{lookback}` are
# those of the specification, or the words when it gives none.
SCENARIOS = {
    "TS000": "the script cannot be read as Python, so no check below was made on it: any defect may be in it",
    "TS001": "the mean and the spread used to scale the training rows are computed with the test rows too: "
             "when the level of the series changes in the test period, the model has already been told",
    "TS002": "rows later than a test row are used for training: with a series that trends, the model "
             "interpolates between neighbours it will be scored on instead of forecasting",
    "TS003": "at a forecast origin the input holds a value of a later row: on new data that value does not "
             "exist yet, and the error measured here is lower than the error in use",
    "TS004": "run twice, the script draws other random numbers: the metric changes and the reported value "
             "cannot be reproduced",
    "TS005": "the epoch or the model kept is the one with the best test error: the reported test error is "
             "a minimum over tries and is lower than on rows never used to choose",
    "TS006": "the script forecasts with another window than the specification's (lookback {lookback}, "
             "horizon {horizon}): its metric answers another task and cannot be compared with the target",
    "TS007": "where the true value is zero or near zero the percentage error divides by it: one such row "
             "makes the metric undefined or dominates the mean",
    "TS008": "validation and test are run with dropout still dropping units and batch normalization still "
             "updating: the same weights give another error at each evaluation, and the test rows move the "
             "running statistics",
    "TS009": "at step n the update uses the gradients of steps 1 to n added together: the loss can still "
             "fall, and the model trained is not the one the configuration describes",
    "TS010": "when the number of evaluation windows is not a multiple of the batch size, the last windows "
             "are left out: the metric is over fewer windows than the protocol states",
    "TS011": "the convolution algorithm is chosen by timing at run time: two runs with the same seed on "
             "the same machine can differ in the last digits and in the best epoch",
    "TS012": "with a horizon of {horizon}, the training rows just before the cut carry labels taken from "
             "rows after it: the last {horizon} training labels are values of the test period, known to "
             "the model before the first test forecast is made",
}


@dataclass(frozen=True)
class Finding:
    rule: str
    category: str
    severity: str
    line: int
    message: str
    failure_scenario: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _src(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except (ValueError, RecursionError, AttributeError):  # malformed or deeply nested syntax
        return ""


def _is_train_like(text: str) -> bool:
    lowered = text.lower()
    return "train" in lowered or "fit_" in lowered


def _call_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return ""


def _dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    if isinstance(node, ast.Name):
        return node.id
    return ""


def _keyword(node: ast.Call, name: str):
    for keyword in node.keywords:
        if keyword.arg == name:
            return keyword.value
    return None


def _const(node) -> object:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
        value = node.operand.value
        return -value if isinstance(value, (int, float)) else None
    return None


class _Visitor(ast.NodeVisitor):
    def __init__(self, spec: dict | None):
        self.spec = spec or {}
        self.findings: list[Finding] = []
        self.scaler_names: set[str] = set()
        self.uses_randomness = False
        self.sets_seed = False
        self._assign_targets: list[str] = []
        self._functions: list[str] = []
        # Training loop: what was seen, and where, for the checks made once the script is read.
        self.backward: ast.AST | None = None
        self.optimizer_steps = False
        self.clears_gradients = False
        self.mode_layer: ast.AST | None = None
        self.sets_eval_mode = False
        self.first_no_grad: ast.AST | None = None
        # Boundary: a target shifted forward, and the positions where slices end and begin.
        self.target_shifted_forward = False
        self.train_ends: dict[str, ast.AST] = {}
        self.begins: set[str] = set()

    def add(self, rule: str, category: str, severity: str, node: ast.AST, message: str) -> None:
        self.findings.append(Finding(rule, category, severity, getattr(node, "lineno", 0), message,
                                     scenario(rule, self.spec)))

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._functions.append(node.name.lower())
        self.generic_visit(node)
        self._functions.pop()

    def _in_batching_helper(self) -> bool:
        return any(word in name for name in self._functions for word in ("batch", "loader", "epoch"))

    # -- assignments --------------------------------------------------------
    def visit_Assign(self, node: ast.Assign) -> None:
        targets = [_src(t) for t in node.targets]
        self._check_window_constants(node, targets)
        value = _const(node.value)
        if any(target.endswith(".grad") for target in targets) and value is None \
                and isinstance(node.value, ast.Constant):
            self.clears_gradients = True
        if any(target.endswith("cudnn.benchmark") for target in targets) and value is True:
            self.add("TS011", "nondeterminism", "minor", node,
                     "cudnn.benchmark picks algorithms by timing: two runs with one seed may differ")
        if isinstance(node.value, ast.Call):
            constructor = _call_name(node.value)
            if "scaler" in constructor.lower() or "normalizer" in constructor.lower():
                self.scaler_names.update(targets)
            self._check_stat_assignment(node, targets)
        self._assign_targets.append(" ".join(targets))
        self.generic_visit(node)
        self._assign_targets.pop()

    def _check_window_constants(self, node: ast.Assign, targets: list[str]) -> None:
        value = _const(node.value)
        if not isinstance(value, int) or isinstance(value, bool):
            return
        for target in targets:
            name = target.split(".")[-1].lower()
            for names, key in ((_LOOKBACK_NAMES, "lookback"), (_HORIZON_NAMES, "horizon")):
                if name in names and key in self.spec and value != self.spec[key]:
                    self.add("TS006", "window_mismatch", "major", node,
                             f"{target} = {value}, but the specification sets {key} = {self.spec[key]}")

    def _check_stat_assignment(self, node: ast.Assign, targets: list[str]) -> None:
        call = node.value
        if not isinstance(call.func, ast.Attribute) or call.func.attr not in ("mean", "std", "min", "max"):
            return
        receiver = _src(call.func.value)
        if receiver in ("np", "numpy", "torch", "math"):      # np.mean(x): look at the argument instead
            receiver = _src(call.args[0]) if call.args else ""
        named_like_stat = any(any(s in t.lower() for s in _STAT_NAMES) for t in targets)
        if named_like_stat and receiver and not _is_train_like(receiver) and not _is_train_like(" ".join(targets)):
            self.add("TS001", "scaler_leak", "critical", node,
                     f"scaling statistic computed on '{receiver}', which is not restricted to the training rows")

    # -- calls --------------------------------------------------------------
    def visit_Call(self, node: ast.Call) -> None:
        name = _call_name(node)
        dotted = _dotted(node.func)
        self._check_scaler_fit(node, name)
        self._check_split(node, name, dotted)
        self._check_future(node, name)
        self._check_seed(node, name, dotted)
        self._check_monitor(node)
        self._check_training(node, name)
        if name in ("mean_absolute_percentage_error", "mape", "MAPE"):
            self.add("TS007", "metric_adequacy", "minor", node,
                     "MAPE is undefined at zero and unstable near it; check the data range or use another metric")
        self.generic_visit(node)

    def _check_scaler_fit(self, node: ast.Call, name: str) -> None:
        if name not in ("fit", "fit_transform") or not isinstance(node.func, ast.Attribute):
            return
        receiver = _src(node.func.value)
        looks_like_scaler = (
            receiver in self.scaler_names
            or "scal" in receiver.lower()
            or "normaliz" in receiver.lower()
            or "Scaler(" in receiver
        )
        if not looks_like_scaler or not node.args:
            return
        argument = _src(node.args[0])
        if not _is_train_like(argument):
            self.add("TS001", "scaler_leak", "critical", node,
                     f"scaler fitted on '{argument}', which is not restricted to the training rows")

    def _check_split(self, node: ast.Call, name: str, dotted: str) -> None:
        if name == "train_test_split":
            shuffle = _keyword(node, "shuffle")
            if shuffle is None or _const(shuffle) is not False:
                self.add("TS002", "random_split", "critical", node,
                         "train_test_split shuffles by default: a random split leaks future rows into training")
        elif name in ("KFold", "StratifiedKFold", "ShuffleSplit", "RepeatedKFold", "GroupKFold"):
            self.add("TS002", "random_split", "critical", node,
                     f"{name} trains on folds that come after the validation fold; use a temporal split")
        elif name == "random_split":
            self.add("TS002", "random_split", "critical", node,
                     "random_split assigns windows to train and test at random")
        elif name == "sample" and _const(_keyword(node, "frac")) == 1 and not _is_train_like(_src(node.func)):
            self.add("TS002", "random_split", "critical", node, "rows are shuffled before the split")
        elif name in ("shuffle", "permutation") and dotted.split(".")[0] in ("np", "numpy", "random"):
            argument = _src(node.args[0]) if node.args else ""
            # Shuffling inside a batching helper orders mini-batches; it does not split the data.
            if argument and not _is_train_like(argument) and "batch" not in argument.lower() \
                    and not self._in_batching_helper():
                self.add("TS002", "random_split", "critical", node,
                         f"'{argument}' is shuffled; if the split comes afterwards, it is random")

    def _check_future(self, node: ast.Call, name: str) -> None:
        if name == "shift" and node.args:
            periods = _const(node.args[0])
            target = (self._assign_targets[-1] if self._assign_targets else "").lower()
            is_target = any(word in target for word in ("target", "label")) or target.strip("'\"[] ") in ("y",) \
                or target.startswith("y_") or "['y" in target or '["y' in target
            forward = periods < 0 if isinstance(periods, (int, float)) else (
                isinstance(node.args[0], ast.UnaryOp) and isinstance(node.args[0].op, ast.USub))
            if forward and is_target:
                self.target_shifted_forward = True
            if isinstance(periods, (int, float)) and periods < 0 and not is_target:
                self.add("TS003", "future_feature", "critical", node,
                         f"shift({periods}) pulls future rows into a column that is not the target")
        elif name == "rolling" and _const(_keyword(node, "center")) is True:
            self.add("TS003", "future_feature", "critical", node,
                     "centered rolling window uses rows after the current one")
        elif name in ("bfill", "backfill") or name == "fillna" and _const(_keyword(node, "method")) in ("bfill", "backfill"):
            self.add("TS003", "future_feature", "critical", node, "backward fill copies future values into the past")
        elif name == "interpolate":
            direction = _const(_keyword(node, "limit_direction"))
            if direction != "forward":
                self.add("TS003", "future_feature", "critical", node,
                         "interpolation uses the next observed value; it is not available at forecast time")

    def _check_seed(self, node: ast.Call, name: str, dotted: str) -> None:
        root = dotted.split(".")[0]
        if name in _SEED_CALLS or (name == "default_rng" and node.args) or (
            name in ("RandomState", "Generator") and node.args
        ):
            self.sets_seed = True
        elif root in _RANDOM_ROOTS or dotted.startswith(("np.random", "numpy.random")):
            self.uses_randomness = True
        if _keyword(node, "random_state") is not None and _const(_keyword(node, "random_state")) is not None:
            self.sets_seed = True

    def _check_training(self, node: ast.Call, name: str) -> None:
        receiver = _src(node.func.value).lower() if isinstance(node.func, ast.Attribute) else ""
        if name == "backward" and self.backward is None:
            self.backward = node
        elif name == "step" and "opt" in receiver:
            self.optimizer_steps = True
        elif name == "zero_grad":
            self.clears_gradients = True
        elif receiver and (name == "eval" and not node.args
                           or name == "train" and _const(node.args[0] if node.args else None) is False):
            self.sets_eval_mode = True
        elif name in ("no_grad", "inference_mode") and self.first_no_grad is None:
            self.first_no_grad = node
        dropout = _const(_keyword(node, "dropout"))
        if self.mode_layer is None and (name in _MODE_LAYERS or (
                isinstance(dropout, (int, float)) and not isinstance(dropout, bool) and dropout > 0)):
            self.mode_layer = node
        if name == "DataLoader" and _const(_keyword(node, "drop_last")) is True:
            context = ((self._assign_targets[-1] if self._assign_targets else "") + " "
                       + (_src(node.args[0]) if node.args else "")).lower()
            if any(word in context for word in _EVAL_WORDS) and not _is_train_like(context):
                self.add("TS010", "eval_drop_last", "major", node,
                         "the last incomplete batch of an evaluation loader is dropped: "
                         "the metric is not computed over every window")

    # -- slices -------------------------------------------------------------
    def visit_Subscript(self, node: ast.Subscript) -> None:
        cut = node.slice
        if isinstance(cut, ast.Slice) and cut.step is None:
            if cut.lower is None and cut.upper is not None:
                # `x[:position]` counts as the end of training only where training is assigned.
                if _is_train_like(self._assign_targets[-1] if self._assign_targets else ""):
                    self.train_ends.setdefault(_src(cut.upper), node)
            elif cut.upper is None and cut.lower is not None:
                self.begins.add(_src(cut.lower))
        self.generic_visit(node)

    def finish(self) -> None:
        """Checks that need the whole script: something that should be there and is not."""
        if self.target_shifted_forward:
            for position, node in self.train_ends.items():
                if position in self.begins:
                    self.add("TS012", "boundary_leak", "critical", node,
                             f"training ends at '{position}' and another slice begins at '{position}', while "
                             "the target is shifted forward: no gap of the horizon is left between them")
        if self.backward is not None and self.optimizer_steps and not self.clears_gradients:
            self.add("TS009", "gradient_accumulation", "major", self.backward,
                     "gradients are never cleared: each step uses the sum of every earlier gradient")
        if self.mode_layer is not None and self.backward is not None and not self.sets_eval_mode:
            self.add("TS008", "train_mode_eval", "major", self.first_no_grad or self.mode_layer,
                     "the model is never put in evaluation mode: dropout and batch normalization keep "
                     "their training behaviour while validating and testing")

    def _check_monitor(self, node: ast.Call) -> None:
        monitor = _const(_keyword(node, "monitor"))
        if isinstance(monitor, str) and "test" in monitor.lower():
            self.add("TS005", "test_selection", "major", node,
                     f"checkpointing or early stopping monitors '{monitor}': the test set selects the model")

    # -- comparisons --------------------------------------------------------
    def visit_Compare(self, node: ast.Compare) -> None:
        sides = [_src(node.left).lower()] + [_src(c).lower() for c in node.comparators]
        if any("test" in s for s in sides) and any("best" in s for s in sides):
            self.add("TS005", "test_selection", "major", node,
                     "a test-set quantity is compared with the best value so far: the test set selects the model")
        self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        # (x - x.mean()) / x.std() written inline on something that is not the training set
        if isinstance(node.op, ast.Div) and isinstance(node.left, ast.BinOp) and isinstance(node.left.op, ast.Sub):
            text = _src(node)
            if ".mean(" in text and ".std(" in text:
                receiver = _src(node.left.left)
                stat_source = _src(node.left.right)
                if not _is_train_like(stat_source) and not _is_train_like(receiver):
                    self.add("TS001", "scaler_leak", "critical", node,
                             f"'{receiver}' is standardized with its own mean and std, not the training set's")
        self.generic_visit(node)


def scenario(rule: str, spec: dict | None = None) -> str:
    """The failure scenario of a rule, with the window of the specification where it names one."""
    spec = spec or {}
    return SCENARIOS[rule].format(horizon=spec.get("horizon", "h"), lookback=spec.get("lookback", "the stated one"))


def review(code: str, spec: dict | None = None) -> list[Finding]:
    """Run the checklist on one script. ``spec`` may carry ``lookback`` and ``horizon``."""
    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        return [Finding("TS000", "syntax", "critical", error.lineno or 0, f"script does not parse: {error.msg}",
                        scenario("TS000"))]
    visitor = _Visitor(spec)
    visitor.visit(tree)
    visitor.finish()
    if visitor.uses_randomness and not visitor.sets_seed:
        visitor.findings.append(Finding("TS004", "no_seed", "major", 1,
                                        "randomness is used but no seed is fixed: the run is not repeatable",
                                        scenario("TS004")))
    unique = {(f.rule, f.line): f for f in visitor.findings}
    return sorted(unique.values(), key=lambda f: (f.line, f.rule))


def verdict(findings: list[Finding]) -> str:
    """'fail' when anything critical or major was found."""
    return "fail" if any(f.severity in ("critical", "major") for f in findings) else "pass"
