"""Deterministic time-series checklist.

Static analysis of a forecasting script with the standard library `ast`.
It looks for the classic ways a forecasting experiment leaks the future:

  TS001 scaler_leak       scaling statistics computed on more than the training rows
  TS002 random_split      shuffled or random train/test split, or k-fold on a time series
  TS003 future_feature    features built from future rows (negative shift, centered
                          rolling window, backward fill, interpolation that reads the
                          next observation: any method but carrying the last value forward)
  TS004 no_seed           randomness used without a fixed seed
  TS005 test_selection    model selection or early stopping driven by the test set
  TS006 window_mismatch   lookback or horizon different from the specification
  TS007 metric_adequacy   a metric that is undefined or unstable for the data (MAPE)
  TS012 boundary_leak     a target shifted forward and a positional cut with no gap: the
                          last training labels are values of the test period

Four more rules are not leaks: they are defects of the training loop and of repeatability.

  TS008 train_mode_eval        (major) the model is never put in evaluation mode before it is scored
  TS009 gradient_accumulation  (major) the gradients are never cleared between steps
  TS010 eval_drop_last         (major) an evaluation loader drops its last, incomplete batch
  TS011 nondeterminism         (minor) the convolution algorithm is chosen by timing at run time

Every finding carries a failure scenario: the situation in which the defect gives a wrong
result, so that the finding can be checked and is not an opinion (SCENARIOS, one per rule).

The checks are name- and pattern-based. They are cheap, repeatable and blind
to anything they have no rule for: a leak hidden behind a misleading variable
name or an off-by-one in hand-written windowing passes unnoticed. The
reviewer benchmark measures exactly that, and it is why this checklist is a
baseline for the reviewer and not the reviewer. The same call is read in the
usual spellings Python allows: an argument by position or by keyword
(`shift(periods=-1)`), names set one at a time, in a tuple (`seq_len, pred_len
= 336, 48`) or with an annotation (`pred_len: int = 48`), a shuffle from
`np.random` or from a generator (`rng.permutation`). Where an array comes from
is not followed: `train_x = test_raw` passes, so does a cut one row before the
test start (`[:cut - 1]` against `[cut:]`).

What a correct model written to the harness interface does is not taken for a leak. A file
that defines `make_model` at its top and reads no data (no `read_*`, `load`, `loadtxt`,
`open` and the like) is such a model (ADR-028): the harness owns the data, the split and the
scaling, `fit` receives training and validation windows only and `predict` the test inputs.
The model is `make_model` and the classes the file defines, with their methods; a helper
function at the top of the file, `main()` and what they define are judged like any script, so
a training script that only names its factory `make_model` keeps every rule. Inside the model
a feature built within a window is not a future feature, and inside its `fit` no statistic or
shuffle can reach a test row unless a test array is passed in as a value. A name used only to
cut rows off (`train[:-n_test]`, `df[df.index < test_start]`) is not test rows kept. In any
file, a statistic over the axes after the first inside `forward` or `predict` is of each window
(instance normalization: the batch is taken to be the first axis, as the harness gives it); a
statistic named for a loss, an error, a score or a metric, or taken over losses or errors, is
not a scaling statistic (one taken over a table of scores or metrics still is); a shuffle drawn
inside a loop over epochs orders the mini-batches, even if a split follows it there. A
statistic over every test window inside `predict`, or over a negative or unknown axis, is still
a leak. A model is taken at its word: one that receives the series some other way than by a
file it opens, and scales or fills it inside its own methods, is not caught by these rules.

The window of such a model is the harness's: `make_model` is handed the lookback and every
window has that length. `window_size` is read as the lookback in a script; anywhere in a model
file (the model, the top of the file, a function beside the model) it is taken for what it
usually is there, the kernel of a moving average (DLinear's 25 steps), and is not compared with
the specification (TS006). This one reading covers the whole file, unlike those above, which
stop at the model: no function of a file the harness runs sets the length of its windows. The
names that only mean the lookback or the horizon (`seq_len`, `lookback`, `pred_len`...) are
compared everywhere.

A caller that knows whether the harness runs the file says so (`review(..., model_file=True)`
or `False`): the flow does, for the files of the model's folder, and then a file the model
imports needs no `make_model` of its own, and a script elsewhere that defines one is a script.
Told or guessed, a file that reads data is never read as a model. With nothing said, the file
is guessed from `make_model`, as above.

STATUS: tested on the public development split (each case gives the findings it gave before
these readings were added), its stored result, and variants written for the tests
(tests/test_reviewlint_checklist.py); the reserved split was not run by the assistant. No case
of the development split uses the name `window_size`, so the kernel reading is tested on the
variants only.
"""

from __future__ import annotations

import ast
import re
from dataclasses import asdict, dataclass

SEVERITIES = ("critical", "major", "minor")

_LOOKBACK_NAMES = {"seq_len", "lookback", "look_back", "input_len", "input_length", "context_length", "window_size"}
# Of the lookback names, those that a model more often gives to something else: a kernel.
_KERNEL_NAMES = {"window_size"}
_HORIZON_NAMES = {"pred_len", "horizon", "forecast_horizon", "output_len", "prediction_length", "pred_length"}
_STAT_NAMES = ("mean", "mu", "std", "sigma", "avg", "minimum", "maximum", "vmin", "vmax", "scale")
_SEED_CALLS = {"seed", "manual_seed", "manual_seed_all", "seed_everything", "set_seed", "set_random_seed"}
_RANDOM_ROOTS = {"random", "torch", "tf", "tensorflow"}
# Layers that behave differently in training and in evaluation.
_MODE_LAYERS = {"Dropout", "Dropout1d", "Dropout2d", "AlphaDropout", "BatchNorm1d", "BatchNorm2d",
                "TransformerEncoderLayer", "TransformerDecoderLayer", "Transformer"}
_EVAL_WORDS = ("test", "val", "eval")
# Names of what measures a fit: a statistic of these summarizes errors, it does not scale data.
_FIT_WORDS = {"loss", "losses", "error", "errors", "err", "errs", "mse", "mae", "rmse", "mape", "metric", "metrics",
              "score", "scores"}
# The words that make the data a statistic is taken over a measure of fit. Narrower than the
# words of the statistic's own name: a table of scores or metrics can be the data being scaled.
_FIT_DATA_WORDS = {"loss", "losses", "error", "errors", "err", "errs"}
# Calls that read data from a file: a model written to the harness gets windows, never a path.
_READS_DATA = {"loadtxt", "genfromtxt", "fromfile", "memmap", "load", "load_dataset", "open"}
# The methods that receive a batch of windows, the batch on the first axis.
_WINDOW_FUNCTIONS = ("forward", "predict")
_STAT_CALLS = ("mean", "std", "var", "min", "max")
# Constructors of random generators, whose shuffle is the same shuffle as np.random's.
_GENERATORS = {"default_rng", "RandomState", "Generator", "Random"}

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


def _words(text: str) -> list[str]:
    """The words of the names in a piece of code: `avg_loss` gives avg and loss."""
    return [word.lower() for word in re.findall(r"[A-Za-z0-9]+", text)]


def _names_fit_measure(text: str, words: set[str] = _FIT_WORDS) -> bool:
    return any(word in words for word in _words(text))


def _values(node: ast.AST | None) -> list[str]:
    """The arrays a piece of code passes on as values, leaving out bounds, masks and indices.

    `np.vstack([train_raw, test_raw])` gives train_raw and test_raw; `train_data[:-n_test]`
    gives train_data, and `df[df.index < test_start]` gives df: a name used to cut rows off
    is not a row that is kept.
    """
    if node is None:
        return []
    if isinstance(node, ast.Subscript):
        return _values(node.value)
    if isinstance(node, (ast.Name, ast.Attribute)):
        return [_src(node)]
    if isinstance(node, (ast.Compare, ast.Constant)):
        return []
    if isinstance(node, ast.Call):
        return [name for argument in node.args for name in _values(argument)] \
            + [name for keyword in node.keywords for name in _values(keyword.value)]
    return [name for child in ast.iter_child_nodes(node) for name in _values(child)]


def _names_test_rows(node: ast.AST | None) -> bool:
    """Whether test rows are among the arrays a piece of code passes on (see `_values`)."""
    return any(word.startswith("test") for value in _values(node) for word in _words(value))


def _reads_data(tree: ast.AST) -> bool:
    """Whether a script opens a file: `pd.read_csv`, `np.load`, `open` and the like."""
    return any(isinstance(node, ast.Call) and (_call_name(node).startswith("read_") or _call_name(node) in _READS_DATA)
               for node in ast.walk(tree))


def _pairs(targets: list[ast.AST], value: ast.AST) -> list[tuple[ast.AST, ast.AST]]:
    """Each target with the value it receives: `a, b = 1, 2` gives (a, 1) and (b, 2)."""
    pairs = []
    for target in targets:
        if isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List)) \
                and len(target.elts) == len(value.elts) \
                and not any(isinstance(item, ast.Starred) for item in target.elts + value.elts):
            pairs += list(zip(target.elts, value.elts))
        else:
            pairs.append((target, value))
    return pairs


def _per_window(call: ast.Call) -> bool:
    """A statistic over the axes after the first only: of each window of a batch, not across windows.

    The axis is read from `axis=` or `dim=`, or from the first argument of the method form
    (`x.mean(1)`) or the second of the function form (`np.mean(x, 1)`). No axis means every axis.
    """
    function_form = isinstance(call.func, ast.Attribute) and _src(call.func.value) in ("np", "numpy", "torch")
    given = _keyword(call, "axis") or _keyword(call, "dim")
    position = 1 if function_form else 0
    if given is None and len(call.args) > position:
        given = call.args[position]
    if given is None:
        return False
    axes = [_const(item) for item in given.elts] if isinstance(given, (ast.Tuple, ast.List)) else [_const(given)]
    return bool(axes) and all(isinstance(axis, int) and not isinstance(axis, bool) and axis >= 1 for axis in axes)


class _Visitor(ast.NodeVisitor):
    def __init__(self, spec: dict | None, model_file: bool = False):
        self.spec = spec or {}
        # A model written to the harness interface (ADR-028): it receives windows, never the series.
        self.model_file = model_file
        self.findings: list[Finding] = []
        self.scaler_names: set[str] = set()
        self.uses_randomness = False
        self.sets_seed = False
        self._assign_targets: list[str] = []
        self._functions: list[str] = []
        # For each enclosing class or function, whether it belongs to the model: `make_model`, a
        # class defined at the top of the file or inside the model, and the functions of either.
        self._model_scopes: list[bool] = []
        self._loops: list[str] = []
        self.generators: set[str] = set()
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
        self._model_scopes.append(self._model_scopes[-1] if self._model_scopes else node.name == "make_model")
        self.generic_visit(node)
        self._model_scopes.pop()
        self._functions.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._model_scopes.append(self._model_scopes[-1] if self._model_scopes else True)
        self.generic_visit(node)
        self._model_scopes.pop()

    def visit_For(self, node: ast.For) -> None:
        self._loops.append(_src(node.target).lower())
        self.generic_visit(node)
        self._loops.pop()

    def _in_batching_helper(self) -> bool:
        return any(word in name for name in self._functions for word in ("batch", "loader", "epoch")) \
            or any("epoch" in loop for loop in self._loops)

    def _in_model(self) -> bool:
        """Inside a function of a model written to the harness interface: what it gets are windows.

        The model is `make_model` and the classes the file defines, with their methods. A helper at
        the top of the file, `main()` and what they define are judged like any script.
        """
        return self.model_file and bool(self._functions) and self._model_scopes[-1]

    def _in_model_fit(self) -> bool:
        """Inside `fit` of such a model: training and validation windows only (ADR-028)."""
        return self._in_model() and "fit" in self._functions

    def _of_each_window(self, call: ast.Call) -> bool:
        """A statistic of each window: over the axes after the first, where a batch of windows is received."""
        receives_windows = self._in_model() or any(name in _WINDOW_FUNCTIONS for name in self._functions)
        return receives_windows and _per_window(call)

    # -- assignments --------------------------------------------------------
    def visit_Assign(self, node: ast.Assign) -> None:
        self._assignment(node, node.targets, node.value)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is None:                                  # `pred_len: int` assigns nothing
            self.generic_visit(node)
            return
        self._assignment(node, [node.target], node.value)

    def _assignment(self, node: ast.Assign | ast.AnnAssign, target_nodes: list[ast.AST], value_node: ast.AST) -> None:
        for target_node, value_of in _pairs(target_nodes, value_node):
            target = _src(target_node)
            self._check_window_constants(node, target, value_of)
            value = _const(value_of)
            if target.endswith(".grad") and value is None and isinstance(value_of, ast.Constant):
                self.clears_gradients = True
            if target.endswith("cudnn.benchmark") and value is True:
                self.add("TS011", "nondeterminism", "minor", node,
                         "cudnn.benchmark picks algorithms by timing: two runs with one seed may differ")
            if isinstance(value_of, ast.Call):
                constructor = _call_name(value_of)
                if "scaler" in constructor.lower() or "normalizer" in constructor.lower():
                    self.scaler_names.add(target)
                if constructor in _GENERATORS:              # rng = np.random.default_rng(0)
                    self.generators.add(target)
                self._check_stat_assignment(node, target, value_of)
        self._assign_targets.append(" ".join(_src(t) for t in target_nodes))
        self.generic_visit(node)
        self._assign_targets.pop()

    def _check_window_constants(self, node: ast.AST, target: str, value_node: ast.AST) -> None:
        value = _const(value_node)
        if not isinstance(value, int) or isinstance(value, bool):
            return
        name = target.split(".")[-1].lower()
        if name in _KERNEL_NAMES and self.model_file:
            # The harness sets the lookback of every window the file is run with, whichever of
            # its functions the name is in: here it is a kernel's.
            return
        for names, key in ((_LOOKBACK_NAMES, "lookback"), (_HORIZON_NAMES, "horizon")):
            if name in names and key in self.spec and value != self.spec[key]:
                self.add("TS006", "window_mismatch", "major", node,
                         f"{target} = {value}, but the specification sets {key} = {self.spec[key]}")

    def _check_stat_assignment(self, node: ast.AST, target: str, call: ast.Call) -> None:
        if not isinstance(call.func, ast.Attribute) or call.func.attr not in ("mean", "std", "min", "max"):
            return
        receiver = _src(call.func.value)
        if receiver in ("np", "numpy", "torch", "math"):      # np.mean(x): look at the argument instead
            receiver = _src(call.args[0]) if call.args else ""
        named_like_stat = any(s in target.lower() for s in _STAT_NAMES)
        if not named_like_stat or not receiver or _is_train_like(receiver) or _is_train_like(target):
            return
        if _names_fit_measure(target) or _names_fit_measure(receiver, _FIT_DATA_WORDS):  # np.mean(losses)
            return
        data = call.func.value if receiver == _src(call.func.value) else (call.args[0] if call.args else None)
        if self._of_each_window(call) or self._in_model_fit() and not _names_test_rows(data):
            return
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
        if _names_test_rows(node.args[0]):              # fit(np.vstack([train_raw, test_raw]))
            self.add("TS001", "scaler_leak", "critical", node,
                     f"scaler fitted on '{argument}', which holds test rows")
        elif not _is_train_like(argument) and not self._in_model_fit():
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
        elif name in ("shuffle", "permutation") and (
                dotted.split(".")[0] in ("np", "numpy", "random") or self._drawn_from_generator(node)):
            argument = _src(node.args[0]) if node.args else ""
            # Shuffling inside a batching helper or a loop over epochs orders mini-batches; it does
            # not split the data. Nor does a shuffle inside a model's fit, which gets training windows.
            if argument and not _is_train_like(argument) and "batch" not in argument.lower() \
                    and not self._in_batching_helper() \
                    and not (self._in_model_fit() and not _names_test_rows(node.args[0])):
                self.add("TS002", "random_split", "critical", node,
                         f"'{argument}' is shuffled; if the split comes afterwards, it is random")

    def _drawn_from_generator(self, node: ast.Call) -> bool:
        """`rng.permutation(n)`, or `np.random.default_rng(0).permutation(n)`: a seeded generator draws."""
        if not isinstance(node.func, ast.Attribute):
            return False
        owner = node.func.value
        return _src(owner) in self.generators or isinstance(owner, ast.Call) and _call_name(owner) in _GENERATORS

    def _check_future(self, node: ast.Call, name: str) -> None:
        # Inside a model's functions every series is a window: a later row of it is still an input.
        judged = not self._in_model()
        amount = (node.args[0] if node.args else _keyword(node, "periods")) if name == "shift" else None
        if amount is not None:
            periods = _const(amount)
            target = (self._assign_targets[-1] if self._assign_targets else "").lower()
            is_target = any(word in target for word in ("target", "label")) or target.strip("'\"[] ") in ("y",) \
                or target.startswith("y_") or "['y" in target or '["y' in target
            forward = periods < 0 if isinstance(periods, (int, float)) else (
                isinstance(amount, ast.UnaryOp) and isinstance(amount.op, ast.USub))
            if forward and is_target:
                self.target_shifted_forward = True
            if isinstance(periods, (int, float)) and periods < 0 and not is_target and judged:
                self.add("TS003", "future_feature", "critical", node,
                         f"shift({periods}) pulls future rows into a column that is not the target")
        elif not judged:
            return
        elif name == "rolling" and _const(_keyword(node, "center")) is True:
            self.add("TS003", "future_feature", "critical", node,
                     "centered rolling window uses rows after the current one")
        elif name in ("bfill", "backfill") or name == "fillna" and _const(_keyword(node, "method")) in ("bfill", "backfill"):
            self.add("TS003", "future_feature", "critical", node, "backward fill copies future values into the past")
        elif name == "interpolate" and not self._interpolates_from_the_past(node):
            self.add("TS003", "future_feature", "critical", node,
                     "interpolation uses the next observed value; it is not available at forecast time")

    @staticmethod
    def _interpolates_from_the_past(node: ast.Call) -> bool:
        """Whether an interpolation fills every gap from earlier values only.

        `limit_direction` says which gaps are filled, not from which side: an interior gap is
        filled from the next observation in either direction. Only carrying the last value
        forward (`pad`, `ffill`), or filling the trailing gaps alone (`limit_area='outside'`
        going forward), reads no later row.
        """
        method = _keyword(node, "method") or (node.args[0] if node.args else None)
        if method is not None and _const(method) in ("pad", "ffill"):
            return True
        area, direction = _keyword(node, "limit_area"), _keyword(node, "limit_direction")
        return area is not None and _const(area) == "outside" and (direction is None or _const(direction) == "forward")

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
        elif name == "zero_grad" or name == "zero_" and receiver.endswith((".grad", ".grad.data")):
            self.clears_gradients = True                    # optim.zero_grad(), or p.grad.zero_() by hand
        elif receiver and (name == "eval" and not node.args
                           or name == "train" and _const(node.args[0] if node.args else _keyword(node, "mode")) is False):
            self.sets_eval_mode = True                      # model.eval(), model.train(False), model.train(mode=False)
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
                statistics = [call for call in ast.walk(node)
                              if isinstance(call, ast.Call) and _call_name(call) in _STAT_CALLS]
                of_each_window = bool(statistics) and all(self._of_each_window(call) for call in statistics)
                if not _is_train_like(stat_source) and not _is_train_like(receiver) and not of_each_window \
                        and not (self._in_model_fit() and not _names_test_rows(node)):
                    self.add("TS001", "scaler_leak", "critical", node,
                             f"'{receiver}' is standardized with its own mean and std, not the training set's")
        self.generic_visit(node)


def scenario(rule: str, spec: dict | None = None) -> str:
    """The failure scenario of a rule, with the window of the specification where it names one."""
    spec = spec or {}
    return SCENARIOS[rule].format(horizon=spec.get("horizon", "h"), lookback=spec.get("lookback", "the stated one"))


def _too_deep() -> Finding:
    """A script that cannot be walked is not a script that passed: critical, as one that does not parse."""
    return Finding("TS000", "syntax", "critical", 0,
                   "script is nested too deeply to be checked: no rule was applied to it", scenario("TS000"))


def review(code: str, spec: dict | None = None, *, model_file: bool | None = None) -> list[Finding]:
    """Run the checklist on one script. ``spec`` may carry ``lookback`` and ``horizon``.

    ``model_file`` says whether the harness runs the file as (part of) a model: True or False
    from a caller that knows, None to guess it from a `make_model` at the top of the file.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        return [Finding("TS000", "syntax", "critical", error.lineno or 0, f"script does not parse: {error.msg}",
                        scenario("TS000"))]
    except (RecursionError, MemoryError, ValueError):
        return [_too_deep()]
    # A model written to the harness interface (ADR-028) defines make_model and reads no file.
    if model_file is None:
        model_file = any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "make_model"
                         for node in tree.body)
    visitor = _Visitor(spec, model_file=model_file and not _reads_data(tree))
    try:
        visitor.visit(tree)
        visitor.finish()
    except RecursionError:
        return [_too_deep()]
    if visitor.uses_randomness and not visitor.sets_seed:
        visitor.findings.append(Finding("TS004", "no_seed", "major", 1,
                                        "randomness is used but no seed is fixed: the run is not repeatable",
                                        scenario("TS004")))
    unique = {(f.rule, f.line): f for f in visitor.findings}
    return sorted(unique.values(), key=lambda f: (f.line, f.rule))


def verdict(findings: list[Finding]) -> str:
    """'fail' when anything critical or major was found."""
    return "fail" if any(f.severity in ("critical", "major") for f in findings) else "pass"
