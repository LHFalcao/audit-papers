"""Roles as contract files, and the one runner that reads them.

A role is not a program. It is a file that says what the role is given, what it must not
be given, the steps it follows, what it must produce, how that is checked and how much
it may read (the YAML files beside this module; `role_contract` is their schema). The
runner here does the same four things for every role:

  load      read the file, validate it, hash it. The hash of the role file is recorded as
            the prompt version: any edit of the file is a new version; a change of the
            answer schema alone is not.
  render    build the prompt from the contract and the inputs. An input the contract
            does not declare is refused (that is how "do not load" is kept: nothing
            enters a prompt by default), a missing one is refused, and a prompt larger
            than the contract's context budget is refused instead of shortened.
  run_structured   one recorded model call answered in the role's output contract.
  run_session      one recorded agent session under the rails, for roles that use tools.

Text marked `untrusted` in a contract is delimited as data (security/prompts.py), and
the instruction-like patterns found in it are returned to the caller.

Some parts of a contract are written for a person who reads the file and reach neither
the prompt nor any check: the `do_not_load` list (kept only in the sense above, by what
render refuses), the `check` line, and the grouping of the inputs into `working` and
`reference`, which here only fixes the order in which the inputs are placed in the prompt.
The prompt is built from `purpose`, `process` and `rules`, and the inputs themselves.

STATUS: tested with scripted providers and a stand-in harness. Which roles real models have
answered through, and on what content, is kept in one place: README.md, "Current state" and
"Verified and not verified". No test calls a real model.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from .. import calls, contracts
from ..db import Database
from ..hashing import sha256_json, sha256_text_normalized
from ..providers.base import Generation, RunContext, StructuredProvider
from ..providers.router import CALL_TIMEOUT_S, MAX_ATTEMPTS
from ..security.prompts import build_prompt, estimate_tokens

ROLE_DIR = Path(__file__).parent

# What a contract's budget leaves unsaid. A structured role then runs with the router's own
# defaults: MAX_ATTEMPTS attempts of one call, CALL_TIMEOUT_S seconds of one provider call.
SESSION_WALL_S = 1800      # session role: seconds of the whole session
SESSION_SILENCE_S = 600    # session role: seconds without output before the session is stopped


class ContractViolation(ValueError):
    """A role was given something its contract does not allow, or not what it requires."""


@dataclass(frozen=True)
class Input:
    name: str
    what: str
    untrusted: bool = False
    optional: bool = False
    many: bool = False


@dataclass(frozen=True)
class RoleContract:
    name: str                         # the file's stem: planner, reviewer, ...
    role: str                         # agent:planner, ...
    kind: str                         # structured | session
    purpose: str
    inputs: tuple[Input, ...]
    do_not_load: tuple[str, ...]
    process: tuple[str, ...]
    rules: tuple[str, ...]
    output: str                       # the output contract's name
    check: str
    budget: dict
    sha256: str                       # the prompt version

    def input(self, name: str) -> Input | None:
        return next((item for item in self.inputs if item.name == name), None)


def names() -> list[str]:
    return sorted(path.stem for path in ROLE_DIR.glob("*.yaml"))


def load(name: str, directory: Path | None = None) -> RoleContract:
    """Read and validate the contract of a role."""
    path = (directory or ROLE_DIR) / f"{name}.yaml"
    if not path.is_file():
        raise KeyError(f"no role contract named '{name}'")
    text = path.read_text(encoding="utf-8")
    body = contracts.validate("role_contract", yaml.safe_load(text))
    inputs = tuple(
        Input(item["name"], item["what"], untrusted=item.get("untrusted", False),
              optional=item.get("optional", False), many=item.get("many", False))
        for group in ("working", "reference") for item in body["inputs"][group])
    declared = [item.name for item in inputs]
    if len(set(declared)) != len(declared):
        raise ContractViolation(f"{name}: an input is declared twice")
    if body["kind"] == "structured":
        contracts.schema(body["output"]["contract"])          # must exist
    elif body["output"]["contract"] != "session":
        raise ContractViolation(f"{name}: a session role's output contract is 'session'")
    return RoleContract(
        name=name, role=body["role"], kind=body["kind"], purpose=" ".join(body["purpose"].split()),
        inputs=inputs, do_not_load=tuple(body["do_not_load"]), process=tuple(body["process"]),
        rules=tuple(body["rules"]), output=body["output"]["contract"],
        check=f"{body['check']['by']}: {body['check']['name']}", budget=dict(body["budget"]),
        sha256=sha256_text_normalized(text))


def render(contract: RoleContract, inputs: dict) -> tuple[str, list[dict]]:
    """The prompt of one call of a role, and the injection hits in its untrusted inputs."""
    for name in inputs:
        if contract.input(name) is None:
            raise ContractViolation(
                f"'{name}' is not an input of {contract.role}: a role is given only what its "
                f"contract declares")
    trusted, untrusted = {}, {}
    for item in contract.inputs:
        value = inputs.get(item.name)
        if value is None or value in ("", {}):
            if not item.optional:
                raise ContractViolation(f"{contract.role} needs its input '{item.name}'")
            continue
        target = untrusted if item.untrusted else trusted
        if item.many:
            if not isinstance(value, dict) or not all(isinstance(text, str)
                                                      for text in value.values()):
                raise ContractViolation(f"input '{item.name}' is a set of named texts")
            target.update(value)
        elif isinstance(value, str):
            target[item.name] = value
        else:
            raise ContractViolation(f"input '{item.name}' is one text")
    lines = [contract.purpose, "", "STEPS"]
    lines += [f"{number}. {step}" for number, step in enumerate(contract.process, 1)]
    if contract.rules:
        lines += ["", "RULES"] + [f"- {rule}" for rule in contract.rules]
    prompt, hits = build_prompt("\n".join(lines), untrusted, trusted)
    size = estimate_tokens(prompt)
    if size > contract.budget["context_tokens"]:
        raise ContractViolation(
            f"the prompt of {contract.role} is about {size} tokens, over its budget of "
            f"{contract.budget['context_tokens']}: tighten the inputs or split the role")
    return prompt, hits


def run_structured(ctx: RunContext, providers: list[StructuredProvider],
                   contract: RoleContract, inputs: dict, *, fresh: bool = True,
                   cycle: str | None = None, attempt_no: int = 1,
                   ) -> tuple[Generation, list[dict]]:
    """One recorded call of a structured role. Returns the answer and the injection hits."""
    if contract.kind != "structured":
        raise ContractViolation(f"{contract.role} is run as a session, not as one call")
    if ctx.agent != contract.role:
        raise PermissionError(f"this contract is run as {contract.role}")
    prompt, hits = render(contract, inputs)
    generation = calls.dispatch(
        ctx, providers, prompt, contract.output, prompt_sha256=contract.sha256, fresh=fresh,
        cycle=cycle, attempt_no=attempt_no,
        max_attempts=contract.budget.get("max_attempts", MAX_ATTEMPTS),
        timeout_s=contract.budget.get("wall_s", CALL_TIMEOUT_S),
        # The prompt has a random boundary around untrusted text: the inputs are the key.
        input_sha256=sha256_json(inputs))
    return generation, hits


def run_session(db: Database, contract: RoleContract, inputs: dict, *, home: Path, project: str,
                workspace: Path, control: Path, cycle: str | None = None, attempt_no: int = 1,
                run_ref: str | None = None, **options):
    """One recorded agent session of a session role, under the rails (session/runner.py)."""
    from ..session import runner
    from ..session.supervisor import Budget

    if contract.kind != "session":
        raise ContractViolation(f"{contract.role} is run as one call, not as a session")
    prompt, _ = render(contract, inputs)
    budget = Budget(wall_s=contract.budget.get("wall_s", SESSION_WALL_S),
                    silence_s=contract.budget.get("silence_s", SESSION_SILENCE_S),
                    max_calls=contract.budget.get("max_calls"))
    return runner.run_claude_session(
        db, home=Path(home), project=project, role=contract.role, prompt=prompt,
        prompt_sha256=contract.sha256, workspace=Path(workspace), control=Path(control),
        budget=budget, contract=contract.name, cycle=cycle, attempt_no=attempt_no,
        run_ref=run_ref, **options)
