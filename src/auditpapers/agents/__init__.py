"""The agents that need code around their role's contract: reviewer, study planner, writer,
manuscript reviewer, responder, ideator.

Each is a thin layer: build the inputs from records, run the role's contract through the
one runner of roles (roles/), then check the answer with deterministic code before
anything is stored or sent for approval. The planner and the programmer have no module of
their own: the flow's workers run their contracts and propose through the same tools an
agent session calls (orchestration/workers.py, tools/proposals.py).
"""
