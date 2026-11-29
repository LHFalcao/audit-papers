"""The three v1 agents: planner, programmer and reviewer.

Each is a thin layer: build a prompt from trusted context and delimited
untrusted data, call a provider through the router, then check the output
with deterministic code before anything is stored or sent for approval.
"""
