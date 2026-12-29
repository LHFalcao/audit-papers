"""Rails for agent sessions: what a session may do, checked before every tool call.

A session is one run of Claude Code (the only harness this package starts: the coding agent's own program; the harness of a job in
a container is `agentjob.py`, `gridrun.HARNESS`) started by
this project for one role, in a working copy of its own. It reaches the project only through the
project's tools (see auditpapers.tools). Everything else it tries (reading a file,
editing one, running a command) is decided by the policy in this package, and the
decision is recorded whether it is yes or no.
"""
