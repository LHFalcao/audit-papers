# The image an agent session runs in: Claude Code and git, and nothing of this project.
# The policy, the records and the project's tools stay on the host, behind the session
# service (src/auditpapers/session/service.py), reached over HTTP with a per-session ticket.
#
#   docker build -t auditpapers-session:1 docker/session
#
# STATUS: written from the documentation; see README for what has been run.
FROM node:22-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Pinned: a session must not start under a harness version nobody tried.
ARG CLAUDE_CODE_VERSION=2.1.337
RUN npm install -g @anthropic-ai/claude-code@${CLAUDE_CODE_VERSION} && npm cache clean --force

# The way out of a closed session network, and a probe of what a container reaches. Owned
# by root: the session's user can read them and cannot change them.
COPY proxy.js reach.js /opt/auditpapers/

# /work is the session's working copy (mounted), /control its settings (mounted read-only).
RUN useradd --uid 10001 --create-home --home-dir /agent agent \
    && mkdir /work /control && chown agent /work \
    && git config --system --add safe.directory /work

ENV HOME=/agent \
    DISABLE_AUTOUPDATER=1
USER agent
WORKDIR /work
