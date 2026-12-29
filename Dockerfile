# Disposable CPU image for the pilot and for sandboxed runs.
# Jobs started by the code (executors/local_docker.build_command) run as user 65534 with their
# own entry point; USER runner and the ENTRYPOINT below serve `docker run <image> pilot run --smoke`.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AUDITPAPERS_HOME=/work/var \
    AUDITPAPERS_DB_URL=sqlite:////work/var/auditpapers.sqlite

RUN pip install --no-cache-dir uv==0.13.15

WORKDIR /app
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY src ./src
COPY protocols ./protocols
COPY benchmarks ./benchmarks
COPY uv.lock ./
# No extra is asked for, so pytest, ruff and bandit are absent for that reason; --no-dev has
# nothing to drop while the project has no dependency group.
RUN uv sync --locked --no-dev
ENV PATH="/app/.venv/bin:$PATH"

RUN useradd --uid 10001 --create-home runner && mkdir -p /work/var && chown -R runner /work
USER runner
WORKDIR /app

ENTRYPOINT ["auditpapers"]
CMD ["--help"]
