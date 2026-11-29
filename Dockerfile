# NOT VERIFIED: this file was written without Docker available and has never been built.
# Disposable CPU image for the pilot and for sandboxed runs.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AUDITPAPERS_HOME=/work/var \
    AUDITPAPERS_DB_URL=sqlite:////work/var/auditpapers.sqlite

RUN pip install --no-cache-dir uv

WORKDIR /app
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY src ./src
COPY protocols ./protocols
COPY benchmarks ./benchmarks
RUN uv pip install --system --no-cache .

RUN useradd --uid 10001 --create-home runner && mkdir -p /work/var && chown -R runner /work
USER runner
WORKDIR /work

ENTRYPOINT ["auditpapers"]
CMD ["--help"]
