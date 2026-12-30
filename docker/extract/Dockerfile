# The PDF reader, alone in a container: Poppler's pdftotext and nothing else.
# A PDF from outside is an untrusted file and this is the program that opens it, so it runs
# with no network, a read-only root, no capabilities and an unprivileged user (the flags
# are in src/auditpapers/pdf_reading.py). Ubuntu 22.04 ships Poppler 22.02, the version the
# extractor test of 2026-12-07 was run with.
# pdf_reading.command replaces the entry point with `timeout` and runs `sh -c` over four pdftotext
# calls, so the image must keep coreutils' timeout and sh; the ENTRYPOINT below serves a run by hand.
#   docker build -t auditpapers-extract:1 docker/extract
FROM ubuntu:22.04
RUN apt-get update \
    && apt-get install -y --no-install-recommends poppler-utils \
    && rm -rf /var/lib/apt/lists/*
USER 65534:65534
ENTRYPOINT ["pdftotext"]
