# Dependency image for pipeline pods, installed straight from uv.lock (same versions,
# same per-package index, hash-checked). ZenML builds this, then adds its own thin
# layer on top; project code is fetched at run time, so code edits don't rebuild it.
ARG PYTHON_VERSION=3.11
FROM python:${PYTHON_VERSION}-slim

# Keep the uv tag in step with the uv that writes uv.lock.
COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /usr/local/bin/uv

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy

# Set by sam_plat/platform.py. It changes when dependencies change, which stops ZenML
# from reusing an image built from an older lockfile.
ARG LOCK_SHA
LABEL sam-plat.lock-sha="${LOCK_SHA}"

WORKDIR /opt/project
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --no-cache

ENV PATH="/opt/venv/bin:$PATH"
