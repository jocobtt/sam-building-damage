# The browser app and the monitoring job, in one image: the locked dependencies, then the project code.
# Built by infra/app.sh (`make deploy-app`). Unlike the pipeline-dependency image (Dockerfile), the code is
# baked in, because this one serves traffic and has nothing fetching it at start.
ARG PYTHON_VERSION=3.11
FROM python:${PYTHON_VERSION}-slim

# Keep the uv tag in step with the uv that writes uv.lock.
COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /usr/local/bin/uv

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    ZENML_ANALYTICS_OPT_IN=false \
    ZENML_CONFIG_PATH=/tmp/zenml \
    HF_HOME=/data/hf

WORKDIR /opt/project
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --no-cache

# Last, so a code change rebuilds only these layers.
COPY run.py ./
COPY sam_plat ./sam_plat
COPY configs ./configs
COPY infra/platform.env ./infra/platform.env

EXPOSE 8000
CMD ["python", "-m", "sam_plat.web", "--help"]
