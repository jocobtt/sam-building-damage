# The browser app and the monitoring job, in one image: the locked dependencies, then the project code.
# Built by infra/app.sh (`make deploy-app`). Unlike the pipeline-dependency image (Dockerfile), the code is
# baked in, because this one serves traffic and has nothing fetching it at start.
ARG PYTHON_VERSION=3.11

# The browser page: React, built once here so the image needs no Node at run time. `npm ci` installs exactly what
# frontend/package-lock.json says; the build type-checks first.
FROM node:22-slim AS ui
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --ignore-scripts --no-audit --no-fund
COPY frontend ./
RUN npm run build -- --outDir /ui/dist --emptyOutDir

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
    HF_HOME=/data/hf \
    HOME=/home/app

# Run as nobody in particular: the app has no login and reads untrusted images, so a bug in a decoder should not hand out root.
# The numeric id matters: Kubernetes can only check `runAsNonRoot` against a number.
RUN useradd --uid 10001 --create-home --home-dir /home/app --shell /usr/sbin/nologin app

WORKDIR /opt/project
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project --no-cache

# `cpu` (the default) keeps the lockfile's CPU-only torch. For a GPU node build with `--build-arg TORCH_BACKEND=cu132`:
# the same torch version from PyTorch's CUDA index, everything else held at its locked version. uv.lock itself is unchanged,
# so the CPU and GPU images differ in torch and its NVIDIA libraries only. The CUDA runtime comes in the wheels; the node
# supplies the driver, which must be new enough for the CUDA version named here (docs/gpu.md).
ARG TORCH_BACKEND=cpu
RUN case "$TORCH_BACKEND" in \
      cpu) ;; \
      cu[0-9][0-9][0-9]) \
        torch="$(python -c 'import importlib.metadata as m; print(m.version("torch").split("+")[0])')" \
        && uv export --frozen --no-dev --no-emit-project --no-hashes --no-emit-package torch --no-header -o /tmp/locked.txt \
        && uv pip install --python /opt/venv/bin/python --no-cache --reinstall-package torch \
             --index "https://download.pytorch.org/whl/${TORCH_BACKEND}" --index-strategy unsafe-best-match \
             -c /tmp/locked.txt "torch==${torch}+${TORCH_BACKEND}" \
        && python -c "import torch; assert torch.__version__ == '${torch}+${TORCH_BACKEND}' and torch.version.cuda, torch.__version__" ;; \
      *) echo "TORCH_BACKEND must be cpu or a CUDA tag such as cu132, not '$TORCH_BACKEND'" >&2; exit 1 ;; \
    esac

# Last, so a code change rebuilds only these layers.
COPY run.py ./
COPY sam_plat ./sam_plat
COPY --from=ui /ui/dist ./sam_plat/static
COPY configs ./configs
COPY infra/platform.env ./infra/platform.env

USER 10001:10001
EXPOSE 8000
# Liveness without curl (not in the slim image): /healthz answers without touching the model.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10m --retries=6 \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/healthz', timeout=4)"]
CMD ["python", "-m", "sam_plat.web", "--help"]
