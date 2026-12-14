"""Platform wiring shared by the CLI and infra/register_stack.py.

Everything environment-specific (hostnames, ports, names, versions) comes from
infra/platform.env so bash, Python and the manifests can't drift apart. This module
also decides the per-run settings (docker image, k8s resources, secrets) from the
active stack's orchestrator, so a run can't be submitted with the wrong config.
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parent.parent
PLATFORM_ENV = ROOT / "infra" / "platform.env"
PYPROJECT = ROOT / "pyproject.toml"
LOCAL_DIR = ROOT / ".local"  # local MLflow database; gitignored
LOCKFILE = ROOT / "uv.lock"
DOCKERFILE = ROOT / "infra" / "docker" / "Dockerfile"
DOCKERIGNORE = ROOT / "infra" / "docker" / "dockerignore"

_DEFAULT_EXPR = re.compile(r"^\$\{(\w+):-(.*)\}$")


def parse_env_file(path: Path, environ: Dict[str, str] | None = None) -> Dict[str, str]:
    """Parse KEY=VALUE lines, supporting `${VAR:-default}` and trailing `# comments`."""
    environ = os.environ if environ is None else environ
    values: Dict[str, str] = {}
    for raw in path.read_text().splitlines():
        line = raw.split(" #", 1)[0].strip()
        if not line or line.startswith("#"):
            continue
        key, _, value = line.partition("=")
        value = value.strip()
        if m := _DEFAULT_EXPR.match(value):
            value = environ.get(m.group(1)) or m.group(2)
        values[key.strip()] = value
    return values


@dataclass(frozen=True)
class Platform:
    env: Dict[str, str]

    def __getattr__(self, name: str) -> str:
        try:
            return self.env[name.upper()]
        except KeyError:
            raise AttributeError(f"{name.upper()} is not set in {PLATFORM_ENV}") from None

    @property
    def server_url(self) -> str:
        return f"http://{self.zenml_host}:{self.zenml_port}"

    @property
    def s3_endpoint(self) -> str:
        return f"http://{self.s3_host}:{self.s3_port}"

    @property
    def mlflow_uri(self) -> str:
        return f"http://{self.mlflow_host}:{self.mlflow_port}"

    @property
    def registry_uri(self) -> str:
        return f"localhost:{self.registry_port}"


@cache
def get_platform() -> Platform:
    return Platform(parse_env_file(PLATFORM_ENV))


def ensure_docker_host() -> None:
    """Point the docker SDK at Rancher Desktop's socket when the default one is absent."""
    rd_sock = Path.home() / ".rd" / "docker.sock"
    if "DOCKER_HOST" not in os.environ and not Path("/var/run/docker.sock").exists() and rd_sock.exists():
        os.environ["DOCKER_HOST"] = f"unix://{rd_sock}"


def lock_sha() -> str:
    """Fingerprint of the dependency set that goes into the image."""
    return hashlib.sha256(PYPROJECT.read_bytes() + LOCKFILE.read_bytes()).hexdigest()


def docker_settings() -> Any:
    from zenml.config import DockerSettings
    from zenml.config.docker_settings import DockerBuildConfig, DockerBuildOptions

    return DockerSettings(
        dockerfile=str(DOCKERFILE),
        build_context_root=str(ROOT),
        parent_image_build_config=DockerBuildConfig(
            dockerignore=str(DOCKERIGNORE),
            build_options=DockerBuildOptions(
                build_args={
                    # Same minor version as the client that submits the run.
                    "PYTHON_VERSION": f"{sys.version_info.major}.{sys.version_info.minor}",
                    "LOCK_SHA": lock_sha(),
                }
            ),
        ),
        # Everything is already installed from uv.lock (tests check the integrations
        # are in it), so ZenML must not install a second, re-resolved set on top.
        install_stack_requirements=False,
        python_package_installer="pip",  # nothing to install; skips ZenML's `pip install uv`
        environment={"PYTHONUNBUFFERED": "1"},  # also makes ZenML add its /app layer
    )


def run_options(orchestrator_flavor: str, with_hf_secret: bool = True) -> Dict[str, Any]:
    """Pipeline options that depend on where the run executes."""
    p = get_platform()
    settings: Dict[str, Any] = {}
    if orchestrator_flavor == "kubernetes":
        from zenml.integrations.kubernetes.flavors import KubernetesOrchestratorSettings
        from zenml.integrations.kubernetes.pod_settings import KubernetesPodSettings

        ensure_docker_host()
        settings["docker"] = docker_settings()
        settings["orchestrator.kubernetes"] = KubernetesOrchestratorSettings(
            pod_settings=KubernetesPodSettings(
                resources={"requests": {"cpu": "500m", "memory": "1Gi"}, "limits": {"memory": "6Gi"}},
            ),
        )
    # ZenML secret -> HF_TOKEN env var in every step. ZenML rejects a run that names a
    # secret which doesn't exist, and a token is only needed for gated datasets.
    return {"settings": settings, "secrets": [p.hf_secret] if with_hf_secret else []}
