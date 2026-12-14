"""What goes into the pipeline image, checked without a Docker daemon."""

import os
import re
import subprocess
import tomllib
from unittest.mock import MagicMock

from zenml.image_builders import BuildContext
from zenml.integrations.registry import integration_registry
from zenml.utils.pipeline_docker_image_builder import PipelineDockerImageBuilder

from sam_plat import platform as plat


def test_zenml_builds_from_the_lockfile_only():
    """Run ZenML's real builder with a fake daemon and inspect both layers it produces."""
    builds = []

    def fake_build(image_name, build_context, **kwargs):
        files = build_context.get_files()
        dockerfile = open(files["Dockerfile"]).read() if "Dockerfile" in files else None
        extra = getattr(build_context, "_extra_files", {})
        builds.append((image_name, set(files) | set(extra), dockerfile or extra.get("Dockerfile")))
        return image_name

    stack = MagicMock()
    stack.image_builder.build_context_class = BuildContext
    stack.image_builder.is_building_locally = True
    stack.image_builder.build.side_effect = fake_build
    stack.container_registry.config.uri = plat.get_platform().registry_uri
    stack.container_registry.config.default_repository = None

    PipelineDockerImageBuilder().build_docker_image(
        docker_settings=plat.docker_settings(), tag="t", stack=stack, include_files=False
    )

    (base_name, base_files, base_dockerfile), (final_name, _, final_dockerfile) = builds
    assert {"Dockerfile", "pyproject.toml", "uv.lock"} <= base_files
    assert not any(f.startswith((".venv", ".git/", "sam_plat", "infra")) for f in base_files)
    assert "uv sync --frozen --no-dev" in base_dockerfile
    assert final_dockerfile.startswith(f"FROM {base_name}\nWORKDIR /app")
    assert not re.search(r"(pip|uv)( pip)? install", final_dockerfile)
    assert final_name.startswith(plat.get_platform().registry_uri)


def test_dockerfile_sync_command_works_with_only_the_copied_files(tmp_path):
    """The Dockerfile copies two files; `uv sync --frozen` must need nothing else."""
    for name in ("pyproject.toml", "uv.lock"):
        (tmp_path / name).write_bytes((plat.ROOT / name).read_bytes())
    subprocess.run(
        ["uv", "sync", "--frozen", "--no-dev", "--no-install-project", "--quiet"],
        cwd=tmp_path,
        check=True,
        env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(tmp_path / "venv")},
    )


def test_stack_integration_requirements_are_project_dependencies():
    """ZenML no longer installs these into the image, so uv.lock has to carry them."""
    project = tomllib.loads(plat.PYPROJECT.read_text())["project"]["dependencies"]
    name = lambda spec: re.match(r"[A-Za-z0-9_.-]+", spec).group(0).lower()  # noqa: E731
    locked = set(re.findall(r'^name = "([^"]+)"', plat.LOCKFILE.read_text(), re.M))
    declared = {name(d) for d in project}
    for integration in ("kubernetes", "s3", "mlflow"):
        for requirement in integration_registry.integrations[integration].get_requirements():
            package = name(requirement)
            assert package in locked, f"{integration} needs {requirement}"
            assert package in declared | {"numpy", "jinja2"}, f"declare {requirement} in pyproject.toml"


def test_uv_version_in_dockerfile_can_read_the_lock():
    tag = re.search(r"ghcr\.io/astral-sh/uv:(\S+)", plat.DOCKERFILE.read_text()).group(1)
    local = subprocess.run(["uv", "--version"], capture_output=True, text=True, check=True).stdout.split()[1]
    assert tag.split(".")[:2] == local.split(".")[:2], f"Dockerfile uses uv {tag}, lockfile written by {local}"
