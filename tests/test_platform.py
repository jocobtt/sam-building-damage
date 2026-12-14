import tomllib

from sam_plat import platform as plat


def test_parse_env_file_defaults_overrides_and_comments(tmp_path):
    f = tmp_path / "x.env"
    f.write_text("# header\nA=1\nB=${B_ENV:-fallback}\nC=3        # trailing comment\n\n")
    assert plat.parse_env_file(f, environ={}) == {"A": "1", "B": "fallback", "C": "3"}
    assert plat.parse_env_file(f, environ={"B_ENV": "set"})["B"] == "set"


def test_platform_urls():
    p = plat.get_platform()
    assert p.server_url == f"http://{p.zenml_host}:{p.zenml_port}"
    assert p.s3_endpoint.startswith("http://") and p.mlflow_uri.startswith("http://")
    assert p.registry_uri == f"localhost:{p.registry_port}"


def test_zenml_pin_matches_platform_version():
    deps = tomllib.loads(plat.PYPROJECT.read_text())["project"]["dependencies"]
    assert f"zenml[server]=={plat.get_platform().zenml_version}" in deps


def test_local_run_options_have_no_image_settings():
    opts = plat.run_options("local")
    assert opts["settings"] == {}
    assert opts["secrets"] == [plat.get_platform().hf_secret]
    assert plat.run_options("local", with_hf_secret=False)["secrets"] == []


def test_k8s_run_options():
    opts = plat.run_options("kubernetes")
    docker = opts["settings"]["docker"]
    assert docker.dockerfile == str(plat.DOCKERFILE)
    assert docker.install_stack_requirements is False
    assert docker.pyproject_path is None and docker.requirements is None
    k8s = opts["settings"]["orchestrator.kubernetes"]
    assert k8s.pod_settings.resources["limits"]["memory"] == "6Gi"


def test_dependency_change_forces_a_new_image(tmp_path, monkeypatch):
    """ZenML reuses images when settings and Dockerfile match, so the lock hash must be in them."""
    before = plat.docker_settings().model_dump_json()
    changed = tmp_path / "uv.lock"
    changed.write_bytes(plat.LOCKFILE.read_bytes() + b"\n# changed\n")
    monkeypatch.setattr(plat, "LOCKFILE", changed)
    assert plat.docker_settings().model_dump_json() != before
