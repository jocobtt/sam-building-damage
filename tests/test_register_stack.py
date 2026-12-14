"""Upserts must be idempotent: run twice, same end state."""

import sys

import pytest
from zenml.enums import StackComponentType as T

from sam_plat.platform import ROOT, get_platform

sys.path.insert(0, str(ROOT / "infra"))
import register_stack as rs  # noqa: E402


def test_cluster_specs_reference_secret_and_endpoints():
    p = get_platform()
    specs = {c.name: c for c in rs.cluster_components(p)}
    s3 = specs["sam-s3"].config
    assert s3["key"] == f"{{{{{p.s3_secret}.aws_access_key_id}}}}"
    assert s3["client_kwargs"]["endpoint_url"] == p.s3_endpoint
    assert specs["sam-mlflow"].config["tracking_uri"] == p.mlflow_uri
    assert specs["sam-k8s-orch"].config["kubernetes_namespace"] == p.runs_namespace
    for components in rs.cluster_stacks(p).values():
        assert set(components.values()) <= set(specs) | {"default"}  # the server's built-in local orchestrator, for in-pod jobs


def test_local_stack_needs_nothing_from_the_cluster():
    p = get_platform()
    specs = {c.name: c for c in rs.local_components(p)}
    assert specs["sam-mlflow-local"].config["tracking_uri"].startswith("sqlite:///")
    used = set(rs.local_stacks(p)[p.stack_local].values())
    assert used <= set(specs) | {"default"}
    assert not used & {c.name for c in rs.cluster_components(p)}


def test_token_is_optional_locally_and_required_on_the_cluster(zenml_client, monkeypatch):
    p = get_platform()
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(zenml_client, "get_secret", lambda *a, **k: (_ for _ in ()).throw(KeyError()))
    monkeypatch.setattr(rs.sys.stdin, "isatty", lambda: False)
    assert rs.hf_token_values(zenml_client, p, required=False) is None
    with pytest.raises(SystemExit):
        rs.hf_token_values(zenml_client, p, required=True)
    monkeypatch.setenv("HF_TOKEN", " abc ")
    assert rs.hf_token_values(zenml_client, p, required=True) == {"HF_TOKEN": "abc"}


def test_secret_upsert(zenml_client):
    assert rs.upsert_secret(zenml_client, "t-secret", {"A": "1"}) == "created"
    assert rs.upsert_secret(zenml_client, "t-secret", {"A": "2"}) == "updated"
    assert zenml_client.get_secret("t-secret").secret_values == {"A": "2"}


def test_component_and_stack_upsert(zenml_client):
    p = get_platform()
    specs = rs.local_components(p) + [c for c in rs.cluster_components(p) if c.name == "sam-s3"]
    assert [rs.upsert_component(zenml_client, c) for c in specs] == ["created"] * 2
    assert [rs.upsert_component(zenml_client, c) for c in specs] == ["updated"] * 2

    stack = rs.local_stacks(p)[p.stack_local]
    assert rs.upsert_stack(zenml_client, p.stack_local, stack) == "created"
    assert rs.upsert_stack(zenml_client, p.stack_local, stack) == "updated"
    model = zenml_client.get_stack(p.stack_local)
    assert model.components[T.EXPERIMENT_TRACKER][0].name == "sam-mlflow-local"


def test_flavor_mismatch_is_refused(zenml_client):
    bad = rs.Component(T.ORCHESTRATOR, "t-orch", "kubernetes", {})
    rs.upsert_component(zenml_client, rs.Component(T.ORCHESTRATOR, "t-orch", "local", {}))
    with pytest.raises(SystemExit, match="flavor"):
        rs.upsert_component(zenml_client, bad)
