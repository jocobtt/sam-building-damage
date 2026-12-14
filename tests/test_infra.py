"""The manifests must agree with infra/platform.env, since k8s YAML can't read it."""

import re

import pytest
import yaml

from sam_plat.platform import ROOT, get_platform

K8S = ROOT / "infra" / "k8s"


def load_all(path):
    return [d for d in yaml.safe_load_all(path.read_text()) if d]


@pytest.fixture(scope="module")
def p():
    return get_platform()


@pytest.fixture(scope="module")
def services():
    out = {}
    for f in ("seaweedfs.yaml", "mlflow.yaml"):
        for d in load_all(K8S / f):
            if d["kind"] == "Service":
                out[d["metadata"]["name"]] = d
    return out


def test_namespaces(p):
    names = {d["metadata"]["name"] for d in load_all(K8S / "namespaces.yaml")}
    assert names == {p.infra_namespace, p.zenml_namespace, p.runs_namespace}


def test_service_ports_and_namespaces(p, services):
    assert services["s3"]["metadata"]["namespace"] == p.infra_namespace
    assert services["s3"]["spec"]["ports"][0]["port"] == int(p.s3_port)
    assert services["mlflow"]["metadata"]["namespace"] == p.infra_namespace
    assert services["mlflow"]["spec"]["ports"][0]["port"] == int(p.mlflow_port)


def test_coredns_rewrites_cover_every_host(p):
    """Each platform host is rewritten to its Service, and the answer is mapped back."""
    rules = load_all(K8S / "coredns-custom.yaml")[0]["data"]["sam.override"]
    queries = re.findall(r"^\s*name regex (\S+) (\S+)$", rules, re.M)
    answers = re.findall(r"^\s*answer name (\S+) (\S+)$", rules, re.M)
    expected = {
        p.zenml_host: f"zenml.{p.zenml_namespace}.svc.cluster.local.",  # helm release `zenml`
        p.s3_host: f"s3.{p.infra_namespace}.svc.cluster.local.",
        p.mlflow_host: f"mlflow.{p.infra_namespace}.svc.cluster.local.",
    }
    assert len(queries) == len(answers) == len(expected)
    for host, target in expected.items():
        fqdn = host + "."
        assert [t for pat, t in queries if re.fullmatch(pat, fqdn)] == [target], host
        assert [h for pat, h in answers if re.fullmatch(pat, target)] == [fqdn], host
        # and nothing else gets caught by the rule
        assert not any(re.fullmatch(pat, "x" + fqdn) for pat, _ in queries)


def test_mlflow_allows_platform_host(p):
    dep = next(d for d in load_all(K8S / "mlflow.yaml") if d["kind"] == "Deployment")
    c = dep["spec"]["template"]["spec"]["containers"][0]
    assert f"--port={p.mlflow_port}" in c["command"]
    allowed = next(a for a in c["command"] if a.startswith("--allowed-hosts=")).split("=", 1)[1].split(",")
    assert {p.mlflow_host, f"{p.mlflow_host}:{p.mlflow_port}"} <= set(allowed)


def test_mlflow_image_matches_client():
    kust = yaml.safe_load((K8S / "kustomization.yaml").read_text())
    tag = next(i["newTag"] for i in kust["images"] if i["name"] == "ghcr.io/mlflow/mlflow")
    lock = (ROOT / "uv.lock").read_text()
    locked = re.search(r'name = "mlflow"\nversion = "([^"]+)"', lock).group(1)
    assert tag == f"v{locked}"


def test_kustomization_lists_every_manifest():
    kust = yaml.safe_load((K8S / "kustomization.yaml").read_text())
    on_disk = {f.name for f in K8S.glob("*.yaml")} - {"kustomization.yaml"}
    assert set(kust["resources"]) == on_disk
