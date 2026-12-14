"""infra/aws, checked without OpenTofu, AWS, or a network. `tofu validate` and `tofu test` (run in CI) do the real work;
these keep the things a reader would otherwise have to take on trust: no account ids, pinned versions, documented inputs."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parent.parent
AWS = ROOT / "infra" / "aws"
TF = sorted(AWS.glob("*.tf"))


def text(*names):
    return "\n".join((AWS / n).read_text() for n in names)


def test_the_stack_names_no_account_and_no_secret():
    for path in [*TF, *AWS.glob("*.example"), *AWS.glob("tests/*.hcl"), *AWS.glob("charts/**/*.yaml")]:
        body = path.read_text()
        accounts = re.findall(r"(?<![\d-])\d{12}(?![\d-])", body)
        assert not accounts or path.suffix == ".hcl" and set(accounts) <= {"123456789012", "000000000000"}, (path.name, accounts)  # the test's mock account
        assert not re.search(r"AKIA[0-9A-Z]{16}|aws_secret_access_key|hf_[A-Za-z0-9]{20}", body), path.name
    assert "rhel" not in text(*[p.name for p in TF]).lower()


def test_modules_and_providers_are_pinned():
    body = text(*[p.name for p in TF])
    for source, version in re.findall(r'source\s*=\s*"([^"]+)"\s*\n\s*version\s*=\s*"([^"]+)"', body):
        if source.startswith(("terraform-aws-modules", "oci:")):
            assert re.fullmatch(r"\d+\.\d+\.\d+", version), (source, version)  # exact, not a range
    assert re.search(r'required_providers', body) and 'version = "~> 6.0"' in body
    assert (AWS / ".terraform.lock.hcl").exists(), "commit the lock file: it records the provider hashes"


def test_every_variable_and_output_is_documented():
    for name in ("variables.tf", "outputs.tf"):
        blocks = re.findall(r'^(?:variable|output) "(\w+)" \{(.*?)^\}', (AWS / name).read_text(), re.M | re.S)
        assert blocks
        assert [n for n, b in blocks if "description" not in b] == []


def test_the_open_internet_is_not_an_allowed_api_source_and_has_no_default():
    block = re.search(r'variable "api_allowed_cidrs" \{(.*?)^\}', (AWS / "variables.tf").read_text(), re.M | re.S).group(1)
    assert not re.search(r"^\s*default\s*=", block, re.M) and "0.0.0.0/0" in block and "validation" in block


def test_the_example_files_are_examples():
    example = (AWS / "terraform.tfvars.example").read_text()
    assert "example.com" in example and "203.0.113." in example  # documentation addresses, not yours
    assert not (AWS / "terraform.tfvars").exists() and not (AWS / "backend.tf").exists()
    ignored = (ROOT / ".gitignore").read_text()
    for pattern in (".terraform/", "*.tfstate", "*.tfvars"):
        assert pattern in ignored


def test_the_values_karpenter_tf_passes_exist_in_the_node_chart():
    values = yaml.safe_load((AWS / "charts" / "karpenter-nodes" / "values.yaml").read_text())
    passed = re.search(r"karpenter_nodes.*?values = \[yamlencode\(\{(.*?)\}\)\]", (AWS / "karpenter.tf").read_text(), re.S).group(1)
    for key in re.findall(r"^\s{4}(\w+)\s*=", passed, re.M):
        assert key in values, key
    assert {"cpuLimit"} <= set(values["cpuPool"]) and {"enabled", "gpuLimit"} <= set(values["gpuPool"])


@pytest.mark.skipif(not shutil.which("helm"), reason="helm not installed")
def test_the_node_chart_renders_both_pools_and_every_pool_has_a_ceiling():
    def render(*sets):
        out = subprocess.run(["helm", "template", "t", str(AWS / "charts" / "karpenter-nodes"), *sets], capture_output=True, text=True, check=True).stdout
        return [d for d in yaml.safe_load_all(out) if d]

    kinds = [(d["kind"], d["metadata"]["name"]) for d in render()]
    assert kinds == [("EC2NodeClass", "default"), ("NodePool", "cpu")]
    both = render("--set", "gpuPool.enabled=true")
    pools = [d for d in both if d["kind"] == "NodePool"]
    assert len(pools) == 2 and all(p["spec"]["limits"] for p in pools)  # no pool can scale without bound
    node_class = next(d for d in both if d["kind"] == "EC2NodeClass")
    assert node_class["spec"]["metadataOptions"]["httpTokens"] == "required"
    assert node_class["spec"]["blockDeviceMappings"][0]["ebs"]["encrypted"] is True
    gpu = next(p for p in pools if p["metadata"]["name"] == "gpu")
    assert gpu["spec"]["template"]["spec"]["taints"][0]["key"] == "nvidia.com/gpu"
    assert gpu["spec"]["template"]["spec"]["requirements"][2]["values"] == ["on-demand"]
