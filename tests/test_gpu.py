"""The GPU and scale-to-zero manifests agree with each other and with the app: no GPU or cluster needed.

None of this has run on a GPU. These checks catch the mistakes that do not need one: a toleration that does not match the
NodePool's taint, a selector for a label nothing sets, a scaler watching a metric the app does not have, an overlay patch that
stopped applying after the base changed. docs/gpu.md lists what only a real GPU run can show.
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parent.parent
INFRA = ROOT / "infra"
NODEPOOL = INFRA / "aws" / "charts" / "karpenter-nodes" / "templates" / "nodepool-gpu.yaml"
DEVICE_PLUGIN = INFRA / "aws" / "gpu.tf"
DOCKERFILE = INFRA / "docker" / "Dockerfile.app"
kubectl = pytest.mark.skipif(shutil.which("kubectl") is None, reason="kubectl is not installed")


def render(directory: Path) -> list[dict]:
    out = subprocess.run(["kubectl", "kustomize", str(directory)], check=True, capture_output=True, text=True).stdout
    return [doc for doc in yaml.safe_load_all(out) if doc]


def the(docs: list[dict], kind: str, name: str) -> dict:
    (found,) = [d for d in docs if d["kind"] == kind and d["metadata"]["name"] == name]
    return found


def nodepool() -> dict:
    """The GPU NodePool, with the chart's `{{ }}` removed so it parses as YAML."""
    lines = [line for line in NODEPOOL.read_text().splitlines() if not line.lstrip().startswith("{{")]  # the `if` and `end`
    return yaml.safe_load(re.sub(r"\{\{[^}]*\}\}", "1", "\n".join(lines)))


@kubectl
def test_the_gpu_overlay_changes_what_it_means_to_and_nothing_else():
    base = the(render(INFRA / "app"), "Deployment", "sam-app")["spec"]["template"]["spec"]
    gpu = the(render(INFRA / "app-gpu"), "Deployment", "sam-app")["spec"]["template"]["spec"]
    (base_app,), (gpu_app,) = base["containers"], gpu["containers"]

    assert "--device=cpu" in base_app["args"] and "--device=cuda" in gpu_app["args"]
    queue = lambda args: [a for a in args if not a.startswith("--queue=")]  # noqa: E731  (the jobs component adds this one, tested in test_async.py)
    assert queue([a for a in gpu_app["args"] if a != "--device=cuda"]) == [a for a in base_app["args"] if a != "--device=cpu"]  # the models are the same
    assert gpu_app["resources"]["limits"]["nvidia.com/gpu"] == 1 and "nvidia.com/gpu" not in base_app["resources"]["limits"]
    assert gpu_app["resources"]["limits"]["memory"] == base_app["resources"]["limits"]["memory"]
    assert gpu_app["image"] == base_app["image"]  # infra/app.sh and CI put the real tag in the same place


@kubectl
def test_the_gpu_pod_can_land_on_the_gpu_pool_and_only_there():
    pool = nodepool()["spec"]["template"]
    pod = the(render(INFRA / "app-gpu"), "Deployment", "sam-app")["spec"]["template"]["spec"]

    assert pod["nodeSelector"].items() <= pool["metadata"]["labels"].items()  # a label the pool really puts on its nodes
    (taint,) = pool["spec"]["taints"]
    assert any(t["key"] == taint["key"] and t["effect"] == taint["effect"] and t.get("value") == taint["value"] for t in pod["tolerations"])


@kubectl
def test_one_gpu_means_the_update_strategy_must_stop_the_old_pod_first():
    # A rolling update starts the new pod before the old one ends: it would wait for a second GPU the pool may not be allowed to add.
    assert the(render(INFRA / "app-gpu"), "Deployment", "sam-app")["spec"]["strategy"]["type"] == "Recreate"


@kubectl
def test_the_scaler_scales_the_deployment_that_exists_on_a_metric_the_app_exports():
    docs = render(INFRA / "app-gpu")
    scaler = the(docs, "ScaledObject", "sam-app")
    target = the(docs, "Deployment", scaler["spec"]["scaleTargetRef"]["name"])
    assert scaler["metadata"]["namespace"] == target["metadata"]["namespace"]
    assert scaler["spec"]["minReplicaCount"] == 0 and scaler["spec"]["maxReplicaCount"] == 1  # one model, one accelerator

    kinds = {t["type"]: t["metadata"] for t in scaler["spec"]["triggers"] if t["type"] != "redis"}  # the queue's triggers: test_async.py
    assert set(kinds) == {"cron", "prometheus"}
    assert kinds["cron"]["start"] != kinds["cron"]["end"] and kinds["cron"]["desiredReplicas"] == "1"
    query = kinds["prometheus"]["query"]
    for metric in re.findall(r"\b(sam_[a-z_]+)\b", query):
        assert f'"{metric}"' in (ROOT / "sam_plat" / "web.py").read_text(), f"the scaler reads {metric}, which the app does not export"
    assert kinds["prometheus"]["activationThreshold"] == "0"  # any busy sample keeps the pod: threshold alone would not stop a scale-down


@kubectl
def test_the_autoscaler_is_only_in_overlays_that_ask_for_it():
    assert not [d for d in render(INFRA / "app") if d["kind"] == "ScaledObject"]  # the base must apply on a cluster without KEDA's CRDs


def test_the_device_plugin_selects_the_label_the_gpu_nodepool_sets():
    label = nodepool()["spec"]["template"]["metadata"]["labels"]
    text = DEVICE_PLUGIN.read_text()
    for key, value in label.items():
        assert f'"{key}" = "{value}"' in text, "the device plugin must run on the GPU pool's nodes (the chart's default selector matches none of them)"
    assert "affinity     = null" in text  # and drop the default affinity, which requires labels Node Feature Discovery would add


def test_the_alert_for_a_missing_target_knows_the_deployment_is_scaled_on_purpose():
    rules = yaml.safe_load((INFRA / "observability" / "rules" / "sam.rules.yaml").read_text())["groups"]
    (down,) = [r for g in rules for r in g["rules"] if r.get("alert") == "SamDown"]
    assert "kube_deployment_spec_replicas" in down["expr"] and "== 0" in down["expr"]
    deployment = yaml.safe_load((INFRA / "app" / "app.yaml").read_text().split("\n---\n")[0])
    assert f'namespace="{deployment["metadata"]["namespace"]}"' in down["expr"] and f'deployment="{deployment["metadata"]["name"]}"' in down["expr"]


def test_the_image_is_cpu_unless_a_cuda_build_is_asked_for():
    text = DOCKERFILE.read_text()
    assert "ARG TORCH_BACKEND=cpu" in text  # make deploy-app on a laptop must not pull CUDA
    assert "cu[0-9][0-9][0-9]" in text and "must be cpu or a CUDA tag" in text  # anything else is refused, not passed to a URL
    assert "-c /tmp/locked.txt" in text  # every package but torch stays at its locked version
    assert "--no-emit-package torch" in text and "--reinstall-package torch" in text


def test_the_local_keda_install_is_the_version_the_aws_layer_pins():
    pinned = re.search(r'variable "keda_chart_version".*?default\s*=\s*"([^"]+)"', (INFRA / "aws" / "variables.tf").read_text(), re.S).group(1)
    assert f"--version {pinned} " in (ROOT / "Makefile").read_text()
