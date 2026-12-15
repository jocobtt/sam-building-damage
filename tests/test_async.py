"""The pieces of the jobs setup agree with each other and with the code: no cluster needed.

A queue key renamed in the code but not in the scaler, a gateway that points at a Service that is not there, a memory cap above
the pod's limit: each of these fails quietly in a cluster (jobs wait forever, the scaler never wakes anything). docs/jobs.md says what
has and has not been run for real.
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from sam_plat import jobs
from sam_plat.jobs_api import MAX_UPLOAD

ROOT = Path(__file__).parent.parent
INFRA = ROOT / "infra"
kubectl = pytest.mark.skipif(shutil.which("kubectl") is None, reason="kubectl is not installed")


def render(directory: str) -> list:
    out = subprocess.run(["kubectl", "kustomize", str(INFRA / directory)], check=True, capture_output=True, text=True).stdout
    return [doc for doc in yaml.safe_load_all(out) if doc]


def the(docs: list, kind: str, name: str) -> dict:
    (found,) = [d for d in docs if d["kind"] == kind and d["metadata"]["name"] == name]
    return found


def megabytes(quantity: str) -> int:
    return int(re.match(r"(\d+)(Mi|mb|Gi)", quantity).group(1)) * (1024 if quantity.endswith("Gi") else 1)


OVERLAYS = ["app-async", "app-gpu"]


@kubectl
@pytest.mark.parametrize("overlay", OVERLAYS)
def test_the_app_the_gateway_and_the_scaler_all_name_the_same_queue(overlay):
    docs = render(overlay)
    service = the(docs, "Service", "sam-queue")
    port = service["spec"]["ports"][0]["port"]
    url = f"redis://{service['metadata']['name']}:{port}/0"
    assert f"--queue={url}" in the(docs, "Deployment", "sam-app")["spec"]["template"]["spec"]["containers"][0]["args"]
    assert f"--queue={url}" in the(docs, "Deployment", "sam-gateway")["spec"]["template"]["spec"]["containers"][0]["args"]
    queue_pod = the(docs, "Deployment", "sam-queue")["spec"]["template"]
    assert all(queue_pod["metadata"]["labels"].get(k) == v for k, v in service["spec"]["selector"].items())

    redis = [t["metadata"] for t in the(docs, "ScaledObject", "sam-app")["spec"]["triggers"] if t["type"] == "redis"]
    assert {m["listName"] for m in redis} == {jobs.RedisQueue.QUEUE, jobs.RedisQueue.RUNNING_LIST}  # waiting jobs wake it; a running one keeps it
    namespace = service["metadata"]["namespace"]
    assert all(m["address"] == f"{service['metadata']['name']}.{namespace}.svc.cluster.local:{port}" for m in redis)
    assert all(m["activationListLength"] == "0" for m in redis)  # one waiting job is enough to start the app


@kubectl
@pytest.mark.parametrize("overlay", OVERLAYS)
def test_the_gateway_runs_the_gateway_and_is_wired_like_the_app(overlay):
    docs = render(overlay)
    gateway = the(docs, "Deployment", "sam-gateway")["spec"]["template"]
    app = the(docs, "Deployment", "sam-app")["spec"]["template"]
    (container,) = gateway["spec"]["containers"]
    assert container["command"] == ["python", "-m", "sam_plat.gateway"]
    assert container["image"] == app["spec"]["containers"][0]["image"]  # one image: infra/app.sh and CI put the real tag in both
    assert gateway["spec"]["securityContext"]["runAsNonRoot"] is True and container["securityContext"]["allowPrivilegeEscalation"] is False
    assert {p["name"] for p in container["ports"]} >= {"http"} and container["readinessProbe"]["httpGet"]["path"] == "/readyz" and container["livenessProbe"]["httpGet"]["path"] == "/healthz"
    # an upload is held whole while it is checked and queued
    assert megabytes(container["resources"]["limits"]["memory"]) >= 4 * (MAX_UPLOAD // 2**20)
    service = the(docs, "Service", "sam-gateway")["spec"]
    assert all(gateway["metadata"]["labels"].get(k) == v for k, v in service["selector"].items())


@kubectl
@pytest.mark.parametrize("overlay", OVERLAYS)
def test_the_queue_is_capped_below_its_limit_and_refuses_instead_of_evicting(overlay):
    pod = the(render(overlay), "Deployment", "sam-queue")["spec"]["template"]["spec"]
    (container,) = pod["containers"]
    args = container["args"]
    assert ":latest" not in container["image"] and ":" in container["image"]  # a pinned tag
    assert args[args.index("--maxmemory-policy") + 1] == "noeviction"  # a full queue refuses a job; it never drops one that is waiting
    assert args[args.index("--appendonly") + 1] == "yes"  # waiting jobs survive a restart of the queue
    assert megabytes(args[args.index("--maxmemory") + 1]) < megabytes(container["resources"]["limits"]["memory"])
    assert pod["securityContext"]["runAsNonRoot"] is True


@kubectl
@pytest.mark.parametrize("overlay", OVERLAYS)
def test_scaling_down_leaves_time_for_the_job_in_hand(overlay):
    pod = the(render(overlay), "Deployment", "sam-app")["spec"]["template"]["spec"]
    assert pod["terminationGracePeriodSeconds"] >= 120  # longer than a real image takes alone on the CPU, with room for a queue ahead of it


@kubectl
def test_the_plain_app_has_no_queue_and_the_async_overlay_is_the_only_one_that_exposes_the_gateway_locally():
    plain = render("app")
    assert not [d for d in plain if d["metadata"]["name"] in ("sam-queue", "sam-gateway")]
    assert "--queue" not in " ".join(the(plain, "Deployment", "sam-app")["spec"]["template"]["spec"]["containers"][0]["args"])
    assert the(render("app-async"), "Service", "sam-gateway")["spec"]["type"] == "LoadBalancer"  # Rancher Desktop: localhost only
    assert "type" not in the(render("app-gpu"), "Service", "sam-gateway")["spec"]  # on a real cluster nothing is put on the internet for it


def test_the_deploy_script_can_deploy_and_remove_the_job_pieces():
    script = (INFRA / "app.sh").read_text()
    assert 'overlay="${APP_OVERLAY:-app}"' in script
    for name in ("deploy/sam-gateway", "deploy/sam-queue", "scaledobject/sam-app"):
        assert name in script
    assert "GATEWAY_PORT" in (INFRA / "platform.env").read_text()
