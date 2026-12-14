"""Register this project's ZenML stacks. Idempotent: creates what is missing, updates the rest.

    uv run python infra/register_stack.py            # or: make stack      (no cluster needed)
    uv run python infra/register_stack.py --cluster  # or: make stack-k8s  (after make up)

  sam-local  everything on this Mac: local orchestrator + artifact store, MLflow in .local/
  sam-k8s    pods on the cluster, with its ZenML server, S3, MLflow and image registry

The two live in different ZenML stores. --cluster logs the client in to the cluster's
server; `uv run zenml logout` switches back to the local one.
"""

from __future__ import annotations

import argparse
import base64
import getpass
import os
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, NamedTuple

from sam_plat.platform import LOCAL_DIR, ROOT, Platform, get_platform

if TYPE_CHECKING:
    from zenml.client import Client
    from zenml.enums import StackComponentType


class Component(NamedTuple):
    type: "StackComponentType"
    name: str
    flavor: str
    config: Dict[str, Any]


def local_components(p: Platform) -> List[Component]:
    """sam-local also uses ZenML's built-in `default` orchestrator and artifact store."""
    from zenml.enums import StackComponentType as T

    return [
        Component(T.EXPERIMENT_TRACKER, "sam-mlflow-local", "mlflow", {
            "tracking_uri": f"sqlite:///{LOCAL_DIR / 'mlflow.db'}",
        }),
    ]


def cluster_components(p: Platform) -> List[Component]:
    from zenml.enums import StackComponentType as T

    return [
        Component(T.ARTIFACT_STORE, "sam-s3", "s3", {
            "path": f"s3://{p.s3_bucket}",
            "key": f"{{{{{p.s3_secret}.aws_access_key_id}}}}",
            "secret": f"{{{{{p.s3_secret}.aws_secret_access_key}}}}",
            "client_kwargs": {"endpoint_url": p.s3_endpoint, "region_name": "us-east-1"},
            "config_kwargs": {"s3": {"addressing_style": "path"}},
        }),
        # The in-cluster MLflow has no auth, but ZenML requires exactly one auth method
        # for a remote URI; MLflow ignores the placeholder bearer token.
        Component(T.EXPERIMENT_TRACKER, "sam-mlflow", "mlflow", {
            "tracking_uri": p.mlflow_uri,
            "tracking_token": "unused-no-auth",
        }),
        Component(T.ORCHESTRATOR, "sam-k8s-orch", "kubernetes", {
            "kubernetes_context": p.kube_context,
            "kubernetes_namespace": p.runs_namespace,
            # localhost:5001 looks "local" to ZenML, but on Rancher Desktop the cluster
            # pulls from the same docker daemon, so the check doesn't apply.
            "skip_local_validations": True,
        }),
        Component(T.CONTAINER_REGISTRY, "sam-registry", "default", {"uri": p.registry_uri}),
        Component(T.IMAGE_BUILDER, "sam-docker", "local", {}),
    ]


def local_stacks(p: Platform) -> Dict[str, Dict["StackComponentType", str]]:
    from zenml.enums import StackComponentType as T

    return {
        p.stack_local: {
            T.ORCHESTRATOR: "default",
            T.ARTIFACT_STORE: "default",
            T.EXPERIMENT_TRACKER: "sam-mlflow-local",
        }
    }


def cluster_stacks(p: Platform) -> Dict[str, Dict["StackComponentType", str]]:
    from zenml.enums import StackComponentType as T

    return {
        p.stack_k8s: {
            T.ORCHESTRATOR: "sam-k8s-orch",
            T.ARTIFACT_STORE: "sam-s3",
            T.EXPERIMENT_TRACKER: "sam-mlflow",
            T.CONTAINER_REGISTRY: "sam-registry",
            T.IMAGE_BUILDER: "sam-docker",
        },
        # For jobs that run a pipeline inside their own pod (the monitor CronJob): the server's built-in local
        # orchestrator, so no further pods, with artifacts in the cluster's S3 like every other run.
        p.stack_k8s_jobs: {
            T.ORCHESTRATOR: "default",
            T.ARTIFACT_STORE: "sam-s3",
        },
    }


def register(client: "Client", components: List[Component], stacks: Dict[str, Dict]) -> None:
    print("==> components")
    for c in components:
        print(f"  {c.type.value:<20} {c.name:<18} {upsert_component(client, c)}")
    print("==> stacks")
    for name, parts in stacks.items():
        print(f"  {name:<10} {upsert_stack(client, name, parts)}")


# --- idempotent upserts -------------------------------------------------------------


def upsert_secret(client: "Client", name: str, values: Dict[str, str]) -> str:
    try:
        client.get_secret(name, allow_partial_name_match=False)
    except KeyError:
        client.create_secret(name, values=values)
        return "created"
    client.update_secret(name, add_or_update_values=values)
    return "updated"


def upsert_component(client: "Client", c: Component) -> str:
    try:
        existing = client.get_stack_component(c.type, c.name, allow_name_prefix_match=False)
    except KeyError:
        client.create_stack_component(c.name, c.flavor, c.type, configuration=c.config)
        return "created"
    if existing.flavor_name != c.flavor:
        raise SystemExit(
            f"{c.type.value} '{c.name}' has flavor '{existing.flavor_name}', expected "
            f"'{c.flavor}'. Delete it (zenml {c.type.value.replace('_', '-')} delete {c.name}) and re-run."
        )
    if c.config:
        client.update_stack_component(c.name, c.type, configuration=c.config)
    return "updated"


def upsert_stack(client: "Client", name: str, components: Dict["StackComponentType", str]) -> str:
    try:
        client.get_stack(name, allow_name_prefix_match=False)
    except KeyError:
        client.create_stack(name, components=components)
        return "created"
    client.update_stack(name, component_updates=components)
    return "updated"


# --- platform steps -----------------------------------------------------------------


def check_reachable(url: str) -> None:
    try:
        urllib.request.urlopen(url, timeout=5)
    except OSError as e:
        raise SystemExit(f"{url} not reachable ({e}). Run `make up` and add the /etc/hosts line it prints.")


def zenml_cli(*args: str) -> None:
    subprocess.run([str(Path(sys.executable).with_name("zenml")), *args], cwd=ROOT, check=True)


def connect_cluster(url: str) -> None:
    """Point this machine's ZenML client at the cluster's server.

    The cluster runs with NO_AUTH (a local learning cluster), and `zenml login` can't talk to that: it
    insists on the browser device flow, which a no-auth server refuses ("Device authorization is not
    supported"). So connect to it directly. Any other kind of server still goes through `zenml login`.
    """
    import json

    with urllib.request.urlopen(f"{url}/api/v1/info", timeout=10) as response:
        scheme = json.load(response).get("auth_scheme")
    if scheme != "NO_AUTH":
        zenml_cli("login", url)
        return
    from zenml.config.global_config import GlobalConfiguration
    from zenml.zen_stores.rest_zen_store import RestZenStoreConfiguration

    GlobalConfiguration().set_store(RestZenStoreConfiguration(url=url))


def init_repository() -> None:
    """Mark the project root, so ZenML keeps the active stack per project."""
    if not (ROOT / ".zen").exists():
        zenml_cli("init")


def read_s3_creds(p: Platform) -> Dict[str, str]:
    from kubernetes import client as k8s, config

    config.load_kube_config(context=p.kube_context)
    data = k8s.CoreV1Api().read_namespaced_secret("s3-creds", p.infra_namespace).data
    return {k: base64.b64decode(data[k]).decode() for k in ("access_key", "secret_key")}


def ensure_bucket(p: Platform, creds: Dict[str, str]) -> str:
    import boto3
    from botocore.config import Config

    s3 = boto3.client(
        "s3",
        endpoint_url=p.s3_endpoint,
        region_name="us-east-1",
        aws_access_key_id=creds["access_key"],
        aws_secret_access_key=creds["secret_key"],
        config=Config(s3={"addressing_style": "path"}),
    )
    if p.s3_bucket in {b["Name"] for b in s3.list_buckets().get("Buckets", [])}:
        return "exists"
    s3.create_bucket(Bucket=p.s3_bucket)
    return "created"


def hf_token_values(client: "Client", p: Platform, required: bool) -> Dict[str, str] | None:
    """HF token from $HF_TOKEN or a prompt; None to leave things as they are."""
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        try:
            client.get_secret(p.hf_secret, allow_partial_name_match=False)
            return None
        except KeyError:
            pass
        if sys.stdin.isatty():
            skip = "" if required else ", or Enter to skip (only gated datasets need one)"
            token = getpass.getpass(f"Hugging Face token (create a fresh read-only one for this){skip}: ").strip()
    if not token:
        if required:
            raise SystemExit("a Hugging Face token is needed: set HF_TOKEN or run this in a terminal")
        return None
    return {"HF_TOKEN": token}


def put_hf_secret(client: "Client", p: Platform, required: bool) -> None:
    values = hf_token_values(client, p, required)
    if values:
        print(f"  {p.hf_secret}: {upsert_secret(client, p.hf_secret, values)}")
        return
    try:
        client.get_secret(p.hf_secret, allow_partial_name_match=False)
        print(f"  {p.hf_secret}: kept (set HF_TOKEN to rotate it)")
    except KeyError:
        print(f"  {p.hf_secret}: skipped, no token (only gated datasets need one: re-run with HF_TOKEN set)")


def setup_local(p: Platform) -> None:
    from zenml.client import Client

    client = Client()
    if not client.zen_store.is_local_store():
        raise SystemExit("ZenML is connected to a remote server. Run `uv run zenml logout` first.")
    LOCAL_DIR.mkdir(exist_ok=True)

    print("==> secrets")
    put_hf_secret(client, p, required=False)
    register(client, local_components(p), local_stacks(p))
    client.activate_stack(p.stack_local)
    print(f"\nActive stack: {p.stack_local}. Next: make smoke-local, then make train-local")


def setup_cluster(p: Platform) -> None:
    check_reachable(f"{p.server_url}/health")
    check_reachable(f"{p.mlflow_uri}/health")
    print(f"==> login {p.server_url}")
    connect_cluster(p.server_url)

    from zenml.client import Client

    client = Client()

    print("==> secrets")
    creds = read_s3_creds(p)
    s3_values = {"aws_access_key_id": creds["access_key"], "aws_secret_access_key": creds["secret_key"]}
    print(f"  {p.s3_secret}: {upsert_secret(client, p.s3_secret, s3_values)}")
    put_hf_secret(client, p, required=False)  # only gated datasets need it; add one later with HF_TOKEN=... make stack-k8s

    print(f"==> bucket s3://{p.s3_bucket}: {ensure_bucket(p, creds)}")
    register(client, cluster_components(p), cluster_stacks(p))
    client.activate_stack(p.stack_k8s)
    print(f"\nActive stack: {p.stack_k8s}. Next: make smoke-k8s. Back to local: uv run zenml logout")


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Register the project's ZenML stacks.")
    parser.add_argument("--cluster", action="store_true", help="set up sam-k8s on the cluster's ZenML server")
    args = parser.parse_args(argv)

    init_repository()
    (setup_cluster if args.cluster else setup_local)(get_platform())


if __name__ == "__main__":
    main()
