"""The app's manifests must agree with infra/platform.env, with the registered stacks, and with each other."""

import re

import pytest
import yaml

from sam_plat.platform import ROOT, get_platform

APP = ROOT / "infra" / "app"
WEB = ROOT / "sam_plat" / "web.py"
DOCKER = ROOT / "infra" / "docker"


def load_all(path):
    return [d for d in yaml.safe_load_all(path.read_text()) if d]


@pytest.fixture(scope="module")
def p():
    return get_platform()


@pytest.fixture(scope="module")
def objects():
    return {d["kind"]: d for f in APP.glob("*.yaml") if f.name != "kustomization.yaml" for d in load_all(f)}


def args_of(deployment):
    return dict(a.lstrip("-").split("=", 1) for a in deployment["spec"]["template"]["spec"]["containers"][0]["args"] if "=" in a)


def test_everything_lives_in_the_apps_namespace(p, objects):
    assert objects["Namespace"]["metadata"]["name"] == p.app_namespace
    for kind in ("PersistentVolumeClaim", "Deployment", "Service", "CronJob"):
        assert objects[kind]["metadata"]["namespace"] == p.app_namespace, kind


def test_the_service_exposes_the_platforms_app_port(p, objects):
    [port] = objects["Service"]["spec"]["ports"]
    assert port["port"] == int(p.app_port) and port["targetPort"] == "http"
    container = objects["Deployment"]["spec"]["template"]["spec"]["containers"][0]
    assert {"name": "http", "containerPort": 8000} in container["ports"]
    assert args_of(objects["Deployment"])["port"] == "8000"


def test_app_and_job_reach_the_zenml_server_by_its_service_name(p, objects):
    expected = f"http://zenml.{p.zenml_namespace}.svc.cluster.local:{p.zenml_port}"
    for pod in (objects["Deployment"]["spec"]["template"], objects["CronJob"]["spec"]["jobTemplate"]["spec"]["template"]):
        env = {e["name"]: e["value"] for e in pod["spec"]["containers"][0]["env"]}
        assert env["ZENML_STORE_URL"] == expected


def test_the_job_runs_on_the_registered_jobs_stack(p, objects):
    from sam_plat.pipelines import PIPELINES

    command = objects["CronJob"]["spec"]["jobTemplate"]["spec"]["template"]["spec"]["containers"][0]["command"]
    assert command[command.index("--stack") + 1] == p.stack_k8s_jobs
    assert command[2] in PIPELINES and (ROOT / command[command.index("--config") + 1]).exists()


def test_the_app_and_the_job_share_one_volume_and_agree_on_where_the_log_is(objects):
    """If these drifted apart, monitoring would read an empty folder and never say anything was wrong."""
    app_pod = objects["Deployment"]["spec"]["template"]["spec"]
    job_pod = objects["CronJob"]["spec"]["jobTemplate"]["spec"]["template"]["spec"]
    for pod in (app_pod, job_pod):
        assert pod["volumes"][0]["persistentVolumeClaim"]["claimName"] == objects["PersistentVolumeClaim"]["metadata"]["name"]
        assert pod["containers"][0]["volumeMounts"][0]["mountPath"] == "/data"
    job_command = job_pod["containers"][0]["command"]
    config = yaml.safe_load((ROOT / job_command[job_command.index("--config") + 1]).read_text())["parameters"]
    args = args_of(objects["Deployment"])
    assert config["monitor_dir"] == args["monitor"] and args["monitor"].startswith("/data/")
    assert args["feedback"].startswith("/data/")
    assert config["detector"] == args["detector"]  # the report is about the detector the app serves


def test_the_app_listens_where_a_container_can_be_reached(objects):
    assert args_of(objects["Deployment"])["host"] == "0.0.0.0"
    assert args_of(objects["Deployment"])["device"] == "cpu"


def test_app_and_job_use_the_one_image_the_deploy_script_substitutes(objects):
    images = {
        objects["Deployment"]["spec"]["template"]["spec"]["containers"][0]["image"],
        objects["CronJob"]["spec"]["jobTemplate"]["spec"]["template"]["spec"]["containers"][0]["image"],
    }
    assert images == {"sam-app:dev"}


def test_kustomization_lists_every_manifest():
    kust = yaml.safe_load((APP / "kustomization.yaml").read_text())
    assert set(kust["resources"]) == {f.name for f in APP.glob("*.yaml")} - {"kustomization.yaml"}


def test_the_image_gets_everything_the_app_and_job_run():
    """The build sends only what the allow-list names, so everything COPY'd must be on it."""
    dockerfile = (DOCKER / "Dockerfile.app").read_text()
    allowed = {line[1:] for line in (DOCKER / "Dockerfile.app.dockerignore").read_text().splitlines() if line.startswith("!")}
    copied = {src.rstrip("/").removeprefix("./") for src in re.findall(r"^COPY (?!--)(\S+(?: \S+)*?) \./?\S*$", dockerfile, re.M) for src in src.split()}
    assert {"pyproject.toml", "uv.lock", "run.py", "sam_plat", "configs", "infra/platform.env"} <= copied  # run.py reads platform.env
    assert {c for c in copied if c not in allowed and c.split("/")[0] not in allowed} == set()  # a file inside an allowed folder is allowed


def test_the_jobs_stack_is_registered_with_the_clusters_artifact_store(p):
    from infra.register_stack import cluster_stacks

    jobs = {t.value: name for t, name in cluster_stacks(p)[p.stack_k8s_jobs].items()}
    assert jobs == {"orchestrator": "default", "artifact_store": "sam-s3"}


def test_probes_and_metrics_scraping_point_at_routes_the_app_serves(objects):
    pod = objects["Deployment"]["spec"]["template"]
    container = pod["spec"]["containers"][0]
    paths = {name: container[name]["httpGet"]["path"] for name in ("startupProbe", "readinessProbe", "livenessProbe")}
    assert paths == {"startupProbe": "/readyz", "readinessProbe": "/readyz", "livenessProbe": "/healthz"}
    annotations = pod["metadata"]["annotations"]
    assert annotations["prometheus.io/scrape"] == "true" and annotations["prometheus.io/port"] == "8000"
    source = WEB.read_text()
    for path in {*paths.values(), annotations["prometheus.io/path"]}:
        assert f'@app.get("{path}")' in source, path
    assert {"name": "SAM_LOG_FORMAT", "value": "json"} in container["env"]
    assert container["livenessProbe"]["failureThreshold"] * container["livenessProbe"]["periodSeconds"] >= 90  # patient while torch holds the CPUs


def test_the_image_and_pods_do_not_run_as_root():
    dockerfile = (DOCKER / "Dockerfile.app").read_text()
    assert "USER 10001:10001" in dockerfile and "--uid 10001" in dockerfile and dockerfile.index("USER 10001") > dockerfile.index("COPY sam_plat")
    assert "HEALTHCHECK" in dockerfile and "/healthz" in dockerfile
    for name, pod in (
        ("app", load_all(APP / "app.yaml")[0]["spec"]["template"]),
        ("monitor", load_all(APP / "monitor.yaml")[0]["spec"]["jobTemplate"]["spec"]["template"]),
    ):
        context = pod["spec"]["securityContext"]
        assert context["runAsNonRoot"] is True and context["runAsUser"] == context["fsGroup"] == 10001, name
        assert context["seccompProfile"] == {"type": "RuntimeDefault"}, name
        container = pod["spec"]["containers"][0]["securityContext"]
        assert container["allowPrivilegeEscalation"] is False and container["capabilities"] == {"drop": ["ALL"]}, name
