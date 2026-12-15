"""The alerts, recording rules and dashboard agree with the app they watch, and with each other.

promtool (when installed; CI and `make obs-test-cluster` run it from the Prometheus image) checks the PromQL and runs the unit tests in infra/observability/tests. These checks
need nothing installed: they read what the app really exposes and fail if a rule or a panel asks for a metric, a label, a stage or
a route that does not exist, which is the usual way monitoring rots (the app is renamed, the alert never fires again).
"""

import importlib.util
import json
import re
import shutil
import subprocess
import time
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from sam_plat import jobs, web
from sam_plat.feedback import Store

from tests.test_web import photo, png, segmenter  # noqa: F401  (the fixture)
from tests.test_web_ops import INFO, client, scrape  # noqa: F401  (fixtures and helper)

ROOT = Path(__file__).parent.parent
OBS = ROOT / "infra" / "observability"
RULES = OBS / "rules" / "sam.rules.yaml"
DASHBOARD = OBS / "dashboards" / "sam-overview.json"
RUNBOOK = ROOT / "docs" / "runbook.md"

SELECTOR = re.compile(r'\b(sam_[a-z_]+)\{((?:[^}"]|"(?:[^"\\]|\\.)*")*)\}')
MATCHER = re.compile(r'(\w+)\s*(=~|!~|!=|=)\s*"((?:[^"\\]|\\.)*)"')
BARE = re.compile(r"\b(sam_[a-z_]+)\b(?!:)")
EXTERNAL = {"job"}  # labels the scrape adds


def rule_list():
    groups = yaml.safe_load(RULES.read_text())["groups"]
    return [rule for group in groups for rule in group["rules"]]


def alerts():
    return [rule for rule in rule_list() if "alert" in rule]


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dashboard():
    return json.loads(DASHBOARD.read_text())


def expressions():
    """(where, expr) for every rule and every dashboard target."""
    found = [(rule.get("alert") or rule["record"], rule["expr"]) for rule in rule_list()]
    for panel in dashboard()["panels"]:
        found += [(f'panel "{panel["title"]}"', t["expr"]) for t in panel.get("targets", [])]
    found += [("annotation", a["expr"]) for a in dashboard()["annotations"]["list"]]
    return found


def scrape_jobs(segmenter, tmp_path):  # noqa: F811
    """The metrics (and routes) of the app as a job worker that also serves the job routes: after one job done and one failed."""
    queue = jobs.MemoryQueue()
    with TestClient(web.create_app(segmenter, INFO, feedback=Store(tmp_path / "jobs"), queue=queue, serve_jobs=True)) as worker:
        ids = [worker.post("/api/jobs", content=png(photo(120, 120))).json()["id"], queue.submit(b"not an image at all")]
        deadline = time.time() + 60
        while any(worker.get(f"/api/jobs/{i}").json()["state"] not in ("done", "failed") for i in ids) and time.time() < deadline:
            time.sleep(0.05)
        return scrape(worker), {route.path for route in worker.app.routes}


@pytest.fixture()
def exposed(client, segmenter, tmp_path):  # noqa: F811
    """What a Prometheus would see after the app has done each kind of work once: family -> label name -> values.

    The browser's work and the job worker's (and the gateway's routes and gauges, which the worker serves in this mode) are both read.
    """
    key = client.post("/api/analyze", content=png(photo(300, 200))).json()["id"]
    client.post(f"/api/analyze/{key}/review", json={"threshold": 0.4})
    client.post("/api/analyze", content=b"not an image")
    job_text, job_routes = scrape_jobs(segmenter, tmp_path)
    text = scrape(client) + "\n" + job_text
    kinds = dict(re.findall(r"^# TYPE (\S+) (\w+)$", text, re.M))
    families, labels = {}, {}
    for name, kind in kinds.items():
        suffixes = ("_bucket", "_sum", "_count") if kind == "histogram" else ("",)
        for suffix in suffixes:
            families[name + suffix] = name
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        head = line.rpartition(" ")[0]
        base, _, rest = head.partition("{")
        family = families.get(base)
        seen = labels.setdefault(family, {})
        for key, value in re.findall(r'(\w+)="((?:[^"\\]|\\.)*)"', rest):
            seen.setdefault(key, set()).add(value)
    routes = {route.path for route in client.app.routes} | job_routes
    return families, labels, routes


def test_every_metric_the_monitoring_names_is_one_the_app_exposes(exposed):
    families, _, _ = exposed
    missing = {(where, name) for where, expr in expressions() for name in BARE.findall(expr) if name not in families}
    assert not missing, sorted(missing)


def test_every_label_a_selector_uses_exists_and_the_values_it_pins_do_too(exposed):
    families, labels, routes = exposed
    problems = []
    for where, expr in expressions():
        for name, body in SELECTOR.findall(expr):
            seen = labels.get(families.get(name), {})
            for label, op, value in MATCHER.findall(body):
                if label in EXTERNAL:
                    continue
                if label not in seen and not (label == "le" and name.endswith("_bucket")):
                    problems.append(f"{where}: {name} has no label {label}")
                elif op == "=" and label == "le" and value not in {stored(v) for v in seen[label]}:
                    problems.append(f"{where}: {name}{{le={value}}} is not a bucket Prometheus would store")
                elif op == "=" and label in seen and value not in seen[label] and label in ("stage", "kind", "status", "method", "outcome", "result"):
                    problems.append(f"{where}: {name}{{{label}={value}}} is never exposed (seen {sorted(seen[label])})")
                elif label == "route" and op == "=~":
                    for alternative in value.replace("\\\\", "").split("|"):
                        if alternative not in routes:
                            problems.append(f"{where}: route {alternative} is not one the app serves")
    assert not problems, problems


def stored(le):
    """How Prometheus 3 stores a histogram bucket label: it rewrites the app's `30` to `30.0` when it ingests the sample."""
    return le if le == "+Inf" else repr(float(le))


def test_the_latency_objective_is_a_bucket_the_histogram_has_in_the_form_prometheus_stores(exposed):
    _, labels, _ = exposed
    assert "30" in labels["sam_http_request_seconds"]["le"]  # the app writes it without the fraction ...
    bounds = {stored(le) for le in labels["sam_http_request_seconds"]["le"]}
    assert "30.0" in bounds  # ... and a rule has to ask for the stored form: le="30" matches nothing in a real Prometheus
    for name, rule in [(r.get("alert") or r["record"], r["expr"]) for r in rule_list()]:
        for le in re.findall(r'\ble="([^"]+)"', rule):
            assert le in bounds, f"{name} asks for le={le}; Prometheus stores {sorted(bounds)}"


def test_every_alert_says_what_it_is_and_has_a_runbook_section():
    headings = {re.sub(r"[^a-z0-9 -]", "", h.lower()).replace(" ", "-") for h in re.findall(r"^#+ (.+)$", RUNBOOK.read_text(), re.M)}
    names = [alert["alert"] for alert in alerts()]
    assert len(names) == len(set(names))
    for alert in alerts():
        assert alert["labels"]["severity"] in {"page", "ticket", "warning"}, alert["alert"]
        assert alert["annotations"]["summary"] and alert["annotations"]["description"], alert["alert"]
        anchor = alert["annotations"]["runbook"].split("#")[1]
        assert anchor in headings and anchor == alert["alert"].lower(), alert["alert"]
        assert (ROOT / alert["annotations"]["runbook"].split("#")[0]).exists()
    assert {h for h in headings if h.startswith("sam")} == {name.lower() for name in names}, "a runbook section with no alert, or the reverse"


def test_a_burn_rate_alert_uses_the_threshold_its_name_and_budget_imply():
    budgets = {"availability": 0.01, "latency": 0.05}
    burn = [alert for alert in alerts() if "Burn" in alert["alert"]]
    assert len(burn) == 8
    for alert in burn:
        factor = float(re.search(r"burning ([\d.]+)x", alert["annotations"]["summary"]).group(1))
        windows = re.findall(r"ratio_rate(\w+) > ([\d.]+)", alert["expr"])
        assert len(windows) == 2 and {t for _, t in windows} == {str(round(factor * budgets[alert["labels"]["slo"]], 4))}, alert["alert"]
        long_, short = windows[0][0], windows[1][0]
        assert f"[{long_}]" in alert["expr"], "the volume guard looks at the long window"
        assert {"1h": "5m", "6h": "30m", "1d": "2h", "3d": "6h"}[long_] == short, alert["alert"]
    assert sorted(a["labels"]["severity"] for a in burn) == ["page"] * 4 + ["ticket"] * 4


def test_every_recording_rule_an_alert_or_panel_reads_is_defined():
    defined = {rule["record"] for rule in rule_list() if "record" in rule}
    used = {name for _, expr in expressions() for name in re.findall(r"\b(sam:[a-z_]+:[a-z_0-9]+)", expr)}
    assert used <= defined, used - defined


def test_the_checked_in_dashboard_and_prometheusrule_are_what_their_generators_write():
    assert DASHBOARD.read_text() == load(OBS / "build_dashboard.py").render()
    assert (OBS / "operator" / "prometheusrule.yaml").read_text() == load(OBS / "operator" / "render_prometheusrule.py").render()


def test_the_dashboard_is_laid_out_and_wired_to_one_datasource_variable():
    board = dashboard()
    assert [v["name"] for v in board["templating"]["list"]] == ["datasource"]
    ids = [p["id"] for p in board["panels"]]
    assert len(ids) == len(set(ids))
    cells = {}
    for panel in board["panels"]:
        grid = panel["gridPos"]
        assert 0 <= grid["x"] and grid["x"] + grid["w"] <= 24, panel["title"]
        for x in range(grid["x"], grid["x"] + grid["w"]):
            for y in range(grid["y"], grid["y"] + grid["h"]):
                assert (x, y) not in cells, f'{panel["title"]} overlaps {cells[(x, y)]}'
                cells[(x, y)] = panel["title"]
        if panel["type"] == "row":
            continue
        assert panel["targets"], panel["title"]
        assert panel["description"] or panel["type"] == "stat", f'{panel["title"]} says nothing about what it shows'
        for target in panel["targets"]:
            assert target["datasource"]["uid"] == "${datasource}" and target["expr"].strip()
    assert len(json.dumps(board)) < 200_000  # a ConfigMap is limited to 1 MiB, and this should be nowhere near


def test_the_podmonitors_select_the_pods_and_name_their_port_and_the_job_the_rules_use():
    monitors = {m["metadata"]["name"]: m for m in yaml.safe_load_all((OBS / "operator" / "podmonitor.yaml").read_text())}
    assert set(monitors) == {"sam-app", "sam-gateway"}
    app_deployment = next(d for d in yaml.safe_load_all((ROOT / "infra" / "app" / "app.yaml").read_text()) if d["kind"] == "Deployment")
    gateway = next(d for d in yaml.safe_load_all((ROOT / "infra" / "app-queue" / "gateway.yaml").read_text()) if d["kind"] == "Deployment")
    for name, deployment in (("sam-app", app_deployment), ("sam-gateway", gateway)):
        monitor, pod = monitors[name], deployment["spec"]["template"]
        assert all(pod["metadata"]["labels"].get(k) == v for k, v in monitor["spec"]["selector"]["matchLabels"].items())
        ports = {p["name"] for c in pod["spec"]["containers"] for p in c.get("ports", [])}
        assert {e["port"] for e in monitor["spec"]["podMetricsEndpoints"]} <= ports
        job = pod["metadata"]["labels"][monitor["spec"]["jobLabel"]]
        assert job == name and f'job="{job}"' in RULES.read_text()
        assert monitor["metadata"]["namespace"] == deployment["metadata"]["namespace"]


PROMTOOL = shutil.which("promtool")


@pytest.mark.skipif(PROMTOOL is None, reason="promtool is not installed here; make obs-test-cluster and the CI observability job run the same checks from the Prometheus image")
def test_promtool_accepts_the_rules_passes_the_unit_tests_and_likes_the_metric_names(exposed, client, segmenter, tmp_path):  # noqa: F811
    for args in (["check", "rules", str(RULES)], ["test", "rules", str(OBS / "tests" / "sam.rules.test.yaml")]):
        done = subprocess.run([PROMTOOL, *args], capture_output=True, text=True)
        assert done.returncode == 0, done.stdout + done.stderr
    text = scrape(client) + scrape_jobs(segmenter, tmp_path)[0]
    lint = subprocess.run([PROMTOOL, "check", "metrics"], input=text, capture_output=True, text=True)
    assert lint.returncode == 0 and not lint.stdout.strip(), lint.stdout + lint.stderr
