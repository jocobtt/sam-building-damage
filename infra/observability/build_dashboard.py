"""Write dashboards/sam-overview.json, the Grafana dashboard for the browser app.

The panels are plain data in this file, so a change to one is a reviewable diff and the JSON Grafana imports is never
edited by hand (or exported back from a running Grafana, which adds dozens of fields no one chose). `--check` fails if the
checked-in JSON is not what this script writes; the tests run it.

    python infra/observability/build_dashboard.py           # rewrite dashboards/sam-overview.json
    python infra/observability/build_dashboard.py --check   # exit 1 if it is out of date

It reads the recording rules in rules/sam.rules.yaml (`sam:http_errors:ratio_rate1h` and friends), so load both.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "dashboards" / "sam-overview.json"

DS = {"type": "prometheus", "uid": "${datasource}"}
APP = 'job="sam-app"'
SERVE = 'route!~"/healthz|/readyz|/metrics"'
ANALYSE = r'route=~"/api/analyze|/api/samples/\\{index\\}/analyze|/api/pairs/\\{index\\}/\\{side\\}/analyze|/api/compare"'
GREEN, YELLOW, RED = "green", "yellow", "red"

_ids = iter(range(1, 1000))


def target(expr, legend="", **extra):
    return {"datasource": DS, "expr": expr, "legendFormat": legend, "refId": chr(65 + extra.pop("_n", 0)), **extra}


def steps(*pairs):
    """(color, from) pairs; the first has no lower bound."""
    return {"mode": "absolute", "steps": [{"color": c, "value": v} for c, v in pairs]}


def panel(kind, title, x, y, w, h, targets, unit="short", description="", thresholds=None, options=None, custom=None, **extra):
    defaults = {"unit": unit, "thresholds": thresholds or steps((GREEN, None))}
    if custom:
        defaults["custom"] = custom
    for n, t in enumerate(targets):
        t["refId"] = chr(65 + n)
    return {
        "id": next(_ids), "type": kind, "title": title, "description": description, "datasource": DS,
        "gridPos": {"x": x, "y": y, "w": w, "h": h}, "targets": targets,
        "fieldConfig": {"defaults": defaults, "overrides": extra.pop("overrides", [])}, "options": options or {}, **extra,
    }


def stat(title, x, expr, unit, thresholds, description=""):
    return panel("stat", title, x, 1, 4, 4, [target(expr)], unit, description, thresholds,
                 {"reduceOptions": {"calcs": ["lastNotNull"]}, "colorMode": "background", "graphMode": "none"})


def series(title, x, y, w, targets, unit="short", description="", stack=False, thresholds=None, lines=None, h=8, **extra):
    custom = {"lineWidth": 1, "fillOpacity": 25 if stack else 0, "showPoints": "never", "spanNulls": False}
    if stack:
        custom["stacking"] = {"mode": "normal", "group": "A"}
    if lines:
        custom["thresholdsStyle"] = {"mode": "line"}
    return panel("timeseries", title, x, y, w, h, targets, unit, description, thresholds, {"legend": {"displayMode": "list", "placement": "bottom"}, "tooltip": {"mode": "multi"}}, custom, **extra)


def heat(title, x, y, w, expr, description=""):
    t = target(expr, "{{le}}", format="heatmap")
    return panel("heatmap", title, x, y, w, 8, [t], "short", description, None,
                 {"calculate": False, "yAxis": {"unit": "short"}, "color": {"scheme": "Blues", "mode": "scheme"}, "cellGap": 1})


def row(title, y):
    return {"id": next(_ids), "type": "row", "title": title, "collapsed": False, "gridPos": {"x": 0, "y": y, "w": 24, "h": 1}, "panels": []}


def build():
    p = [row("Now", 0)]
    p += [
        stat("Requests answered without a 5xx (1h)", 0, "1 - sam:http_errors:ratio_rate1h", "percentunit",
             steps((RED, None), (YELLOW, 0.99), (GREEN, 0.999)), "The availability SLI over the last hour. Objective 99 % over 30 days."),
        stat("Analyses within 30 s (1h)", 4, "1 - sam:analysis_slow:ratio_rate1h", "percentunit",
             steps((RED, None), (YELLOW, 0.95), (GREEN, 0.99)), "The latency SLI: share of analyses answered within 30 s, queueing included. Objective 95 %."),
        stat("Analyses per hour", 8, f"sum(increase(sam_analyses_total{{{APP}}}[1h]))", "short", steps((GREEN, None))),
        stat("Model busy (15m)", 12, f"avg_over_time(sam_model_busy{{{APP}}}[15m])", "percentunit",
             steps((GREEN, None), (YELLOW, 0.7), (RED, 0.9)), "Share of time a request held the model. Near 100 % there is no headroom: the next request waits."),
        stat("Queue wait p95 (10m)", 16, f'histogram_quantile(0.95, sum by (le) (rate(sam_stage_seconds_bucket{{{APP},stage="queue"}}[10m])))', "s",
             steps((GREEN, None), (YELLOW, 10), (RED, 30)), "How long the slowest 5 % of requests waited for their turn."),
        stat("Pods up", 20, f"sum(up{{{APP}}})", "short", steps((RED, None), (GREEN, 1))),
    ]
    p.append(row("Traffic and speed", 5))
    p += [
        series("Requests per second, by status", 0, 6, 8,
               [target(f'sum by (status) (rate(sam_http_requests_total{{{APP},{SERVE}}}[$__rate_interval]))', "{{status}}")], "reqps", stack=True,
               description="Probes and /metrics left out. Anything starting with 5 counts against the availability objective."),
        series("Analysis time, p50 and p95", 8, 6, 8,
               [target(f'histogram_quantile(0.5, sum by (le) (rate(sam_http_request_seconds_bucket{{{APP},{ANALYSE}}}[$__rate_interval])))', "p50"),
                target(f'histogram_quantile(0.95, sum by (le) (rate(sam_http_request_seconds_bucket{{{APP},{ANALYSE}}}[$__rate_interval])))', "p95")],
               "s", thresholds=steps((GREEN, None), (RED, 30)), lines=True,
               description="Upload, sample, pair and compare requests: the ones that run the models. The red line is the 30 s objective."),
        series("Where the time goes (mean seconds per request)", 16, 6, 8,
               [target(f"sum by (stage) (rate(sam_stage_seconds_sum{{{APP}}}[$__rate_interval])) / sum by (stage) (rate(sam_stage_seconds_count{{{APP}}}[$__rate_interval]))", "{{stage}}")],
               "s", stack=True, description="`queue` is waiting for the model; `encode` is SAM's image encoder, about 92-97 % of the compute (docs/operations.md)."),
    ]
    p += [
        series("Queue wait p95 against requests in flight", 0, 14, 8,
               [target(f'histogram_quantile(0.95, sum by (le) (rate(sam_stage_seconds_bucket{{{APP},stage="queue"}}[$__rate_interval])))', "queue wait p95 (s)"),
                target(f"sum(sam_http_requests_in_flight{{{APP}}})", "requests in flight")], "short",
               description="One replica serves one image at a time; the queue grows linearly with the number of concurrent users."),
        series("Error budget burn rate: availability", 8, 14, 8,
               [target("sam:http_errors:ratio_rate1h / 0.01", "1h"), target("sam:http_errors:ratio_rate6h / 0.01", "6h"), target("sam:http_errors:ratio_rate1d / 0.01", "1d")],
               "none", thresholds=steps((GREEN, None), (YELLOW, 6), (RED, 14.4)), lines=True,
               description="1 = spending the 30-day budget exactly as fast as it accrues. 14.4 on the 1h line pages; 6 on the 6h line pages."),
        series("Error budget burn rate: latency", 16, 14, 8,
               [target("sam:analysis_slow:ratio_rate1h / 0.05", "1h"), target("sam:analysis_slow:ratio_rate6h / 0.05", "6h"), target("sam:analysis_slow:ratio_rate1d / 0.05", "1d")],
               "none", thresholds=steps((GREEN, None), (YELLOW, 6), (RED, 14.4)), lines=True,
               description="The same for analyses slower than 30 s, against a 5 % budget."),
    ]
    p.append(row("What it is being asked, and what it finds", 22))
    p += [
        heat("Buildings found per image", 0, 23, 8, f"sum by (le) (increase(sam_buildings_found_bucket{{{APP}}}[$__rate_interval]))",
             "Detections at the model's default confidence. A shift here with no change of model is new kinds of image, or a regression."),
        series("Mean buildings per image: last day against last week", 8, 23, 8,
               [target("sam:buildings_per_image:mean1d", "last 1d"), target("sam:buildings_per_image:mean7d", "last 7d")], "short",
               description="The alert fires when the first is under half or over twice the second (with at least 30 images in the day)."),
        heat("Image size (megapixels)", 16, 23, 8, f"sum by (le) (increase(sam_image_megapixels_bucket{{{APP}}}[$__rate_interval]))",
             "Large uploads are what use the memory."),
        series("Corrections and reviews, by kind", 0, 31, 12,
               [target(f"sum by (kind) (increase(sam_corrections_total{{{APP}}}[$__rate_interval]))", "{{kind}}")], "short", stack=True,
               description="What reviewers did: add, reject, undo, review, relabel. The closest thing to a live quality signal, if the reviewers are real."),
        panel("table", "Models being served", 12, 31, 12, 8,
              [target(f"sam_model_info{{{APP}}}", format="table", instant=True)], "short",
              "One row per pod. More than one distinct row for 30 minutes alerts (SamMixedModelVersions).",
              options={"showHeader": True},
              transformations=[{"id": "organize", "options": {"excludeByName": {"Time": True, "Value": True, "__name__": True, "job": True, "instance": True, "endpoint": True, "container": True, "namespace": True, "service": True}}}]),
    ]
    p.append(row("The pod", 39))
    p += [
        series("Memory: working set against the limit", 0, 40, 12,
               [target('max by (pod) (container_memory_working_set_bytes{namespace="sam-app", container=""})', "{{pod}} working set"),
                target('max by (pod) (kube_pod_container_resource_limits{namespace="sam-app", container="app", resource="memory"})', "{{pod}} limit"),
                target(f"max by (pod) (sam_process_peak_memory_bytes{{{APP}}})", "{{pod}} peak resident (the app's own count)")], "bytes",
               description="The pod's cgroup from cAdvisor (the series with no container label, which exists on every cluster), the limit from kube-state-metrics. The kernel kills the container at the limit."),
        series("Restarts", 12, 40, 12,
               [target('sum by (pod) (increase(kube_pod_container_status_restarts_total{namespace="sam-app", container="app"}[$__rate_interval]))', "{{pod}}")], "short",
               description="Each one reloads the models and drops the request in progress. Annotations (the vertical lines) mark process starts."),
    ]
    p.append(row("Analysis jobs", 48))
    p += [
        series("Jobs in the queue", 0, 49, 8,
               [target('sum(sam_jobs_queued{job="sam-gateway"})', "waiting"), target('sum(sam_jobs_running{job="sam-gateway"})', "being worked on")], "short",
               description="From the gateway, which is always up, so it is there while the app is at zero. Waiting jobs are what wake the app (KEDA)."),
        series("Oldest waiting job", 8, 49, 8,
               [target('max(sam_jobs_oldest_queued_seconds{job="sam-gateway"})', "oldest")], "s",
               description="How long the job at the front has waited. Waking the app from zero shows as a climb of a few minutes; the SamJobsStuck alert is at 20 minutes.",
               thresholds=steps(("green", None), ("orange", 600), ("red", 1200)), lines=True),
        series("Jobs finished, by outcome", 16, 49, 8,
               [target('sum by (outcome) (increase(sam_jobs_processed_total{job="sam-app"}[$__rate_interval]))', "{{outcome}}")], "short", stack=True,
               description="done, failed, and retried (a worker lost or an error: put back for another try, up to three). Only while the app is up."),
        series("Time a job waited before a worker took it", 0, 57, 12,
               [target(f'histogram_quantile({q}, sum by (le) (rate(sam_job_wait_seconds_bucket{{{APP}}}[$__rate_interval])))', f"p{int(q * 100)}") for q in (0.5, 0.95)], "s",
               description="Includes waking the app from zero, so a job that arrives out of hours waits minutes, and one that arrives while it is up waits for the jobs ahead of it."),
        series("Submissions", 12, 57, 12,
               [target('sum by (result) (increase(sam_jobs_submitted_total{job="sam-gateway"}[$__rate_interval]))', "{{result}}")], "short", stack=True,
               description="accepted, and what was refused at the door: not_an_image, too_large, queue_full (429)."),
    ]
    return {
        "uid": "sam-overview", "title": "SAM building finder: overview", "tags": ["sam-plat"], "schemaVersion": 39, "version": 1,
        "editable": True, "graphTooltip": 1, "refresh": "30s", "time": {"from": "now-6h", "to": "now"}, "timezone": "browser",
        "description": "Requests, latency, queueing, what the models find, and the pod. Generated by infra/observability/build_dashboard.py.",
        "templating": {"list": [{"name": "datasource", "label": "Data source", "type": "datasource", "query": "prometheus", "current": {}, "hide": 0}]},
        "annotations": {"list": [{
            "name": "Process started", "datasource": DS, "enable": True, "iconColor": "blue",
            "expr": f"changes(sam_start_time_seconds{{{APP}}}[1m]) > 0", "titleFormat": "app (re)started", "step": "60s",
        }]},
        "panels": p, "links": [],
    }


def render():
    return json.dumps(build(), indent=2) + "\n"


if __name__ == "__main__":
    text = render()
    if "--check" in sys.argv:
        if not OUT.exists() or OUT.read_text() != text:
            sys.exit(f"{OUT.relative_to(HERE.parent.parent)} is out of date: run python infra/observability/build_dashboard.py")
        print("dashboard up to date")
    else:
        OUT.parent.mkdir(exist_ok=True)
        OUT.write_text(text)
        print(f"wrote {OUT.relative_to(HERE.parent.parent)}")
