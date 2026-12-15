# Observability: alerts, dashboard, and how they are checked

What the app exposes (metrics, health, request ids, logs, spans) is described in [docs/operations.md](../../docs/operations.md). This
directory is what *watches* it: Prometheus rules, a Grafana dashboard, the manifests that connect them to a cluster, and tests.
Each alert has a section in [docs/runbook.md](../../docs/runbook.md).

```
rules/sam.rules.yaml          recording rules + 20 alerts (promtool format: loads into any Prometheus)
tests/sam.rules.test.yaml     promtool unit tests: simulated outages, blips, slow requests, a gone pod, drift
build_dashboard.py            writes dashboards/sam-overview.json (24 panels); --check fails if it is stale
dashboards/sam-overview.json  the Grafana dashboard, generated: do not edit by hand
operator/podmonitor.yaml      scrape the app (job="sam-app")
operator/render_prometheusrule.py   wraps the rule file as operator/prometheusrule.yaml (--check)
kustomization.yaml            podmonitor + prometheusrule + the dashboard as a ConfigMap Grafana's sidecar loads
local/values.yaml             kube-prometheus-stack trimmed for the laptop cluster (no Alertmanager, no node-exporter)
local/promtool-job.yaml       runs promtool in the cluster from Prometheus's own image
```

## Objectives and alerts

| objective | | budget |
|---|---|---|
| availability | 99 % of requests answered without a 5xx (probes and `/metrics` aside) | 1 % |
| latency | 95 % of analyses answered within 30 s of arriving, queueing included | 5 % |

Both are starting points: there has been no real traffic to set them from. 30 s is what the CPU pod can do for one user (18.6 s p50), so on
a GPU it should be tighter. Each objective has four burn-rate alerts (page at 14.4x over 1h/5m and 6x over 6h/30m; ticket at 3x over
1d/2h and 1x over 3d/6h), each also needing a minimum number of requests so that one failure out of three is not an outage. Eight more
cover the service itself (no target, queue wait, saturation, mixed model versions, memory, restarts, OOM kills) and one watches quality: the
mean number of buildings found per image moving by more than 2x against the last week.

## Use it

```bash
make obs-test            # promtool check + unit tests, with promtool on PATH (also run in CI)
make obs-build           # regenerate the dashboard JSON and the PrometheusRule after editing their sources
make obs-up              # the local stack (helm install kube-prometheus-stack ...) and the app's resources
make obs-test-cluster    # the same promtool tests, run in the cluster from Prometheus's image
make obs-down            # remove the stack again
```

On a cluster that already runs kube-prometheus-stack, `kubectl apply -k infra/observability` is all it takes, provided the stack's
Prometheus selects `PodMonitor`s and `PrometheusRule`s by the `release: kube-prometheus-stack` label (its default) or from every
namespace. Without the operator, point `rule_files` at `rules/sam.rules.yaml` and scrape the pods on port 8000, path `/metrics`, with
`job="sam-app"`; import the dashboard JSON by hand.

## How it is checked

- **Python tests (`tests/test_observability.py`, no tools needed).** Every metric, label, stage name, bucket and route a rule or a panel
  names is one the real app exposes after doing each kind of work once; every alert has a runbook section and no section is orphaned;
  the burn thresholds follow from the budget; the dashboard has no overlapping panels and one datasource variable; the generated files
  are what their generators write; the PodMonitor selects the pod and port in `infra/app/app.yaml`.
- **promtool (`make obs-test`).** `check rules` parses every expression. `test rules` runs the unit tests in simulated time: an hour of
  fine traffic then an hour of 500s pages at the right minute and stops at the right minute; a four-minute blip and too few requests do
  not page; slow analyses burn the latency budget; a lost pod, a long queue, two model versions, memory, restarts and an OOM kill each
  fire their alert; a drop in buildings per image fires the drift ticket. Each test was checked by breaking the rule it covers (a
  threshold, a window, the volume guard, the 30 s bucket) and seeing it fail.
- **A real Prometheus and Grafana** (kube-prometheus-stack on the local Rancher Desktop cluster, `make obs-up`): see the status below.

## Status

**Verified on the local Rancher Desktop cluster, 2026-12-14** (kube-prometheus-stack 96.2.1, Prometheus 3.17.0, Grafana 13.4.0; k3s v1.32):

- the PodMonitor was picked up and the app scraped as `job="sam-app"`;
- the operator accepted and loaded the PrometheusRule: 32 rules, the 16 recording rules evaluating cleanly;
- `promtool check rules` and all 11 unit tests pass in the cluster, from Prometheus's own image;
- Grafana's sidecar loaded the dashboard; all 28 queries return data against the app under real load (a 1024 px xBD image, one and two clients) and
  the dashboard renders in the browser, every panel with data;
- two real alerts fired: `SamLatencyBurnSteady` from real traffic (a quarter of analyses took over 30 s with two clients queueing on a CPU pod), and `SamDown` about eleven minutes after the app was scaled to zero.

Running it for real found two defects that every offline check had passed: Prometheus 3 stores the app's `le="30"` as `le="30.0"` (so the latency
rules matched nothing), and k3s's cAdvisor has no per-container series (so the memory alert matched nothing). Both are fixed and covered now.

**Not verified:** Alertmanager (not installed: alerts are only seen in Prometheus, nothing is routed or sent); the page-level burn alerts on
real traffic (the unit tests simulate them; the load tests here are too small to reach 14.4x with the minimum request count); the GitHub Actions
`observability` job (written, never run); and any of it on EKS. The objectives are starting points, not measured from real use.

**Analysis jobs, 2026-12-15** ([docs/jobs.md](../../docs/jobs.md)): the `sam-gateway` PodMonitor was picked up (both targets `up`), the four `sam.jobs`
rules loaded healthy, and `sam_jobs_queued`, `sam_jobs_oldest_queued_seconds`, `sam_jobs_processed_total` and `sam_jobs_queue_up` returned
data while 51 jobs were being worked. The promtool tests for the four alerts pass in the cluster and each fails when its threshold, ratio,
volume guard or `for:` is changed. Not seen firing for real: none of the four job alerts has fired in the cluster.

The dashboard's Grafana is anonymous read-only and `local/values.yaml` is for a laptop only.
