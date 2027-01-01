# Operating the app

What the app tells you about itself, how to read it, how to move a model version, and what is missing. Everything here is
exercised by [`make lifecycle-demo`](../experiments/lifecycle_demo.py) (offline, synthetic, about ten seconds) and the tests;
the cluster parts are marked where they have **not** been run.

## Endpoints

| Path | Answers | Use |
|---|---|---|
| `/healthz` | `{"status":"ok"}` from the event loop, never touching the model | liveness: "is the process up" |
| `/readyz` | the models being served, and whether one is busy | readiness: "models are loaded" (the app only starts listening after they load) |
| `/metrics` | Prometheus text format 0.0.4 | scraping |
| `/api/info` | what the page needs: models, device, sample pairs | the UI |

Probes and `/metrics` are not written to the access log (they would be most of it).

## Metrics

Written by hand in [`sam_plat/telemetry.py`](../sam_plat/telemetry.py) (about 150 lines, no new dependency). Route labels are the route
*template* (`/api/compare/{key}/relabel`), never the raw path, and a path that matches nothing is labelled `unmatched`, so scanners cannot
create series.

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `sam_http_requests_total` | counter | method, route, status | every request |
| `sam_http_request_seconds` | histogram | method, route | whole request, including waiting for the model |
| `sam_http_requests_in_flight` | gauge | | requests being handled (some may be queued) |
| `sam_stage_seconds` | histogram | stage | `queue`, `decode_image`, `detect`, `encode`, `decode`, `classify`, `classify_structural` |
| `sam_model_busy` | gauge | | 1 while a request holds the model |
| `sam_analyses_total` | counter | source | images analysed |
| `sam_buildings_found` | histogram | | buildings per image at the default confidence (a drift signal for free) |
| `sam_image_megapixels` | histogram | | size of images people upload |
| `sam_corrections_total` | counter | kind | reviews, regrades and fixes saved: the feedback loop's input rate |
| `sam_model_info` | gauge (always 1) | detector, decoder, damage, structural, sam | **which versions are serving**; join on it to split any other series by model |
| `sam_start_time_seconds` | gauge | | when the process started (restarts = changes in this) |
| `sam_process_peak_memory_bytes` | gauge | | peak resident memory so far |
| `sam_gpu_memory_bytes` | gauge | `kind` (`peak_allocated`, `reserved`) | GPU memory torch holds in this process; only exported when the app runs on CUDA ([gpu.md](gpu.md)) |
| `sam_jobs_processed_total` | counter | `outcome` (`done`, `failed`, `retried`) | analysis jobs this worker has finished ([jobs.md](jobs.md)); only with `--queue` |
| `sam_job_wait_seconds` | histogram | | how long a job waited in the queue before this worker took it, including waking the app from zero |
| `sam_job_run_seconds` | histogram | | time this worker spent on a job |
| `sam_jobs_submitted_total` | counter | `result` (`accepted`, `not_an_image`, `too_large`, `queue_full`) | jobs offered at `POST /api/jobs`, by what became of them (gateway; or the app with `--queue memory://`) |
| `sam_jobs_queued` | gauge | | jobs waiting for a worker (read from the queue at each scrape) |
| `sam_jobs_running` | gauge | | jobs a worker has taken and not finished |
| `sam_jobs_oldest_queued_seconds` | gauge | | how long the job at the front has been waiting (0 when none is) |
| `sam_jobs_queue_up` | gauge | | 1 when the queue answers, else 0 |

Starting points in PromQL:

```promql
# p95 latency of analyses, excluding time spent waiting for the model
histogram_quantile(0.95, sum by (le) (rate(sam_stage_seconds_bucket{stage=~"detect|encode"}[5m])))

# share of requests that waited more than a second for the model (saturation)
1 - sum(rate(sam_stage_seconds_bucket{stage="queue", le="1"}[5m])) / sum(rate(sam_stage_seconds_count{stage="queue"}[5m]))

# 5xx rate
sum(rate(sam_http_requests_total{status=~"5.."}[5m])) / sum(rate(sam_http_requests_total[5m]))

# reviewers' correction rate, per model version (is a new version being corrected more?)
sum by (damage) (rate(sam_corrections_total{kind="relabel"}[1d])) * on() group_left(damage) sam_model_info
```

The app has one model behind one lock, so it serves **one request at a time**. That is a design choice (one accelerator, one
process, memory measured for one set of models), and it is why `queue` is its own stage: when users wait, it shows there.

### Measured on one laptop

**With the current finder (2026-12-31).** It looks four ways through overlapping windows, and SAM outlines a building on a seam in an extra window that holds all of it, so a dense image
now costs more. The same sample image and machine as below, 8 requests per level:

| clients | req/s | p50 | p95 | time waiting for the model | time working |
|---|---|---|---|---|---|
| 1 | 0.13 | 7.5 s | 7.6 s | 0.0 s | 7.5 s |
| 4 | 0.13 | 30.1 s | 30.3 s | 16.9 s | 7.6 s |

Peak memory was 2.49 GiB. This image is a dense one. On four held-out images SAM encoded 9, 8, 4 and 1 windows, where the plain grid has 4: sparse images still gain from encoding on demand, dense ones
now cost more than the plain grid did. **The CPU pod has not been measured with this code**: at about 4.6 s a window a dense image would take 40 s or more, over the 30 s latency objective, and its memory
limit was set from the old windows. Measure both before deploying it.

**Before that change (2026-12-14),** which the rest of this section and the CPU figures further down describe:

`make load-test` (stdlib threads posting one 1.6 MB sample image to `/api/analyze`; Apple-silicon GPU; the xBD models; the
sample finds about 120 buildings; 16 requests per level, so the percentiles are close to the maximum of each run):

| clients | req/s | p50 | p95 | time waiting for the model | time working |
|---|---|---|---|---|---|
| 1 | 0.35 | 2.9 s | 2.9 s | 0.0 s | 2.9 s |
| 2 | 0.35 | 5.8 s | 6.0 s | 2.7 s | 2.9 s |
| 4 | 0.35 | 11.3 s | 11.4 s | 7.4 s | 2.9 s |
| 8 | 0.35 | 22.7 s | 22.9 s | 14.9 s | 2.9 s |

Throughput is flat and latency grows in proportion to the number of waiting clients: the work per request does not change, the queue does.
Peak memory of the process was 0.79 GiB. Nothing here says how a CPU pod behaves (the cluster copy was not run for this), and one
image does not represent every image: a scene with few buildings is faster. The point of the test is to show the shape, and that a
single replica is a small-team tool, not a service. Scaling out means more replicas behind a balancer (each with its own models),
not a bigger lock.

### Where the time goes, and what helped

The stage timings say SAM's image encoder is nearly all of a request. [`experiments/profile_encode.py`](../experiments/profile_encode.py)
splits it further and checks what each speed-up does to the masks. On the Apple GPU, one 1024 px image (4 windows), fp32 baseline 2.7 s:

| | encoder share | s/image | speed-up | peak accelerator memory | masks vs fp32 |
|---|---|---|---|---|---|
| CPU preprocessing | 2 % | | | | |
| the encoder itself | 97 % | | | | |
| fp32, one window at a time (before) | | 2.69 | 1.00x | 3.3 GiB | |
| fp16, one window at a time | | 2.26 | 1.19x | 1.6 GiB | IoU 0.9995 (worst 0.993) |
| fp32, batches of 2 | | 2.71 | 0.99x | 4.6 GiB | identical |
| fp16, batches of 2 | | 2.28 | 1.18x | 3.1 GiB | IoU 0.9995 (worst 0.993) |

Batching does not help (the encoder is compute-bound) and costs memory: a first attempt at a batch of four windows used about 13 GB of a
shared-memory Mac and was killed. One image and 135 labelled buildings, so read the quality column as "no sign of a problem", not as a bound.

Two changes followed, both in [`sam_plat/segment.py`](../sam_plat/segment.py):

1. **Windows are encoded only when a threshold needs a box in them, and only once.** An image is cut into 512 px windows; one with no
   detection used to be encoded anyway. At upload the app now encodes the windows that hold a box at its default threshold; a lower
   threshold, or a box a person draws, encodes the extra window the first time it is asked for. Masks cannot change (an unencoded
   window has no box to decode), and tests check it. [`experiments/encode_savings.py`](../experiments/encode_savings.py), with the registered models on the
   first 12 held-out xBD images (dense city scenes, not a random sample): 33 of 48 windows encoded (69 %), and 6 of 12 images skipped at least one;
   **2.86 s to 2.01 s per image (1.42x)**. An image with buildings in every window gains nothing, and a sparse rural one gains most. (With the old finder; see the top of this section for the current one.)
2. **An opt-in fp16 encoder** (`--encoder-precision fp16`, or `SAM_ENCODER_PRECISION=fp16`): the vision encoder only, in half precision on mps or cuda; the
   decoder we trained stays fp32. On the same 12 images: **1.72 s per image (1.66x with lazy windows)**, 731 buildings, the same number found,
   mask IoU against fp32 averaging 0.9993 (5th percentile 0.997, worst 0.993). It is **off by default**: it is a numerics change, the check is on one
   dataset and one device, and a grade that depends on a mask edge could still flip. Turn it on after looking at it on your own images. It is refused on the CPU, where half precision is slower.

Not tried, because each is a model change that needs the decoder retrained and the whole chain re-evaluated: a smaller encoder (MobileSAM, EdgeSAM), a lower
input resolution, or quantisation. The CPU pod's encode stage (18 s per image) is where that would pay most.

## Logs

One line per request, to stderr: `--log-format json` (or `SAM_LOG_FORMAT=json`, which the cluster manifest sets) for a collector,
`text` for a terminal. Fields of the request line:

```json
{"ts":"…Z","level":"info","logger":"sam_plat","msg":"request","request_id":"load-8-15","trace_id":"13e28a03…",
 "method":"POST","route":"/api/analyze","status":200,"duration_ms":22900.2,
 "stages":{"decode_image":16.0,"queue":20009.2,"detect":203.8,"encode":2662.0}}
```

The `stages` breakdown is also returned to the caller as a `Server-Timing` header, with the id as `X-Request-ID`. A request that
sends `X-Request-ID` keeps its id; one that sends a W3C `traceparent` continues that trace. 5xx responses log at WARNING. Events from
the app (`loading models`, `ready`, `monitoring: not logged`) go through the same logger with the same fields.

Reviews and corrections written to the feedback store carry the `request_id` that made them, so a training example can be traced
back to the access-log line, and from there to the model version in `sam_model_info` at that time.

## Tracing

Spans are created with the OpenTelemetry **API** (a request span, and a child span per stage) and cost nothing until a provider is
configured. The SDK is in the lock file (ZenML depends on it); an **exporter is not**, so nothing leaves the process today. To send
traces somewhere, add `opentelemetry-exporter-otlp` and set the usual `OTEL_*` variables or configure a provider at start-up. This
has not been done or tried against a collector; the span code is tested against an in-memory exporter.

## Versions, pinning, rollback

By default the app serves each model's `production` version at start-up, and says so (`/readyz`, `sam_model_info`). Pin one:

```bash
python -m sam_plat.web --decoder sam-buildings-xbd:1 --damage building-damage-xbd-context-e4:production
```

A running app does not notice that production moved; restart it (locally, stop and start; in the cluster,
`kubectl -n sam-app rollout restart deploy/sam-app`). That is deliberate: a model should not change under a user between two
clicks.

```bash
make registry-list MODEL=building-damage-xbd-context-e4     # versions, stage, did they pass their gate
make rollback MODEL=building-damage-xbd-context-e4 DRY=1    # what would happen
make rollback MODEL=building-damage-xbd-context-e4          # production -> the latest earlier version that passed a gate
make rollback MODEL=… TO=1                                  # a specific version, if you know better
```

A rollback never picks a version the gate refused or one without weights (unless you name it with `TO=`), says what it did, and writes
`moved_from`, `moved_reason`, `moved_at` onto the version it moved to. `python -m sam_plat.registry promote MODEL --to N --force`
overrides a gate, as a deliberate and recorded act.

## The cluster side

[`infra/app/app.yaml`](../infra/app/app.yaml) points the startup and readiness probes at `/readyz`, liveness at `/healthz` (patient: six
failures at 20 s, because a restart costs a model reload and loses the request in progress), sets JSON logs, and carries
`prometheus.io/*` annotations. The image runs as a non-root user (uid 10001) with a `HEALTHCHECK`, and both pods set `runAsNonRoot`, a `RuntimeDefault` seccomp profile, `fsGroup`, no privilege escalation and no capabilities. `readOnlyRootFilesystem` is deliberately off: ZenML and Hugging Face write in several places, each of which would need its own `emptyDir`.

**Verified on the local k3s cluster (Rancher Desktop), on 2026-12-14:** `make deploy-app` built the image and rolled it out; the startup, readiness and liveness probes passed with no restarts; the pod ran as uid 10001 with no capabilities, `NoNewPrivs` and seccomp on; `fsGroup` made the existing volume (written earlier as root) group-writable, and the app wrote its monitoring log to it; the weekly monitor job also ran as non-root and completed; JSON logs came out of the pod. **Not verified:** the EKS manifests on a real EKS cluster, and `kubectl rollout restart` after a rollback. The Prometheus scrape, the alerts and the dashboard were verified afterwards, below. The app was scaled back to zero afterwards.

On that CPU pod the encode stage was again about 92 % of compute (18.4 s of about 20 s per 1024 px image, 4 windows), peak memory 3.3 GiB of the 6 GiB limit. That run used a synthetic noise image because the pod has no sample pairs; encode time does not depend on what is in the image, but detect and decode times do, so those two are not representative.

That measurement predates lazy window encoding, which put the encoder behind the detector. Run again (2026-12-14, after `make deploy-app` with the new code), a noise image now takes 1.2 s because it has no box above the threshold and no window is encoded; that is the best case, not a typical one. A real 1024 px xBD image (dense city, 79 buildings, all four windows needed) took 20 s p50 alone and 38 s p50 with two clients at once (queue 16 s, work 19 s), peak memory 3.3 GiB: the same as before, because there was nothing to skip.

**Local cluster version.** The Rancher Desktop cluster was upgraded on 2026-12-14 from k3s 1.32.3 to 1.36.7 (the version `infra/aws` defaults to), one minor at a time (1.33.13, 1.34.13, 1.35.11, 1.36.7), after copying its datastore and volumes to a tarball. Each step restarted the cluster and every pod came back ready. On 1.36.7: ZenML, MLflow, SeaweedFS and the registry answered; `make deploy-app` rolled the app out and it loaded its three models from the cluster registry; warm analyses of the same real image took 19-20 s (the first request after a start was 37 s), as before; Prometheus had every target up and no alert firing, the promtool tests passed in the cluster, and KEDA still scaled the app to zero. k3s upgraded its bundled Traefik from 34.2.1 to 40.1.8 on its own (nothing here uses it). Charts were already current (kube-prometheus-stack 96.2.1, KEDA 2.21.1, ZenML 0.99.0, MLflow 3.18.1, registry 3.1.4); SeaweedFS is one patch behind (4.57, latest 4.58). The weekly monitor job, run by hand from its CronJob, completed (it reported drift on the load-test uploads, which are not real use). **Not verified:** the training pipelines on 1.36 (nothing ran them after the upgrade).

The AWS version of the cluster (VPC, EKS, Karpenter, S3, ECR) is in [`infra/aws`](../infra/aws/README.md).

## Alerts, dashboard, runbook

[`infra/observability`](../infra/observability/README.md) turns the metrics above into two objectives (99 % of requests without a 5xx; 95 % of analyses within 30 s, queueing included), twenty alerts (multi-window burn-rate pages and tickets for each objective, plus no target, queue wait, saturation, mixed model versions, memory, restarts, OOM kills and a drift in buildings per image, and four for the [job queue](jobs.md): gateway down, queue unreachable, a job stuck, jobs failing), a 24-panel Grafana dashboard, and a [runbook](runbook.md) with a section per alert. Rules and dashboard are generated or tested from one source each; `make obs-test` runs the promtool unit tests (simulated outages, blips, too few requests, a lost pod) and `tests/test_observability.py` checks that every metric, label, stage, bucket and route they name exists in the real app.

**Verified on the local cluster (kube-prometheus-stack, 2026-12-14):** the PodMonitor was picked up and the app scraped as `job="sam-app"`; the operator loaded all 32 rules; the promtool unit tests passed in the cluster from Prometheus's own image; Grafana's sidecar loaded the dashboard and all 28 of its queries returned data against real traffic; and two real alerts fired: `SamDown` about eleven minutes after the app was scaled to zero (absent, pending, firing, through the real scrape), and from real load `SamLatencyBurnSteady` ( a quarter of analyses took more than 30 s because two clients queued on a CPU pod, which is what the 30 s objective is for). Running it for real found two defects the offline checks could not:

- Prometheus 3 rewrites histogram `le` labels to floats when it ingests them: the app exposes `le="30"`, Prometheus stores `le="30.0"`. The latency rules selected a series that did not exist, so no latency alert could ever have fired, and the promtool tests passed because they fed `le="30"` in directly. The rules, the tests' inputs and a Python check now use the stored form.
- On this k3s node cAdvisor emits only the pod-level cgroup series, with no `container` label, so a `container="app"` selector found nothing. The memory rule and panel read the pod-level series (which exists everywhere) against the per-container limit from kube-state-metrics.

**Not verified:** Alertmanager (not installed: alerts are only seen in Prometheus), notification routing, and the page-level burn alerts firing on real traffic (only simulated). The objectives are starting points, not measured from real use.

## What would come next, and what it would not fix

1. **Ship what is already emitted.** An OTLP exporter and a collector, JSON logs to Loki or any log store, and Alertmanager with a receiver (the Prometheus scrape, rules and dashboard are done, above). Not a code problem; an infrastructure one.
2. **Service-level objectives.** Defined above (99 % without a 5xx, 95 % of analyses within 30 s) and alerting on them; the numbers should now be revised from watching real use, which has not happened.
3. **Quality, not only latency.** The queue and error rate say the app is healthy; they say nothing about whether the grades are right. `sam_buildings_found` and the weekly drift job (`monitor`) are the proxies; `sam_corrections_total` per model version is the closest thing to a live quality signal, and only if reviewers are real. The feedback loop has so far only been run with a simulated reviewer.
4. **Join the loop.** Put the model versions into the feedback events as well as the request id, so "which model was wrong here" is one lookup. The event already stores the model labels; an index over them is missing.
5. **Authentication and rate limiting.** There are none (see [SECURITY.md](../SECURITY.md)). Any service use would need both before anything else on this list.
