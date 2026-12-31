# Runbook

One section per alert in [`infra/observability/rules/sam.rules.yaml`](../infra/observability/rules/sam.rules.yaml); the alert's
`runbook` annotation points at its heading. The dashboard is `infra/observability/dashboards/sam-overview.json`
(see [infra/observability](../infra/observability/README.md)). Commands assume the in-cluster app (`namespace sam-app`); locally,
read the same numbers from `http://localhost:8000/metrics` and the JSON log on stderr.

Two habits cover most of this page. Find the request: every response carries `X-Request-ID`, and the access log and any feedback
event carry the same id. Find the stage: `Server-Timing` on a response, or the *Where the time goes* panel, says whether the time
went to `queue`, `decode_image`, `detect`, `encode` or `decode`.

## The objectives

| | objective | what counts | budget (30 days) |
|---|---|---|---|
| availability | 99 % of requests answered without a 5xx | every route except `/healthz`, `/readyz`, `/metrics` | 1 % |
| latency | 95 % of analyses answered within 30 s of arriving | upload, sample, pair and compare requests, queueing included | 5 % |

Both are starting points; nothing has been measured from real use. A 30 s threshold is what the CPU pod can do for one user (18.6 s p50
for a 1024 px image, 38.7 s with two users at once); those are from before the finder's windows overlapped, so measure again before relying on them.

**Pages** are the 1h/5m (burn 14.4) and 6h/30m (burn 6) alerts; **tickets** are 1d/2h (burn 3) and 3d/6h (burn 1).

## Availability

### SamAvailabilityBurnFast

More than 14.4 % of requests have failed with a 5xx over the last hour *and* the last five minutes. Something is broken now.

1. `kubectl -n sam-app get pods` and `logs deploy/sam-app --tail=200 | jq 'select(.status >= 500)'`: which route, which `request_id`.
2. Pod restarting or not ready: see [SamRestarting](#samrestarting) and [SamOOMKilled](#samoomkilled).
3. 500s on one route only: the access log's `route` and the span for that request; a bad upload is a 400, so a 500 is the app's fault.
4. Started right after a model change: [roll the model back](operations.md#versions-pinning-rollback) and `kubectl -n sam-app rollout restart deploy/sam-app`.

### SamAvailabilityBurnSlow

6 % or more over six hours and thirty minutes. The same causes, found later: a route that fails for some inputs, or a pod that
restarts every few hours. Group the failures by route (`sum by (route) (increase(sam_http_requests_total{status=~"5.."}[6h]))`) and look at
the first failing `request_id`.

### SamAvailabilityBurnSteady

A ticket: 3 % over a day. At this rate the budget is gone in ten days. Same method; this is usually one input type the app cannot handle.

### SamAvailabilityBurnDrip

A ticket: 1 % over three days, the budget being spent exactly as fast as it accrues. Not urgent. If it is a known bad route, fix or
return a 4xx for it; if it is noise from very low traffic, revisit the minimum request count in the rule.

## Latency

### SamLatencyBurnFast

72 % of analyses took more than 30 s (hour and five minutes). Either the model is much slower than usual or everything is queueing.

1. *Where the time goes* on the dashboard: if `queue` dominates, it is load, see [SamQueueWaitHigh](#samqueuewaithigh). If `encode` dominates and the
   queue is short, the work itself is slower: a larger image (megapixel panel), a node under memory pressure, or CPU throttling
   (`kubectl -n sam-app top pod`).
2. A pod on a node that is also running something heavy: the encoder is memory-bandwidth bound.
3. Restarted just before: the first requests after a start load weights and are slow.

### SamLatencyBurnSlow

30 % over six hours. The same, found later; usually sustained load above one replica's capacity rather than a fault.

### SamLatencyBurnSteady

A ticket: 15 % over a day. Look at whether analysis time follows the number of concurrent users. If it does, the fix is capacity, not a bug.

### SamLatencyBurnDrip

A ticket: 5 % over three days. Either the 30 s objective is too tight for this hardware or a minority of inputs (very large images) are slow.
The lazy window encoding and the fp16 encoder in [operations.md](operations.md#where-the-time-goes-and-what-helped) are the levers that
have been measured.

## Service

### SamDown

No target with `up == 1` for ten minutes: no pod is ready, or Prometheus cannot scrape it. It is not raised while the Deployment's
desired replicas are 0 (kube-state-metrics), which is what the nightly scale-to-zero in `infra/app-autoscale` and a manual
`kubectl -n sam-app scale deploy/sam-app --replicas=0` both look like. If kube-state-metrics is down, the exception cannot be
evaluated and the alert fires as before.

1. `kubectl -n sam-app get pods,endpoints` and `describe pod`: Pending (image pull, volume, memory request), CrashLoopBackOff (logs), or running but not ready.
2. Not ready after a long time: models still loading, or the ZenML server (the registry) unreachable: `/readyz` says which; the startup log line `loading models` names the versions.
3. Running and ready but not scraped: the PodMonitor's label `release` has to match what the Prometheus instance selects; `kubectl get podmonitor -A`.

### SamQueueWaitHigh

The slowest 5 % of requests waited over 30 s for their turn. The app handles one image at a time (one model, one accelerator): wait is
roughly the number of users ahead times the analysis time. In the load test, p50 went from 7.5 s with one client to 30.1 s with four.

Fixes, cheapest first: nothing (a burst), fewer encoded windows (it is already lazy), the fp16 encoder (`--encoder-precision fp16`,
1.2x on MPS), another replica (note the volume is `ReadWriteOnce` and the strategy `Recreate`; a second replica needs both changed),
a GPU node (Karpenter's `gpu` pool in `infra/aws`).

### SamModelSaturated

A ticket: the model has been busy over 90 % of the time for half an hour. No headroom, so the next burst will queue. Plan capacity before
this becomes SamQueueWaitHigh.

### SamMixedModelVersions

More than one set of models is being served. After `make rollback` or a promotion the running pods keep what they loaded (deliberately:
a model must not change between two clicks), so a restart is needed for each:

    kubectl -n sam-app rollout restart deploy/sam-app
    kubectl -n sam-app rollout status deploy/sam-app

The *Models being served* panel lists each pod's versions. Pods pinned with `--detector name:3` do not move on a promotion.

### SamMemoryNearLimit

Working set over 90 % of the 6 GiB limit for ten minutes. The kernel will kill the pod next, and the request in progress goes with it. The
*Image size* panel shows whether large uploads are the cause (a 1024 px image peaked at 3.3 GiB; memory grows with the image).
Raise the limit in `infra/app/app.yaml`, reject large uploads at the door, or check for growth over days (a leak): the working set
should plateau after the first few analyses.

### SamRestarting

Two or more restarts within an hour. Each reloads the models and drops the request in progress.

    kubectl -n sam-app logs deploy/sam-app --previous --tail=100
    kubectl -n sam-app describe pod -l app=sam-app | grep -A6 "Last State"

`OOMKilled` is [SamOOMKilled](#samoomkilled). A liveness probe failure (`Liveness probe failed` in the events) means `/healthz` stopped answering
for two minutes: the process was wedged, or a single request held the interpreter for that long.

### SamOOMKilled

The last termination was an OOM kill. Same remedies as [SamMemoryNearLimit](#sammemorynearlimit); first find what was being processed, from the
last `request_id` in the previous container's log and that request's megapixels.

## Quality

### SamDetectionCountDrift

A ticket. The mean number of buildings found per image over the last day is under half or over twice the last seven days (with at least 30
images in the day). It does not say which side is wrong.

1. New kinds of image (different sensor, resolution, region, or screenshots)? Run the weekly `monitor` job now
   (`kubectl -n sam-app create job --from=cronjob/sam-monitor sam-monitor-now`): it compares the inputs with the training data.
2. A model change in the same window: the *Process started* annotations and `sam_model_info`.
3. Neither: a regression in the pipeline. Compare a few of the images from that day against the previous model with `make registry-list`
   and the feedback tools.

Reviews (`sam_corrections_total`) say whether people agree with what is found; see the quality item in [operations.md](operations.md#what-would-come-next-and-what-it-would-not-fix).

## Analysis jobs

These watch the queue ([jobs.md](jobs.md)). The gateway's own metrics come from the pod `sam-gateway`; the worker's from the model app.

### SamGatewayDown

No `up == 1` for the jobs gateway for five minutes. Unlike the model app it should never be at zero: nothing can submit a job or look one up.

1. `kubectl -n sam-app get pods -l app=sam-gateway`, then `describe` (image pull, a failing readiness probe) and `logs`.
2. Ready is "the queue answers": a gateway that is up but not ready has lost the queue, see *SamJobQueueUnreachable*.
3. Not scraped though healthy: the second PodMonitor (`sam-gateway` in `infra/observability/operator/podmonitor.yaml`) and its `release` label.

### SamJobQueueUnreachable

The gateway cannot read the queue: submissions get 503 and nobody can follow a job. Jobs already queued are safe (they are on the queue's volume).

1. `kubectl -n sam-app get pods -l app=sam-queue` and `logs`: restarting, out of memory (it is capped at 512 MB of queued images), or the volume not attaching.
2. `kubectl -n sam-app exec deploy/sam-queue -- valkey-cli ping` should answer `PONG`; `valkey-cli info memory` shows what it holds.
3. The Service: `kubectl -n sam-app get endpoints sam-queue`. Empty means the pod is not ready.

### SamJobsStuck

The job at the front of the queue has waited over 20 minutes. Waking the app from zero takes minutes (a CPU pod loads three models in about 20 s once cached; a GPU node is a new machine, a large image pull and the same load), so this is not that: nothing is taking jobs.

1. `kubectl -n sam-app get scaledobject sam-app`: READY False means KEDA cannot read a trigger (the queue, or Prometheus for the busy check); `describe` says which. ACTIVE False with jobs waiting means the queue trigger is wrong.
2. `kubectl -n sam-app get pods -l app=sam-app`: Pending (no GPU node: `kubectl get nodes`, the GPU pool's limit, the device plugin, see [gpu.md](gpu.md)), crash-looping (`logs --previous`), or running but not ready (models still loading).
3. Running and ready but not taking jobs: it needs `--queue` (`kubectl -n sam-app get deploy sam-app -o yaml | grep queue`) and must reach `sam-queue`; its log says `jobs: could not claim` if not.
4. A job that crashes every worker is tried three times and then fails, so a single bad image cannot hold this up for long.

### SamJobsFailing

A ticket. Over a quarter of the last hour's finished jobs (at least five) ended as `failed`. The gateway refuses unreadable and oversized images at the door, so these went wrong inside the app.

1. A failed job says why: `GET /api/jobs/<id>` on the gateway has `error`.
2. The app's log has one `jobs: analysis failed` line per failed attempt with the exception.
3. Out of memory shows as restarts (see *SamOOMKilled*) and as jobs retried after a lost lease; a bad model version as every job failing at once (see *SamMixedModelVersions*, `make registry-list`).
