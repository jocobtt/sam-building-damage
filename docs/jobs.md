# Analysis jobs

The browser app answers one request at a time, and only while its pod is running. Jobs are for everything else: a script posts an
image, gets an id straight away, and asks for the result later. The pod that does the work can be at zero replicas when the job is
submitted: the job is what wakes it.

```
client ──POST /api/jobs──▶ gateway ──▶ queue (Valkey) ◀── worker (the model app, started by KEDA)
   ▲                          │                              │
   └─── GET /api/jobs/{id} ───┘◀─────── result ───────────────┘
```

- **Gateway** (`sam_plat/gateway.py`): always on, no model, a few hundred MB at most. Checks the image header, queues the job, answers
  status and result requests, and puts back the jobs of a worker that vanished.
- **Queue**: Valkey (Redis-compatible), one pod, a small volume. Holds the waiting images, the job states and the results.
- **Worker**: the model app started with `--queue redis://sam-queue:6379/0`. A thread takes one job at a time and shares the one model with
  the browser, so a job and a browser request take turns.
- **KEDA** (`infra/app-autoscale` and `infra/app-queue`): the app runs while a job is waiting or running (the first job wakes it from zero),
  on weekdays 08:00-18:00 UTC (for the browser), and while a request holds the model.

## The API

All of it is without a login, like the rest of the app (see [SECURITY.md](../SECURITY.md)): keep it off any network you do not control.

| | |
|---|---|
| `POST /api/jobs` | The image as the request body (PNG, JPEG, GeoTIFF, as for `/api/analyze`). **202** `{id, state: "queued", status_url}` and a `Location` header. **400** if it is not an image, **413** over 40 MB or 4096 px on the long side, **429** (`Retry-After`) when 50 jobs are already waiting, **503** if the queue is unreachable. |
| `GET /api/jobs/{id}` | `state` is `queued` (with `position`, 1 is next), `running`, `done` (with `result_url`) or `failed` (with `error`); times, `attempts`, `waited_seconds`, `took_seconds`. **404** for an unknown id or one older than a day. |
| `GET /api/jobs/{id}/result` | The analysis once done: image size, `detections` (box and score), `threshold`, `count`, `models` (what produced it), and `geojson`, the buildings at the model's own confidence. **409** with `{state, error}` until then. |
| `GET /api/jobs/{id}/buildings.geojson` | Just the GeoJSON, as a download. |

```
id=$(curl -s --data-binary @tile.png http://localhost:8766/api/jobs | jq -r .id)
until [ "$(curl -s localhost:8766/api/jobs/$id | jq -r .state)" = done ]; do sleep 5; done
curl -s localhost:8766/api/jobs/$id/buildings.geojson > buildings.geojson
```

A job's result is not held for follow-up edits: it has no `id` to review or correct in the browser. The browser's one-image mode is still
how a person fixes buildings.

## What is promised, and what is not

- **At least once.** A worker holds a lease on its job and renews it every 15 s. If it stops (the pod was killed, the node went), the lease
  runs out after 60 s and the gateway puts the job back at the front of the queue. A job is tried up to **three** times; one that
  crashes every worker that touches it ends as `failed` rather than looping. A job can therefore be analysed twice; the result is the same.
- **A job that can never work fails at once.** Unreadable images are refused at the door; one that gets past the header check and still
  cannot be loaded is failed without a retry.
- **First in, first out**, except that a retried job goes to the front.
- **Results are kept 24 hours**, then forgotten. A job that waits a week for a worker is forgotten too.
- **The queue is bounded.** 50 waiting jobs (`--max-queued`), and the queue server refuses writes beyond 512 MB rather than dropping anything.
  Both answer 429. The queue's volume (append-only file) keeps waiting jobs across a restart of the queue pod.
- **Not promised:** ordering across retries, exactly-once, a time limit on waiting (the `SamJobsStuck` alert is the limit), or any privacy
  between users (there are no users: [SECURITY.md](../SECURITY.md)).

## Running it

- **One process, no Redis** (to try it, or to test): `python -m sam_plat.web ... --queue memory://`. The app takes its own jobs and serves
  the routes above on its own port. Everything is lost when it ends.
- **Local cluster:** `make keda-up` once, then `make deploy-async` (the app, a queue, a gateway on `localhost:8766`, and the scaler).
  `make undeploy-app` removes it all but the volumes.
- **GPU cluster:** `infra/app-gpu` includes it; see [gpu.md](gpu.md). A cold start is then a new node, a large image pull and the model load,
  so the first job of the day waits minutes: `sam_job_wait_seconds` and the dashboard's *Analysis jobs* row show how many.

## What was run for real

On the local cluster (k3s 1.36.7, CPU app, Valkey 9.2.2, `make deploy-async`, 2026-12-15), against a 512 px tile:

- **Wake from zero:** with the app at zero replicas, a job was accepted at once (202). KEDA started the app 18 s later, a worker took the job at
  31 s and it was done at 37 s (models already cached on the volume, node already up). On a GPU cluster add the node start and image pull.
- **A worker killed mid-job** (`kubectl delete pod --force`): the replacement was ready after about 23 s, but the job was handed back only after
  about 110 s (the 60 s lease, then the gateway's two 30 s passes), then ran again as attempt 2 and finished with the same result.
  So a lost worker costs about two minutes, not seconds.
- **A full queue:** of 56 jobs posted in a burst, 51 were accepted (one was taken at once, so 50 waited) and 5 answered 429 with `Retry-After: 30`.
- **The queue pod restarted with 48 jobs waiting:** all of them were still there afterwards; the worker reconnected, and all 51 jobs ended `done`.
- **Back to zero:** KEDA scaled the app to zero 288 s after the last job (the 300 s cooldown); the pod stopped within 5 s.
- **Queue behaviour on a real server:** `tests/test_jobs_valkey.py` (set `SAM_TEST_REDIS_URL`; skipped otherwise) runs the queue against a real
  Valkey in real time. It found a defect the fake server hid: a full server's error was not recognised as "queue full", which would have been a 500
  instead of a 429. Fixed, with a regression test.
- **Prometheus** scrapes the gateway and the app, and the four job rules load (see [infra/observability](../infra/observability/README.md)).

**Not run:** anything on EKS or a GPU; the cold start of a new node; more than one worker (the scaler's maximum is one, the lease logic would
allow more); a Valkey that is out of memory *and* has jobs finishing at the same moment (a finishing job writes its result, which a full server may
refuse; with a result of a few KB and an image freed when a job is taken this did not happen in a probe, but it is not proved).

**Known edge:** a pod that receives its stop signal while the models are still loading carries on until the 180 s grace period ends, and can
take a job in that time. It was seen once when KEDA scaled a just-started pod back down. The job was finished, so nothing was lost, but the
pod is not shut down promptly. Not investigated further (whether it predates the job worker is not known), and not fixed.

## Watching it

`sam_jobs_queued`, `sam_jobs_running`, `sam_jobs_oldest_queued_seconds` and `sam_jobs_queue_up` come from the gateway (so they exist while
the app is at zero); `sam_jobs_processed_total{outcome}`, `sam_job_wait_seconds` and `sam_job_run_seconds` from the worker
([operations.md](operations.md#metrics)). Alerts: `SamGatewayDown`, `SamJobQueueUnreachable`, `SamJobsStuck`, `SamJobsFailing`, each with a
section in the [runbook](runbook.md#analysis-jobs). To look at the queue itself:

```
kubectl -n sam-app exec deploy/sam-queue -- valkey-cli llen sam:queue          # waiting
kubectl -n sam-app exec deploy/sam-queue -- valkey-cli llen sam:running        # taken, not finished
kubectl -n sam-app exec deploy/sam-queue -- valkey-cli hgetall sam:job:<id>
```
