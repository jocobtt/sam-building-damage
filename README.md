# sam_plat

Grade building damage from before/after satellite images, end to end: a **ZenML** platform that fine-tunes Segment Anything (SAM) to
outline buildings, grades each building's damage, serves the chain in a browser app, keeps the corrections people make there, watches
for drift, and only promotes a retrained model if it passes a gate. It runs on one Mac, and the same pipelines run on Kubernetes (k3s).

What sets it apart is how it was measured: held-out data, error bars on every comparison, and the chain scored the way a user meets it.
**Run that way, the best chain grades 46% of labelled buildings correctly** (95% range 38% to 56%), and the reasons are in
[docs/evaluation.md](docs/evaluation.md).

```mermaid
flowchart LR
  D[(public datasets<br/>xBD, WHU, HOT)] --> P[ZenML pipelines<br/>train, detector, damage]
  P -->|gate: beats production<br/>on the same held-out images| R[(model registry<br/>production stage)]
  R --> A[browser app<br/>finder, SAM, grade]
  A -->|fixes and reviews| F[(feedback)]
  A -->|per-image numbers| M[drift monitor]
  F --> C[retrain-check]
  M --> C
  C -->|only if worth it| P
```

## What the measurements found

All on data the models never trained on; details, ranges and caveats in [docs/evaluation.md](docs/evaluation.md).

| | finding |
|---|---|
| Outlines | A decoder fine-tuned on the target imagery beats untrained SAM: Dice 0.943 against 0.909 on WHU, 0.869 against 0.685 on Bonn roofs. Decoders did **not** transfer between datasets (one scored below untrained SAM). |
| Leakage | Bonn's own train/test split leaked: 96 of 113 test tiles overlapped training tiles. Re-split by area. |
| Bigger is not better | SAM ViT-L, ResNet-50 and colour jitter each tied on held-out data. |
| The chain | Damage classifier alone: 0.80 accuracy. The whole chain: right grade on **0.46 of all labelled buildings**, because the finder misses about 4 in 10. Each fix (finder data, an xBD-trained decoder) is scored pair by pair. |
| What it reads | In floods the damage classifier reads the **water around** a building, not the building (AUROC 0.57 on the building alone, 0.93 on the surroundings). A second, roofs-and-walls classifier was built from that and is modestly better on wind damage (0.48 → 0.57 accuracy, validation). |
| Feedback loop | Run end to end with a **simulated** reviewer: both retrains were refused by their gates, as they should have been. A pass with real human corrections has not been done. |

## What is in it

- **Pipelines** (`run.py <name>`): `train` (SAM decoder), `detector` (RT-DETR finder), `damage` (before/after classifier), `detector-feedback` and `damage-feedback`
  (retrain on reviewed corrections), `monitor` (drift), `smoke`. Each ends in a **promotion gate** that compares the candidate with the production version on the same images.
- **Registry:** ZenML model versions with a `production` stage that only moves through a gate; models carry their metrics, crop settings and drift reference.
- **App:** FastAPI + one page. One-image mode and before/after mode, per-building damage grades with a "roofs and walls" second view, fix-and-review tools,
  GeoJSON export. Corrections feed the retrain pipelines.
- **Ops:** per-image drift statistics with multiple-comparison care, a `retrain-check` that decides whether a retrain is worth starting, a weekly in-cluster monitor job,
  k3s deployment with measured memory limits, a locked-dependency image, CI (lint, tests with tiny random models, image build).
- **Evaluation code:** `sam_plat/evaluation.py` (one-to-one matching, pair bootstrap, paired differences), `experiments/evaluate_chain.py`, `damage_cues.py`, `score_structural.py`, `simulate_review.py`.
- **Operating it:** `/healthz` `/readyz` `/metrics` (Prometheus), request ids and `Server-Timing` on every answer, structured JSON access logs, OpenTelemetry spans (no exporter
  shipped), pinned model versions, one-command rollback, and a load test. One request is served at a time: p50 2.9 s alone, and waiting grows with the clients; SAM's encoder is 97 % of the compute, and encoding only the windows that hold a box plus an opt-in fp16 encoder cut it by 1.4x to 1.7x on held-out images. Alerts, a Grafana dashboard and a runbook for those metrics, tested with promtool and run on the local cluster, are in [infra/observability](infra/observability/README.md). See [docs/operations.md](docs/operations.md).
- **Cloud layer (`infra/aws`):** OpenTofu for VPC, EKS, Karpenter (spot-first CPU pool, optional GPU pool), an encrypted artifact bucket, ECR and least-privilege Pod Identity roles.
  See [infra/aws/README.md](infra/aws/README.md).
- **An offline test suite** that runs on a throwaway ZenML store, with tiny random models.

## Try it

Everything runs on a Mac (Apple Silicon uses the GPU). No cluster or Docker is needed for the local path. The browser page is React and TypeScript in `frontend/`; `make app` builds it (so Node is needed), `make ui-dev` runs it with hot reload and `make ui-test` runs its tests.

```bash
make stack                 # register the local stack (Enter skips the optional Hugging Face token)
make test                  # offline tests; no data or network
make train-local           # fine-tune the SAM decoder on aerial buildings (about 30 minutes, 6 GB download)
make train-detector-local  # train the building finder that gives SAM its boxes (about 15 minutes, reuses that download, plus an 81 MB base model)
make registry-list MODEL=building-detector   # note the version number and whether it passed its gate
make app DETECTOR=building-detector DECODER=sam-buildings   # browser app on http://localhost:8000 (builds the page first: needs Node 20.19+ or 22.12+)
make lifecycle-demo        # train, gate, serve, observe, review, retrain, gate, roll back: offline, synthetic, ~10 s
make help                  # everything else
```

Two things to know before `make app`:

- **The finder may be refused by its gate.** The gate wants F1 0.5 on held-out tiles. With the default config (600 training tiles, 12 epochs) the detector scored 0.46
  in one run, so it is registered but not promoted, and the app has no production finder to load. If `make registry-list` shows `refused`, either train it longer
  (`epochs` and `n_train` in `configs/detector.yaml`) or promote that version by hand, knowing it is a weaker finder:
  `uv run python -m sam_plat.registry promote building-detector --to <version> --force`.
  The decoder (`sam-buildings`, Dice about 0.86) passes its gate and needs nothing by hand.
- **`make app` without arguments is not the quick start.** Its defaults (`building-detector-whu`, `sam-buildings-whu`) are the WHU-trained models behind the numbers
  in this README, which need a separate dataset and training run (see the [manual](docs/manual.md)).

The before/after damage app needs the xBD models, which need the xBD data (several GB, non-commercial licence): see the
[manual](docs/manual.md) for the downloads and `make app-damage`.

## Limits, stated up front

- Satellite imagery from xBD's ten disasters, 40 held-out pairs; ranges are wide and nothing is shown on other sensors or regions.
- The grades are a screening aid. In floods the overall grade means "water nearby"; for roof damage use the roofs-and-walls view, which is right on about 6 in 10 wind-damaged buildings.
- The feedback loop has only run with a simulated reviewer. No real `train-k8s` run was done, and the cluster copy runs older models.
- The app has no login. Run it on your own machine and do not expose it to a network ([SECURITY.md](SECURITY.md)).
- **Licences:** code Apache-2.0. Models trained on xBD are **non-commercial** (CC BY-NC-SA 4.0). See [docs/data-and-licenses.md](docs/data-and-licenses.md).

## Docs

- [docs/evaluation.md](docs/evaluation.md): what the measurements taught
- [docs/operations.md](docs/operations.md): metrics, logs, tracing, version pinning and rollback, the load test, what is missing
- [docs/jobs.md](docs/jobs.md): analysis jobs: submit an image to a queue and fetch the result later, with the app waking from zero when one arrives
- [docs/gpu.md](docs/gpu.md): the GPU image, node pool, device plugin and scale-to-zero schedule, and what to check on a GPU node
- [docs/runbook.md](docs/runbook.md): one section per alert: what it means, what to look at, what usually fixes it
- [docs/model-cards.md](docs/model-cards.md): each served model: use, data, scores, failures
- [docs/data-and-licenses.md](docs/data-and-licenses.md): data sources, licences, what follows for the weights
- [docs/manual.md](docs/manual.md): the full reference: every pipeline, config and result
