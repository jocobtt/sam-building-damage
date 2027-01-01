# sam_plat

Grade building damage from before/after satellite images, end to end: a **ZenML** platform that fine-tunes Segment Anything (SAM) to
outline buildings, grades each building's damage, serves the chain in a browser app, keeps the corrections people make there, watches
for drift, and only promotes a retrained model if it passes a gate. It runs on one Mac, and the same pipelines run on Kubernetes (k3s).

What sets it apart is how it was measured: held-out data, error bars on every comparison, and the chain scored the way a user meets it.
**Run that way, the best chain grades 64% of buildings correctly in new images of disasters it trained on, and 63% in nine disasters its grading model had never seen.**
Most buildings are undamaged, so that is only 4 points better than answering "no damage" for every building it finds; the reasons are in [docs/evaluation.md](docs/evaluation.md).
**Outside that dataset the grades did not hold up:** on Hurricane Ida it found 85% of buildings but graded only 21% of the damaged ones as damaged.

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
| The chain | Damage classifier alone: 0.80 accuracy. The whole chain was right on under half of all labelled buildings, because the finder missed so many. Each fix is scored pair by pair. |
| The labels | The raster labels merge buildings that touch: **about a third** of them. Training the finder on xBD's separate outlines and overlapping its windows took the chain from 0.31 to **0.56** right (familiar disasters) and 0.38 to **0.50** (unseen). The cost: more false "major or destroyed" flags. |
| False alarms | Under half of the "major or destroyed" flags were right. Favouring "no damage" to undo how training samples, and retraining on 19 disasters, took that from 0.47 to **0.58** (familiar) and 0.43 to **0.65** (unseen). The cost: minor damage is mostly missed. |
| Looking four ways | Training the finder on twice the images from more places gained nothing. Letting it look at each image four ways and vote took buildings found from 0.71 to **0.73** (familiar) and 0.69 to **0.72** (unseen), with no more false ones. |
| New disasters | On nine disasters it had not trained on, the first classifier's macro-F1 fell 0.64 → 0.51. A better recipe on the same ten disasters barely helped. |
| Outside xBD | Hurricane Ida, 87 pairs labelled by other people: the finder does better than on xBD (**0.85** of buildings found), and the damage grades are worth nothing over always answering "no damage" (0.600 against 0.594). Houses under blue tarps are mostly called undamaged. |
| Labels from the new event | 200 graded buildings from Hurricane Delta lifted damage ranking there from 0.81 to 0.87 AUROC. Trained twice more from other seeds, the gain averaged **+0.037**, under the 0.05 set beforehand, so it was not tried on Ida. |
| Satellite pretraining | A frozen aerial backbone (Satlas) beat a frozen ImageNet one by 0.018 AUROC on eight unseen disasters, under the 0.03 set beforehand. DINOv2 and DINOv3's much larger satellite version gained nothing. |
| Averaging three trainings | It ranked damage better on two unseen hurricanes (**+0.012** AUROC), but called up to 2 points fewer damaged buildings damaged, over the 1 point allowed beforehand, so it is not served. |
| Where to look first | The page lists an image's buildings by chance of damage. Seeing 80% of the damage took **54%** and **62%** of the list on two unseen hurricanes, against 75% and 80% in no order. |
| What it reads | In floods the damage classifier reads the **water around** a building, not the building (AUROC 0.57 on the building alone, 0.93 on the surroundings). A second, roofs-and-walls classifier was built from that and is better on wind damage: +0.15 accuracy on three tornadoes neither had seen (95% +0.10 to +0.20). |
| Feedback loop | Run end to end with a **simulated** reviewer: both retrains were refused by their gates, as they should have been. A pass with real human corrections has not been done. |

## What is in it

- **Pipelines** (`run.py <name>`): `train` (SAM decoder), `detector` (RT-DETR finder), `damage` (before/after classifier), `detector-feedback` and `damage-feedback`
  (retrain on reviewed corrections), `monitor` (drift), `smoke`. Each ends in a **promotion gate** that compares the candidate with the production version on the same images.
- **Registry:** ZenML model versions with a `production` stage that only moves through a gate; models carry their metrics, crop settings and drift reference.
- **App:** FastAPI + one page. One-image mode and before/after mode, per-building damage grades with a "roofs and walls" second view, fix-and-review tools,
  GeoJSON export. Corrections feed the retrain pipelines.
- **Ops:** per-image drift statistics with multiple-comparison care, a `retrain-check` that decides whether a retrain is worth starting, a weekly in-cluster monitor job,
  k3s deployment with measured memory limits, a locked-dependency image, CI (lint, tests with tiny random models, image build).
- **Evaluation code:** `sam_plat/evaluation.py` (one-to-one matching, pair bootstrap, paired differences), `experiments/evaluate_chain.py`, `score_events.py`, `damage_cues.py`, `score_structural.py`, `simulate_review.py`.
- **Operating it:** `/healthz` `/readyz` `/metrics` (Prometheus), request ids and `Server-Timing` on every answer, structured JSON access logs, OpenTelemetry spans (no exporter
  shipped), pinned model versions, one-command rollback, and a load test. One request is served at a time: p50 7.5 s alone for a dense 1024 px image on a laptop GPU (2.9 s before the finder's windows overlapped), and waiting grows with the clients; SAM's encoder is most of the compute, so it runs only on the windows that hold a box. Alerts, a Grafana dashboard and a runbook for those metrics, tested with promtool and run on the local cluster, are in [infra/observability](infra/observability/README.md). See [docs/operations.md](docs/operations.md).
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

- Everything is xBD satellite imagery: 19 disasters. The served classifier has seen them all; its score on new ones comes from two versions trained without them. Nothing is shown on other sensors or resolutions.
- Most buildings are undamaged, and always answering "no damage" would score only 4 points lower on accuracy. The grades earn their keep in finding damaged buildings:
  on a new disaster they catch about half of the major or destroyed ones, and few of those with minor damage. A "worth checking" mark points to more of it, but 4 in 5 marked buildings are fine.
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
