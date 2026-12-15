# Running on a GPU

The app picks CUDA when it is there, and the encoder is what a GPU speeds up: on the CPU pod a real 1024 px xBD image takes about 20 s
alone (`docs/operations.md`). This is everything that is in place to run it on a GPU node, and what has and has not been checked.

**Nothing here has run on a GPU.** The laptop has no CUDA and the local cluster has no GPU. What is verified is listed at the bottom; the
first real run (below) is what turns the rest into facts.

## What is in place

| Piece | Where | What it does |
|---|---|---|
| CUDA image | `infra/docker/Dockerfile.app`, `make gpu-image` | `--build-arg TORCH_BACKEND=cu132` reinstalls the locked torch version from PyTorch's CUDA 13.2 index; every other package stays at its locked version (`-c` from `uv export`), and the build asserts it ended with `torch==<locked>+cu132` built for CUDA. `uv.lock` is unchanged and the default build is still CPU. |
| GPU pool | `infra/aws/charts/karpenter-nodes` (`gpu_pool_enabled`) | Tainted (`nvidia.com/gpu`), one g5/g6 GPU per node, on demand, scale from zero, empty nodes removed after 5 minutes, at most `gpu_pool_limit` GPUs. |
| Device plugin | `infra/aws/gpu.tf` (installed with the pool) | The DaemonSet that makes the node advertise `nvidia.com/gpu`. Pinned to the pool's label, because the chart's default selector needs labels nothing here sets. |
| App overlay | `infra/app-gpu` | The same pod as `infra/app`, with `--device=cuda`, a limit of one `nvidia.com/gpu`, the pool's node selector and the toleration for its taint. |
| Schedule | `infra/app-autoscale`, `infra/aws/keda.tf` (`keda_enabled`) | KEDA scales the app to zero outside weekdays 08:00-18:00 UTC, and keeps it up while a request holds the model. |
| Loud failure | `sam_plat/modeling.py` | `--device cuda` with no GPU is an error that says what to check, not a quiet run on the CPU. |
| Metric | `sam_gpu_memory_bytes{kind=peak_allocated\|reserved}` | Only on a GPU pod. What the GPU memory needs to be sized from. |
| `SamDown` | `infra/observability` | No longer fires while the Deployment is scaled to zero. |

## Putting it on EKS

None of this is automated, and `infra/aws` has not been applied (its README has the order). For the GPU pieces:

1. In `terraform.tfvars`: `gpu_pool_enabled = true`, and `keda_enabled = true` for the schedule. Apply, reading the plan first.
2. Build and push the image: `make gpu-image` builds `sam-app:cuda` for `linux/amd64` (the target nodes are x86). On an Apple-silicon Mac that runs under emulation and downloads several GB of CUDA wheels, so it is slow; CI's `gpu-image` job builds it on a Linux runner. Push it to the ECR repository from `infra/aws`.
3. Apply the overlay with that image: `kubectl kustomize infra/app-gpu | sed 's#image: sam-app:dev#image: <ecr-uri>@<digest>#' | kubectl apply -f -`. The pod also needs the same `serviceAccountName` change the AWS README describes, and the Prometheus address in `infra/app-autoscale/scaledobject.yaml` is the local stack's: point it at yours.
4. Hold it up to test out of hours: `kubectl -n sam-app annotate scaledobject/sam-app autoscaling.keda.sh/paused-replicas=1 --overwrite`; release with `...paused-replicas-`.

A cold start is a new node (minutes), a large image pull (the CUDA image is several GB), then loading three models. The startup probe allows 15 minutes.

## The first real run: what to check, in order

1. The node comes up and `kubectl describe node` shows `nvidia.com/gpu: 1` under capacity. If the pod stays Pending, it is the device plugin or the node selector, in that order: `kubectl -n kube-system get ds nvidia-device-plugin`.
2. The pod starts. The error `--device cuda was requested but torch ... sees no GPU` means the image has a CPU torch, the pod did not get a GPU, or the node's driver is older than CUDA 13 needs (`nvidia-smi` on the node). The driver requirement is the likeliest surprise: it depends on the AMI release.
3. `/api/info` says `"device": "cuda"`; the ready log line has `device=cuda`.
4. The load test (`make load-test` with a real image) and `make encode-savings`, which say what the GPU bought. Record the numbers in `operations.md` next to the CPU ones.
5. `sam_gpu_memory_bytes` after a few analyses: the real GPU memory need. Then the pod's host-memory request and limit (still the CPU pod's 3 and 6 GiB) and the SLO numbers in `infra/observability` are re-derived, not carried over.
6. Whether fp16 (`--encoder-precision fp16`) is worth it, only after the same held-out comparison the CPU decision used. It is off in the overlay.

## What this does not do

- **Wake on demand for the browser.** A schedule is not scaling on the first request: out of hours the browser app does not answer, and its Service refuses connections. Waking on the first *request* would need a request-holding proxy (KEDA's HTTP add-on, which is beta). What does wake the app is a *job* submitted to the always-on gateway: see [jobs.md](jobs.md).
- **Triton Inference Server.** Deliberately not yet. Only the encoder is heavy, and the rest of the pipeline (detector, SAM prompts, damage classifier) would have to be rebuilt as a Triton ensemble, with exported models proved equal to the PyTorch ones. Revisit when a GPU measurement shows the card idle between requests, or when batching across users or TensorRT is worth that.
- **GPU observability.** The app reports its own GPU memory; utilisation and temperature come from NVIDIA's DCGM exporter, which is not installed, so there is no GPU utilisation panel or alert.
- **The weekly monitor job on EKS.** It mounts the same ReadWriteOnce volume as the app. An EBS volume attaches to one node, so on a cluster where the app sits on a GPU node the job, scheduled elsewhere, cannot mount it. Needs a shared filesystem (EFS) or the job moved to the app's node. Not a problem on the single-node local cluster.
- **More than one GPU.** One model, one accelerator, `maxReplicaCount: 1`.

## What is verified

On the laptop, without a GPU: the device-error and GPU-memory unit tests; the overlay and the scale-to-zero component render and
agree with the base, the NodePool's label and taint, and the app's metric names (`tests/test_gpu.py`; deliberately broken copies fail
it); `tofu validate`, `tofu test` (the plugin and KEDA appear only when asked for, and the plugin is pinned to the pool's label),
`tflint` and `helm lint` pass; the CUDA install resolves for `linux/x86_64` with every other package at its locked version (resolution
only, nothing was installed); `SamDown`'s exception for a deliberate zero is covered by promtool tests, one of which fails when
the exception is removed.

**Verified on the local cluster (KEDA 2.21.1 on k3s, CPU app, 2026-12-14):** the scaler, with its two triggers as in `infra/app-autoscale`
(only the cooldown was shortened to 60 s for the test, and the window moved to be around the current time), was read as healthy by KEDA (it
could query the local Prometheus); the app went 0 to 1 within about 30 s of the window opening and was ready 20 s later (models cached on
the volume); with the window closed, 3.5 minutes of back-to-back real-image analyses (nine, all 200, 20-26 s each) kept it at 1, and
it went to 0 about 90 s after the last one; `paused-replicas=1` took it from 0 to 1 within seconds and removing the annotation returned
it to 0 straight away (it does not wait for the cooldown, so release the hold when nobody is mid-request); and with the pod gone and the
Deployment at 0, the `SamDown` expression evaluated to nothing while the same query without its exception returned the alert.
The test ran on Kubernetes 1.32, which KEDA warned is older than the 1.34 it is tested on, and worked regardless. The cluster has since
been upgraded to 1.36.7 (below), and the same scale-down (idle app, closed window, 1 to 0 on the first poll) was repeated there.

**Not verified:** a CUDA image build (the recipe resolves but was not built, and the CI job has not run), anything on a GPU, the
device plugin on a real node, the driver requirement, the real 5-minute cooldown (the test used 60 s), the schedule across a real 08:00 or
18:00 boundary, the schedule with a GPU node (a new node and a large image pull between wake-up and ready), any of it on EKS.
