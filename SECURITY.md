# Security

## What this project is, and is not

`sam_plat` is research and portfolio code. The browser app (`sam_plat/web.py`) has **no login, no rate limiting and no
TLS**. It is meant to run on your own machine, bound to `127.0.0.1` (the default). Do not expose it to a network or the
internet as it is. The container and Kubernetes bundles bind it to the pod and forward the port to your machine only.

Things the app does that you should know about:

- Images you upload are held in memory. They are copied to disk (`.local/feedback`) only when you fix or review them, and
  a log of per-image numbers (never the image or its name) is written to `.local/monitor`.
- Models are loaded from the ZenML registry named on the command line. Treat registry contents as code: a model file is
  deserialised with PyTorch, so only load weights you or someone you trust produced.
- No credentials belong in this repository. The only optional secret is a Hugging Face token, entered at a prompt and kept
  in a ZenML secret, never in a file.

## The job gateway and the queue

The asynchronous job API ([docs/jobs.md](docs/jobs.md)) has the same limits as the app, and the queue behind it has more.

- **The gateway has no login, no TLS and no per-client limits.** Anyone who can reach it can submit images, and can read any job
  whose id they know (ids are random 128-bit values, but they are the only protection). The one limit is the global one: with 50
  jobs waiting it answers 429 to everyone, so a single client can keep other people out. Uploads are capped at 40 MB and 4096 px.
- **Valkey (the queue) has no password and no TLS.** Anyone who can open its port can read the waiting images and the results,
  change job states or empty the queue. The manifests give it only a cluster-internal `ClusterIP` service; nothing in this
  repository exposes it. Keep it that way: no `LoadBalancer`, `NodePort`, Ingress or port-forward on a shared network.
- **Images and results are stored.** A waiting image sits in the queue, and the queue is persisted (`appendonly yes`) to a volume,
  so queued images and results (kept 24 hours) are on that disk until they expire. This differs from the app, which keeps uploads
  in memory.
- **No NetworkPolicies are shipped.** Any pod in the cluster can reach the gateway and the queue. On a shared cluster, add policies
  that let only the gateway and the model app talk to the queue, and put authentication and TLS (an ingress or service mesh) in
  front of the gateway before anything outside the cluster can reach it.
- **The `LoadBalancer` services in `infra/app` and `infra/k8s` are for the local Rancher Desktop cluster**, which forwards them
  to localhost only. On a cloud cluster the same manifest would publish the port: change the service type first.

## Reporting a problem

Open a private security advisory on the repository (Security tab, "Report a vulnerability"). Please do not post details in a
public issue. This is a one-person project: expect a reply in days, not hours.
