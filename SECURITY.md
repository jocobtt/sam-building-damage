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

## Reporting a problem

Open a private security advisory on the repository (Security tab, "Report a vulnerability"). Please do not post details in a
public issue. This is a one-person project: expect a reply in days, not hours.
