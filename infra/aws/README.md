# infra/aws: the same platform on AWS

`infra/k8s`, `infra/helm` and `infra/app` run the platform on a laptop (Rancher Desktop). This folder is the cloud layer under them:
the network, the cluster, the node autoscaler, the artifact store and the image registry, as OpenTofu/Terraform.

> **Status: validated and tested offline, never applied.** `tofu validate`, `tofu test` (every provider mocked), `tflint` and a
> `trivy config` scan pass. Nobody has run `tofu plan` against an AWS account, let alone `apply`, so the first real plan will find
> things mocks cannot (quotas, a module version that disagrees with an EKS version, IAM propagation). Read the plan before applying.

```mermaid
flowchart LR
  subgraph VPC["VPC (3 AZs)"]
    subgraph priv["private subnets"]
      sys["system node group<br/>2 x t3.medium<br/>Karpenter, CoreDNS"]
      kp["Karpenter nodes<br/>spot first, scale to zero<br/>app and pipeline pods"]
    end
    nat["NAT gateway"]
  end
  eks["EKS control plane<br/>secrets encrypted (KMS)<br/>public API only for listed CIDRs"]
  s3[("S3 artifact bucket<br/>versioned, KMS, TLS only")]
  ecr[("ECR<br/>immutable tags, scan on push")]
  q["SQS + EventBridge<br/>spot interruption events"]
  sys --- eks
  kp --- eks
  kp -- "Pod Identity role<br/>(that bucket only)" --> s3
  kp -- pull --> ecr
  q --> sys
  priv -- egress --> nat
```

## What it creates

| File | Resources |
|---|---|
| `main.tf` | VPC (private `/20` subnets, flow logs, locked-down default security group), S3 gateway endpoint, EKS cluster (KMS-encrypted secrets, all five control-plane log types, access entries, private endpoint plus a public one only for `api_allowed_cidrs`), a small tainted system node group, the EBS CSI driver |
| `karpenter.tf` | Karpenter's IAM (Pod Identity), node role, SQS interruption queue and EventBridge rules, the controller's Helm release, then the node chart below |
| `gpu.tf`, `keda.tf` | The NVIDIA device plugin (with `gpu_pool_enabled`) and KEDA (with `keda_enabled`); see [docs/gpu.md](../../docs/gpu.md) |
| `charts/karpenter-nodes` | An `EC2NodeClass` (Amazon Linux 2023 or Bottlerocket by alias, IMDSv2 with one hop, encrypted gp3 root) and two `NodePool`s: **cpu** (spot first, c/m/r families, hard vCPU ceiling, consolidation, nodes recycled every 14 days) and an optional **gpu** pool (on-demand, tainted, scales from zero) |
| `storage.tf` | Artifact bucket (block public access, no ACLs, versioning, SSE-KMS with a rotated key, TLS-only policy, lifecycle for old versions and failed uploads) and an ECR repository (immutable tags, scan on push, KMS, lifecycle) |
| `workload_iam.tf` | One role for the app and pipeline pods: read and write that bucket and use its key, nothing else; handed to named service accounts only |
| `budget.tf` | Monthly cost budget that emails at 80 % actual and 100 % forecast |

## Choices worth knowing

- **Karpenter does not run on Karpenter.** A managed node group holds Karpenter and CoreDNS; everything else scales on demand. That group is the only part of the cluster that costs money when nothing is running.
- **The ceiling is in the pools, not the budget.** A budget only emails. `cpuPool.cpuLimit` and `gpuPool.gpuLimit` stop Karpenter provisioning.
- **Spot for the CPU pool, on-demand for GPUs.** The app and short pipeline pods tolerate a node replacement; a training run does not.
- **Pod Identity, not node roles or long-lived keys.** Pods outside the listed service accounts get no AWS access; the nodes' own role can only pull images and use SSM.
- **No RHEL.** Nodes use the EKS-optimised Amazon Linux 2023 (default) or Bottlerocket. `node_ami_alias` defaults to `@latest`, which is convenient in dev and not something to run in production: pin a version.
- **The API endpoint has no open default.** `api_allowed_cidrs` has no default and refuses `0.0.0.0/0`; an empty list makes the endpoint private-only (then you need a VPN or bastion to run `kubectl`).

## Rough cost (estimate, not a quote)

Idle, in `us-east-1`, at on-demand list prices as I know them (check the AWS pricing calculator; prices change):

| | per month |
|---|---|
| EKS control plane | about $73 |
| 2 x t3.medium system nodes | about $61 |
| 1 NAT gateway (plus $0.045 per GB) | about $33 |
| 2 KMS keys, logs, a few GB of S3 | a few dollars |
| **Idle total** | **about $170** |
| Karpenter nodes | zero when nothing is pending; otherwise whatever the pods need, at most the vCPU ceiling |

`monthly_budget_usd` defaults to $250. The simplest saving is `tofu destroy` when not in use; the bucket is the one thing to empty first.

## Use

```bash
cd infra/aws
cp terraform.tfvars.example terraform.tfvars   # fill in api_allowed_cidrs and an alert email
tofu init
tofu plan -out plan.out                        # read it
tofu apply plan.out                            # creates real resources that cost money
$(tofu output -raw kubeconfig_command)
```

For anything shared, copy `backend.tf.example` to `backend.tf` first so the state lives in a versioned, private S3 bucket with locking.

**After the apply, to move the platform here** (not done, and not automated): push the app image to the ECR repository, point
ZenML's artifact store at `s3://<artifact_bucket>` and the app's `serviceAccountName` at one of `workload_service_accounts`, and set
the node selectors or tolerations of GPU pods. The manifests in `infra/app` still target the local cluster.

## Checks

```bash
tofu fmt -check -recursive && tofu init -backend=false && tofu validate
tofu test                                   # 7 plan-time tests; providers are mocked, no account is touched
tflint
trivy config --skip-dirs .terraform .       # two accepted findings in the modules: see .trivyignore
helm lint charts/karpenter-nodes
```

`tests/test_infra_aws.py` (in the Python suite) checks, without OpenTofu: no account ids or keys in the files, exact module versions,
a lock file, documented variables, no default for the API CIDRs, example files only, and that the node chart renders with a ceiling on every pool.

## Not covered

No DNS or TLS ingress, no cluster autoscaling for the system group, no Prometheus or log shipping (see `docs/operations.md`),
no cross-account or multi-region setup, no state-bucket bootstrap, no NVIDIA device plugin (the GPU pool needs it). Kubernetes
versions move quickly: check the EKS support calendar and Karpenter's compatibility table before the first apply.

**Checked against Kubernetes 1.36, 2026-12-15** (from the projects' own pages, not by an apply: no AWS account was used):

| | pinned | what the project says |
|---|---|---|
| EKS | 1.36 (the default) | available since 2026-06-02; 14 months of standard support, so about August 2027 (counted, not published). 1.37 is already available. |
| `terraform-aws-modules/eks` (cluster and Karpenter sub-module) | 21.30.2 | the newest release (2026-11-17). It has no Kubernetes table: the version string goes to the EKS API. Add-ons are resolved per cluster version at plan time (`most_recent`). |
| Karpenter | 1.15.4 | needs 1.13 or later for Kubernetes 1.36; 1.15.4 is the newest release. 1.15 is a regular release (supported until 1.16 is published); the LTS line is 1.14, supported to July 2027. |
| KEDA | 2.21.1 | 2.21 is tested on Kubernetes 1.34 to 1.36, so 1.37 would need a newer KEDA. Also run on a local k3s 1.36. |
| NVIDIA device plugin | 0.20.2 | the newest release; its Kubernetes 1.36 support was not looked up beyond that. |

The 1.36 release notes' breaking items (`gitRepo` volumes removed, strict IP/CIDR validation, `externalIPs` deprecated) do not touch these
manifests, which use only stable APIs; the same manifests also run on a local k3s 1.36.7. `tofu validate`, `tofu test` and
`tests/test_infra_aws.py` pass. **Not checked:** an apply. The add-on versions for 1.36, the AL2023 AMI for 1.36 (`al2023@latest`
resolves at launch) and the NVIDIA AMI variant need an AWS account to look up; nothing here has run on EKS.
