variable "region" {
  description = "AWS region. The default is a commercial region; for GovCloud use a us-gov-* region (partitions are handled in the policies)."
  type        = string
  default     = "us-east-1"
}

variable "name" {
  description = "Name prefix for everything created, and the EKS cluster's name."
  type        = string
  default     = "sam-plat"

  validation {
    condition     = can(regex("^[a-z][a-z0-9-]{1,30}$", var.name))
    error_message = "Use lower-case letters, digits and hyphens, starting with a letter (S3 and ECR names derive from it)."
  }
}

variable "environment" {
  description = "Environment label used in tags and in the artifact bucket's name."
  type        = string
  default     = "dev"
}

variable "tags" {
  description = "Extra tags on every resource that takes tags."
  type        = map(string)
  default     = {}
}

# ---- network ------------------------------------------------------------------------------------------------------

variable "vpc_cidr" {
  description = "CIDR of the VPC."
  type        = string
  default     = "10.42.0.0/16"
}

variable "az_count" {
  description = "Availability zones to spread over (two is the least EKS accepts)."
  type        = number
  default     = 3

  validation {
    condition     = var.az_count >= 2 && var.az_count <= 6
    error_message = "az_count must be between 2 and 6."
  }
}

variable "single_nat_gateway" {
  description = "One NAT gateway shared by every AZ (about $33 a month) instead of one per AZ. Cheaper, and an AZ outage then takes out egress for all. Set false for production."
  type        = bool
  default     = true
}

# ---- cluster ------------------------------------------------------------------------------------------------------

variable "kubernetes_version" {
  description = "EKS Kubernetes version. Check the EKS support calendar and the Karpenter compatibility matrix before changing it."
  type        = string
  default     = "1.36"
}

variable "api_allowed_cidrs" {
  description = "CIDRs allowed to reach the cluster's public API endpoint (for example your office or VPN, as 203.0.113.7/32). No default on purpose: the open internet is not an acceptable answer, and an empty list makes the endpoint private-only."
  type        = list(string)

  validation {
    condition     = !contains(var.api_allowed_cidrs, "0.0.0.0/0") && alltrue([for c in var.api_allowed_cidrs : can(cidrnetmask(c))])
    error_message = "Every entry must be a valid CIDR, and 0.0.0.0/0 is refused. Use an empty list for a private-only endpoint."
  }
}

variable "system_node_instance_types" {
  description = "Instance types of the small always-on node group that runs Karpenter itself, CoreDNS and the other system pods. Karpenter cannot provision the node it runs on, so this group is managed by EKS instead."
  type        = list(string)
  default     = ["t3.medium"]
}

variable "system_node_count" {
  description = "Size of the system node group. Two keeps Karpenter and CoreDNS available through a node replacement."
  type        = number
  default     = 2
}

# ---- Karpenter ----------------------------------------------------------------------------------------------------

variable "karpenter_chart_version" {
  description = "Version of the Karpenter Helm chart (and so of its CRDs). Upgrades go through the upgrade guide, one minor version at a time."
  type        = string
  default     = "1.15.4"
}

variable "node_ami_alias" {
  description = "Karpenter AMI alias for provisioned nodes: al2023@<version> or bottlerocket@<version>. `@latest` follows new AMIs the moment they are released and is fine for a dev cluster; pin a version (for example al2023@v20261201) for anything you cannot afford to have change under you."
  type        = string
  default     = "al2023@latest"

  validation {
    condition     = can(regex("^(al2023|bottlerocket)@(latest|v[0-9]+(\\.[0-9]+)*)$", var.node_ami_alias))
    error_message = "Use al2023@latest, al2023@v<date> or the same for bottlerocket."
  }
}

variable "cpu_pool_limit" {
  description = "Ceiling on the CPUs the general (CPU) pool may provision in total. This, not the instance type, is what bounds the bill if something scales out of control."
  type        = number
  default     = 32
}

variable "gpu_pool_enabled" {
  description = "Create a GPU pool (tainted, scale-from-zero) and install the NVIDIA device plugin that lets pods on it request a GPU."
  type        = bool
  default     = false
}

variable "gpu_pool_limit" {
  description = "Ceiling on the GPUs the GPU pool may provision in total."
  type        = number
  default     = 2
}

variable "nvidia_device_plugin_chart_version" {
  description = "Version of the NVIDIA k8s-device-plugin Helm chart (installed when gpu_pool_enabled)."
  type        = string
  default     = "0.20.2"
}

variable "keda_enabled" {
  description = "Install KEDA, which infra/app-autoscale uses to scale the app to zero outside working hours."
  type        = bool
  default     = false
}

variable "keda_chart_version" {
  description = "Version of the KEDA Helm chart (installed when keda_enabled)."
  type        = string
  default     = "2.21.1"
}

# ---- workloads ----------------------------------------------------------------------------------------------------

variable "workload_service_accounts" {
  description = "Kubernetes service accounts (namespace/name) that get the artifact-bucket role through EKS Pod Identity. Pods that use another service account get no AWS access."
  type = list(object({
    namespace = string
    name      = string
  }))
  default = [
    { namespace = "sam-app", name = "sam-app" },
    { namespace = "zenml", name = "zenml" },
    { namespace = "zenml-runs", name = "zenml-runs" },
  ]
}

variable "artifact_retention_days" {
  description = "Days to keep old versions of overwritten or deleted artifacts before S3 removes them."
  type        = number
  default     = 90
}

variable "ecr_images_to_keep" {
  description = "Tagged images kept in the container repository; older ones expire."
  type        = number
  default     = 20
}

# ---- cost ---------------------------------------------------------------------------------------------------------

variable "monthly_budget_usd" {
  description = "Monthly cost budget for resources tagged with this stack's `Project` tag, in USD. 0 creates no budget."
  type        = number
  default     = 250
}

variable "budget_alert_emails" {
  description = "Who is emailed at 80 % of the budget (actual) and at 100 % (forecast). Required when a budget is set."
  type        = list(string)
  default     = []

  validation {
    condition     = alltrue([for e in var.budget_alert_emails : can(regex("^[^@\\s]+@[^@\\s]+$", e))])
    error_message = "Each entry must look like an email address."
  }
}
