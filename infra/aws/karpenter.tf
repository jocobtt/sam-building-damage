# Karpenter's AWS side: the controller's IAM role (Pod Identity), the role its nodes assume, and the SQS queue plus EventBridge
# rules that tell it about spot interruptions, instance health events and rebalance recommendations before AWS acts on them.
module "karpenter" {
  source  = "terraform-aws-modules/eks/aws//modules/karpenter"
  version = "21.30.2"

  cluster_name = module.eks.cluster_name

  # Nodes can pull from ECR and be managed through SSM Session Manager; nothing else.
  node_iam_role_additional_policies = {
    AmazonSSMManagedInstanceCore = "arn:${local.partition}:iam::aws:policy/AmazonSSMManagedInstanceCore"
  }
}

# The controller. It runs on the system node group (tolerating its taint) so it never depends on a node it provisioned itself.
resource "helm_release" "karpenter" {
  name       = "karpenter"
  namespace  = "kube-system"
  repository = "oci://public.ecr.aws/karpenter"
  chart      = "karpenter"
  version    = var.karpenter_chart_version

  wait = true

  values = [yamlencode({
    settings = {
      clusterName       = module.eks.cluster_name
      interruptionQueue = module.karpenter.queue_name
    }
    serviceAccount = {
      name = module.karpenter.service_account
    }
    replicas = var.system_node_count
    tolerations = [{
      key      = "CriticalAddonsOnly"
      operator = "Exists"
    }]
    controller = {
      resources = {
        requests = { cpu = "250m", memory = "512Mi" }
        limits   = { memory = "512Mi" }
      }
    }
  })]

  depends_on = [module.eks]
}

# The NodePool and EC2NodeClass objects live in a small local chart, not in raw manifests, so they plan without a running
# cluster and the same values drive them.
resource "helm_release" "karpenter_nodes" {
  name      = "karpenter-nodes"
  namespace = "kube-system"
  chart     = "${path.module}/charts/karpenter-nodes"

  values = [yamlencode({
    clusterName = module.eks.cluster_name
    nodeRole    = module.karpenter.node_iam_role_name
    amiAlias    = var.node_ami_alias
    cpuPool     = { cpuLimit = var.cpu_pool_limit }
    gpuPool     = { enabled = var.gpu_pool_enabled, gpuLimit = var.gpu_pool_limit }
    tags        = local.tags
  })]

  # The CRDs come with the controller's chart.
  depends_on = [helm_release.karpenter]
}
