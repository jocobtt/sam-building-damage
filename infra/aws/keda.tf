# KEDA scales a Deployment on a schedule or a metric, including to zero (infra/app-autoscale). Off by default: nothing else
# here needs it, and it adds an operator, a metrics API server and an admission webhook to the system nodes.
resource "helm_release" "keda" {
  count = var.keda_enabled ? 1 : 0

  name             = "keda"
  namespace        = "keda"
  create_namespace = true
  repository       = "https://kedacore.github.io/charts"
  chart            = "keda"
  version          = var.keda_chart_version

  wait = true

  values = [yamlencode({
    # Like Karpenter's controller: on the system node group, so it never depends on a node it scales away.
    operator      = { tolerations = [{ key = "CriticalAddonsOnly", operator = "Exists" }] }
    metricsServer = { tolerations = [{ key = "CriticalAddonsOnly", operator = "Exists" }] }
    webhooks      = { tolerations = [{ key = "CriticalAddonsOnly", operator = "Exists" }] }
  })]

  depends_on = [module.eks]
}
