# What a pod needs, besides the node, to be handed a GPU. Karpenter starts a g5/g6 node from the GPU pool when a pod asks for
# `nvidia.com/gpu`; the EKS accelerated AMI that node boots has the NVIDIA driver and container runtime. What it does not have is
# the device plugin, the DaemonSet that tells the kubelet the node has GPUs to hand out. Without it the pod stays Pending forever.
resource "helm_release" "nvidia_device_plugin" {
  count = var.gpu_pool_enabled ? 1 : 0

  name       = "nvidia-device-plugin"
  namespace  = "kube-system"
  repository = "https://nvidia.github.io/k8s-device-plugin"
  chart      = "nvidia-device-plugin"
  version    = var.nvidia_device_plugin_chart_version

  wait = true

  values = [yamlencode({
    # Only on the GPU pool's nodes, found by the label its NodePool puts on them. The chart's default looks for a label that
    # Node Feature Discovery adds, and nothing here installs that, so the default would match no node at all.
    nodeSelector = { "sam-plat/pool" = "gpu" }
    affinity     = null
    tolerations = [{
      key      = "nvidia.com/gpu"
      operator = "Exists"
      effect   = "NoSchedule"
    }]
    gfd = { enabled = false }
    nfd = { enabled = false }
  })]

  # The GPU pool's NodePool comes from the same chart as the CPU one.
  depends_on = [helm_release.karpenter_nodes]
}
