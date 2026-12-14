provider "aws" {
  region = var.region

  default_tags {
    tags = local.tags
  }
}

# Karpenter's controller and its node classes are installed through Helm, authenticated with a short-lived token the AWS CLI
# fetches at apply time, so no kubeconfig or long-lived credential is stored anywhere.
provider "helm" {
  kubernetes = {
    host                   = module.eks.cluster_endpoint
    cluster_ca_certificate = base64decode(module.eks.cluster_certificate_authority_data)

    exec = {
      api_version = "client.authentication.k8s.io/v1beta1"
      command     = "aws"
      args        = ["eks", "get-token", "--cluster-name", module.eks.cluster_name, "--region", var.region]
    }
  }
}
