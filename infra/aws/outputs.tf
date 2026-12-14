output "cluster_name" {
  description = "EKS cluster name."
  value       = module.eks.cluster_name
}

output "kubeconfig_command" {
  description = "Run this to point kubectl at the cluster."
  value       = "aws eks update-kubeconfig --name ${module.eks.cluster_name} --region ${var.region}"
}

output "artifact_bucket" {
  description = "S3 bucket for ZenML artifacts (use as the artifact store path: s3://<this>)."
  value       = aws_s3_bucket.artifacts.bucket
}

output "ecr_repository_url" {
  description = "Where to push the app image (tags are immutable)."
  value       = aws_ecr_repository.app.repository_url
}

output "workload_role_arn" {
  description = "Role the listed service accounts assume through Pod Identity."
  value       = aws_iam_role.workloads.arn
}

output "karpenter_node_role" {
  description = "IAM role of the nodes Karpenter provisions."
  value       = module.karpenter.node_iam_role_name
}

output "api_endpoint_public" {
  description = "Whether the cluster's API endpoint is reachable from outside the VPC (only from api_allowed_cidrs)."
  value       = local.api_public
}
