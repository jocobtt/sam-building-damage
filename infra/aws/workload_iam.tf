# What the application's pods may do in AWS: read and write the artifact bucket, and nothing else. EKS Pod Identity hands the role
# to a named service account only, so a pod that uses any other service account (or the node's role) cannot use it.
data "aws_iam_policy_document" "artifacts_access" {
  statement {
    sid       = "ListTheBucket"
    actions   = ["s3:ListBucket", "s3:GetBucketLocation", "s3:ListBucketMultipartUploads"]
    resources = [aws_s3_bucket.artifacts.arn]
  }

  statement {
    sid = "ReadAndWriteObjects"
    actions = [
      "s3:GetObject",
      "s3:GetObjectVersion",
      "s3:PutObject",
      "s3:DeleteObject",
      "s3:AbortMultipartUpload",
      "s3:ListMultipartUploadParts",
    ]
    resources = ["${aws_s3_bucket.artifacts.arn}/*"]
  }

  statement {
    sid       = "UseTheBucketsKey"
    actions   = ["kms:Decrypt", "kms:Encrypt", "kms:GenerateDataKey", "kms:DescribeKey"]
    resources = [aws_kms_key.artifacts.arn]
  }
}

resource "aws_iam_role" "workloads" {
  name               = "${var.name}-workloads"
  assume_role_policy = data.aws_iam_policy_document.pods_assume.json
}

resource "aws_iam_role_policy" "workloads" {
  name   = "artifact-bucket"
  role   = aws_iam_role.workloads.id
  policy = data.aws_iam_policy_document.artifacts_access.json
}

resource "aws_eks_pod_identity_association" "workloads" {
  for_each = { for sa in var.workload_service_accounts : "${sa.namespace}/${sa.name}" => sa }

  cluster_name    = module.eks.cluster_name
  namespace       = each.value.namespace
  service_account = each.value.name
  role_arn        = aws_iam_role.workloads.arn
}
