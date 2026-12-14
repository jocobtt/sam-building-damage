# Plan-time checks with every provider mocked: no AWS account, credentials or network are involved and nothing is created.
# Run with `tofu test` (OpenTofu 1.8+ or Terraform 1.7+) from infra/aws.

mock_provider "aws" {
  mock_data "aws_availability_zones" {
    defaults = {
      names = ["us-east-1a", "us-east-1b", "us-east-1c", "us-east-1d"]
    }
  }

  mock_data "aws_caller_identity" {
    defaults = {
      account_id = "123456789012"
      arn        = "arn:aws:iam::123456789012:user/example"
      user_id    = "AIDAEXAMPLE"
    }
  }

  mock_data "aws_partition" {
    defaults = {
      partition  = "aws"
      dns_suffix = "amazonaws.com"
    }
  }

  mock_data "aws_iam_policy_document" {
    defaults = {
      json = "{\"Version\":\"2012-10-17\",\"Statement\":[]}"
    }
  }

  mock_data "aws_iam_session_context" {
    defaults = {
      issuer_arn = "arn:aws:iam::123456789012:role/example"
    }
  }

  # The provider validates ARNs even when mocked, and mocked ARNs are random strings, so give each type a well-formed one.
  mock_resource "aws_iam_role" {
    defaults = { arn = "arn:aws:iam::123456789012:role/mock" }
  }

  mock_resource "aws_iam_policy" {
    defaults = { arn = "arn:aws:iam::123456789012:policy/mock" }
  }

  mock_resource "aws_cloudwatch_log_group" {
    defaults = { arn = "arn:aws:logs:us-east-1:123456789012:log-group:mock" }
  }

  mock_resource "aws_kms_key" {
    defaults = { arn = "arn:aws:kms:us-east-1:123456789012:key/00000000-0000-0000-0000-000000000000" }
  }

  mock_resource "aws_sqs_queue" {
    defaults = { arn = "arn:aws:sqs:us-east-1:123456789012:mock" }
  }

  mock_resource "aws_s3_bucket" {
    defaults = { arn = "arn:aws:s3:::mock" }
  }

  mock_resource "aws_eks_cluster" {
    defaults = {
      arn                   = "arn:aws:eks:us-east-1:123456789012:cluster/mock"
      endpoint              = "https://MOCK.gr7.us-east-1.eks.amazonaws.com"
      certificate_authority = [{ data = "bW9jaw==" }]
      identity              = [{ oidc = [{ issuer = "https://oidc.eks.us-east-1.amazonaws.com/id/MOCK" }] }]
    }
  }

  mock_resource "aws_launch_template" {
    defaults = { id = "lt-0123456789abcdef0" }
  }

  mock_resource "aws_ecr_repository" {
    defaults = { arn = "arn:aws:ecr:us-east-1:123456789012:repository/mock" }
  }
}

mock_provider "helm" {}

# The EKS module reads the cluster's OIDC certificate over the network; mocked, it never leaves the machine.
mock_provider "tls" {
  mock_data "tls_certificate" {
    defaults = {
      certificates = [{ sha1_fingerprint = "0000000000000000000000000000000000000000" }]
    }
  }
}

variables {
  api_allowed_cidrs = ["203.0.113.7/32"]
}

run "defaults_plan_and_are_safe" {
  command = plan

  assert {
    condition     = aws_s3_bucket_public_access_block.artifacts.block_public_acls && aws_s3_bucket_public_access_block.artifacts.block_public_policy && aws_s3_bucket_public_access_block.artifacts.ignore_public_acls && aws_s3_bucket_public_access_block.artifacts.restrict_public_buckets
    error_message = "The artifact bucket must block every kind of public access."
  }

  assert {
    condition     = aws_s3_bucket_versioning.artifacts.versioning_configuration[0].status == "Enabled"
    error_message = "Artifacts must be versioned: it is what makes an overwritten model recoverable."
  }

  assert {
    condition     = aws_ecr_repository.app.image_tag_mutability == "IMMUTABLE" && aws_ecr_repository.app.image_scanning_configuration[0].scan_on_push
    error_message = "Image tags must be immutable and images scanned on push."
  }

  assert {
    condition     = aws_s3_bucket.artifacts.bucket == "sam-plat-dev-artifacts-123456789012"
    error_message = "The bucket name is derived from the stack name, environment and account."
  }

  assert {
    condition     = length(aws_eks_pod_identity_association.workloads) == 3
    error_message = "One Pod Identity association per listed service account."
  }

  assert {
    condition     = length(aws_budgets_budget.monthly) == 0
    error_message = "No budget without alert emails (a budget nobody hears is not an alarm)."
  }
}

run "a_budget_needs_somebody_to_email" {
  command = plan

  variables {
    budget_alert_emails = ["ops@example.com"]
  }

  assert {
    condition     = length(aws_budgets_budget.monthly) == 1 && aws_budgets_budget.monthly[0].limit_amount == "250"
    error_message = "A budget is created once there is an address to tell."
  }
}

run "the_open_internet_is_refused_as_an_api_endpoint" {
  command = plan

  variables {
    api_allowed_cidrs = ["0.0.0.0/0"]
  }

  expect_failures = [var.api_allowed_cidrs]
}

run "a_malformed_cidr_is_refused" {
  command = plan

  variables {
    api_allowed_cidrs = ["not-a-cidr"]
  }

  expect_failures = [var.api_allowed_cidrs]
}

run "an_unpinned_ami_alias_must_still_name_a_real_family" {
  command = plan

  variables {
    node_ami_alias = "rhel8@latest"
  }

  expect_failures = [var.node_ami_alias]
}

run "private_only_endpoint_with_no_cidrs" {
  command = plan

  variables {
    api_allowed_cidrs = []
  }

  assert {
    condition     = output.api_endpoint_public == false
    error_message = "An empty CIDR list must make the API endpoint private-only."
  }
}

run "listed_cidrs_open_the_public_endpoint" {
  command = plan

  assert {
    condition     = output.api_endpoint_public == true
    error_message = "A listed CIDR must open the public endpoint (to those CIDRs only: the variable refuses 0.0.0.0/0)."
  }
}

run "gpu_and_scaling_add_ons_are_off_by_default" {
  command = plan

  assert {
    condition     = length(helm_release.nvidia_device_plugin) == 0 && length(helm_release.keda) == 0
    error_message = "Neither the GPU device plugin nor KEDA is installed unless asked for."
  }
}

run "a_gpu_pool_brings_the_device_plugin_to_its_own_nodes" {
  command = plan

  variables {
    gpu_pool_enabled = true
  }

  assert {
    condition     = length(helm_release.nvidia_device_plugin) == 1 && helm_release.nvidia_device_plugin[0].version == "0.20.2"
    error_message = "A GPU pool without the device plugin leaves GPU pods Pending: enabling one installs the other."
  }

  assert {
    condition     = strcontains(helm_release.nvidia_device_plugin[0].values[0], "sam-plat/pool")
    error_message = "The plugin must be pinned to the GPU pool's label: its default selector (an NFD label) matches nothing here."
  }
}

run "keda_is_installed_when_asked" {
  command = plan

  variables {
    keda_enabled = true
  }

  assert {
    condition     = length(helm_release.keda) == 1 && helm_release.keda[0].namespace == "keda"
    error_message = "keda_enabled installs KEDA into its own namespace."
  }
}
