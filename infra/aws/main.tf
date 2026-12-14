data "aws_availability_zones" "available" {
  state = "available"

  filter {
    name   = "opt-in-status"
    values = ["opt-in-not-required"]
  }
}

data "aws_caller_identity" "current" {}
data "aws_partition" "current" {}

locals {
  # The public API endpoint exists only if somebody is allowed to reach it.
  api_public = length(var.api_allowed_cidrs) > 0
  azs        = slice(data.aws_availability_zones.available.names, 0, var.az_count)
  account_id = data.aws_caller_identity.current.account_id
  partition  = data.aws_partition.current.partition

  tags = merge(var.tags, {
    Project     = var.name
    Environment = var.environment
    ManagedBy   = "opentofu"
  })

  # Karpenter finds the subnets and security group for its nodes by this tag.
  discovery_tag = { "karpenter.sh/discovery" = var.name }
}

# ---- network ------------------------------------------------------------------------------------------------------

module "vpc" {
  source  = "terraform-aws-modules/vpc/aws"
  version = "6.9.0"

  name = var.name
  cidr = var.vpc_cidr
  azs  = local.azs

  # /20 private subnets (4,091 addresses each: pods get VPC addresses), small public subnets for the NAT and load balancers.
  private_subnets = [for i, _ in local.azs : cidrsubnet(var.vpc_cidr, 4, i)]
  public_subnets  = [for i, _ in local.azs : cidrsubnet(var.vpc_cidr, 8, 200 + i)]

  enable_nat_gateway     = true
  single_nat_gateway     = var.single_nat_gateway
  one_nat_gateway_per_az = !var.single_nat_gateway

  enable_dns_hostnames = true
  enable_dns_support   = true

  # Every packet dropped or let through, for after the fact. 14 days is cheap and enough to investigate with.
  enable_flow_log                                 = true
  create_flow_log_cloudwatch_log_group            = true
  create_flow_log_cloudwatch_iam_role             = true
  flow_log_cloudwatch_log_group_retention_in_days = 14

  # The default security group allows nothing, so nothing lands in it by accident.
  manage_default_security_group  = true
  default_security_group_ingress = []
  default_security_group_egress  = []

  public_subnet_tags  = { "kubernetes.io/role/elb" = 1 }
  private_subnet_tags = merge(local.discovery_tag, { "kubernetes.io/role/internal-elb" = 1 })
}

# Artifact and image traffic to S3 stays on the AWS network and off the NAT gateway (which charges per GB).
resource "aws_vpc_endpoint" "s3" {
  vpc_id            = module.vpc.vpc_id
  service_name      = "com.amazonaws.${var.region}.s3"
  vpc_endpoint_type = "Gateway"
  route_table_ids   = module.vpc.private_route_table_ids

  tags = { Name = "${var.name}-s3" }
}

# ---- cluster ------------------------------------------------------------------------------------------------------

module "eks" {
  source  = "terraform-aws-modules/eks/aws"
  version = "21.30.2"

  name               = var.name
  kubernetes_version = var.kubernetes_version

  vpc_id     = module.vpc.vpc_id
  subnet_ids = module.vpc.private_subnets

  # Private from inside the VPC; the public endpoint, if any, only answers the listed CIDRs.
  endpoint_private_access      = true
  endpoint_public_access       = local.api_public
  endpoint_public_access_cidrs = var.api_allowed_cidrs

  # Whoever runs the apply can administer the cluster. Everyone else goes through access entries, not the aws-auth ConfigMap.
  enable_cluster_creator_admin_permissions = true

  # Kubernetes Secrets encrypted with a key we own (the module creates it, rotates it yearly).
  create_kms_key                         = true
  enable_kms_key_rotation                = true
  enabled_log_types                      = ["api", "audit", "authenticator", "controllerManager", "scheduler"]
  cloudwatch_log_group_retention_in_days = 30

  addons = {
    # Networking and the Pod Identity agent must exist before any node can become ready.
    vpc-cni = {
      before_compute = true
    }
    eks-pod-identity-agent = {
      before_compute = true
    }
    kube-proxy = {}
    coredns    = {}
    aws-ebs-csi-driver = {
      pod_identity_association = [{
        role_arn        = aws_iam_role.ebs_csi.arn
        service_account = "ebs-csi-controller-sa"
      }]
    }
  }

  eks_managed_node_groups = {
    # Runs Karpenter, CoreDNS and the other system pods. Karpenter cannot start the node it runs on, so this group is the
    # one thing in the cluster that is not elastic. Everything else (the app, pipeline pods) lands on Karpenter's nodes.
    system = {
      ami_type       = "AL2023_x86_64_STANDARD"
      instance_types = var.system_node_instance_types
      min_size       = var.system_node_count
      max_size       = var.system_node_count + 1
      desired_size   = var.system_node_count

      labels = { "sam-plat/role" = "system" }

      # Only pods that tolerate this run here, so workloads cannot crowd out the controller.
      taints = {
        critical = {
          key    = "CriticalAddonsOnly"
          value  = "true"
          effect = "NO_SCHEDULE"
        }
      }
    }
  }

  # The node security group carries the discovery tag so Karpenter's nodes join it.
  node_security_group_tags = local.discovery_tag
}

# The EBS CSI driver's role (Pod Identity): lets the cluster create and attach volumes for PersistentVolumeClaims.
data "aws_iam_policy_document" "pods_assume" {
  statement {
    actions = ["sts:AssumeRole", "sts:TagSession"]

    principals {
      type        = "Service"
      identifiers = ["pods.eks.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "ebs_csi" {
  name               = "${var.name}-ebs-csi"
  assume_role_policy = data.aws_iam_policy_document.pods_assume.json
}

resource "aws_iam_role_policy_attachment" "ebs_csi" {
  role       = aws_iam_role.ebs_csi.name
  policy_arn = "arn:${local.partition}:iam::aws:policy/service-role/AmazonEBSCSIDriverPolicy"
}
