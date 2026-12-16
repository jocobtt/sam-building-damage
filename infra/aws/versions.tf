terraform {
  # Run and tested with OpenTofu 1.13.10 (the version CI pins). 1.10.0 is known not to work: `tofu test` panics in the
  # mocked-provider plan. Nothing between 1.10 and 1.13 was tried, so the floor is the release that was.
  required_version = ">= 1.13.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
    helm = {
      source  = "hashicorp/helm"
      version = "~> 3.0"
    }
  }
}
