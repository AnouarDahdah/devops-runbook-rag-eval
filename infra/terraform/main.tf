terraform {
  required_version = ">= 1.5.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

provider "aws" {
  region = var.aws_region
}

variable "aws_region" {
  type        = string
  default     = "eu-central-1"
  description = "Target AWS region"
}

variable "artifact_bucket_name" {
  type        = string
  default     = "devops-runbook-rag-artifacts-example"
  description = "S3 bucket name for runbooks and evaluation reports"
}

resource "aws_s3_bucket" "rag_artifacts" {
  bucket = var.artifact_bucket_name
}

output "artifact_bucket" {
  value = aws_s3_bucket.rag_artifacts.bucket
}
