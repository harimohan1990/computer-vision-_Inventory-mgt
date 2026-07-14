# ─────────────────────────────────────────────────────────────────────────────
# AI-ITAMS Terraform — AWS Infrastructure
# Production-ready IaC for EKS + RDS + ElastiCache + MSK + OpenSearch
# ─────────────────────────────────────────────────────────────────────────────

terraform {
  required_version = ">= 1.7.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
    kubernetes = {
      source  = "hashicorp/kubernetes"
      version = "~> 2.0"
    }
    helm = {
      source  = "hashicorp/helm"
      version = "~> 2.0"
    }
  }
  backend "s3" {
    bucket         = "itams-terraform-state"
    key            = "production/terraform.tfstate"
    region         = "us-east-1"
    encrypt        = true
    dynamodb_table = "itams-terraform-locks"
  }
}

provider "aws" {
  region = var.aws_region
  default_tags {
    tags = {
      Project     = "AI-ITAMS"
      Environment = var.environment
      ManagedBy   = "Terraform"
      Owner       = "platform-team"
    }
  }
}

# ─────────────────────────────────────────────────────────────────────────────
# Variables
# ─────────────────────────────────────────────────────────────────────────────

variable "aws_region" {
  default = "us-east-1"
}

variable "environment" {
  default = "production"
}

variable "cluster_name" {
  default = "itams-eks"
}

variable "vpc_cidr" {
  default = "10.0.0.0/16"
}

variable "postgres_instance_class" {
  default = "db.r6g.2xlarge"   # 8 vCPU, 64GB RAM
}

variable "redis_node_type" {
  default = "cache.r7g.xlarge" # 4 vCPU, 26GB RAM
}

# ─────────────────────────────────────────────────────────────────────────────
# VPC
# ─────────────────────────────────────────────────────────────────────────────

module "vpc" {
  source  = "terraform-aws-modules/vpc/aws"
  version = "~> 5.0"

  name = "itams-vpc"
  cidr = var.vpc_cidr

  azs             = ["us-east-1a", "us-east-1b", "us-east-1c"]
  private_subnets = ["10.0.1.0/24", "10.0.2.0/24", "10.0.3.0/24"]
  public_subnets  = ["10.0.101.0/24", "10.0.102.0/24", "10.0.103.0/24"]

  enable_nat_gateway   = true
  single_nat_gateway   = false  # HA: one NAT per AZ
  enable_dns_hostnames = true
  enable_dns_support   = true

  # EKS requirements
  private_subnet_tags = {
    "kubernetes.io/cluster/${var.cluster_name}" = "shared"
    "kubernetes.io/role/internal-elb"           = "1"
  }
  public_subnet_tags = {
    "kubernetes.io/cluster/${var.cluster_name}" = "shared"
    "kubernetes.io/role/elb"                    = "1"
  }
}

# ─────────────────────────────────────────────────────────────────────────────
# EKS Cluster
# ─────────────────────────────────────────────────────────────────────────────

module "eks" {
  source  = "terraform-aws-modules/eks/aws"
  version = "~> 20.0"

  cluster_name    = var.cluster_name
  cluster_version = "1.30"

  vpc_id     = module.vpc.vpc_id
  subnet_ids = module.vpc.private_subnets

  # Enable IRSA (IAM Roles for Service Accounts)
  enable_irsa = true

  # Cluster endpoint access
  cluster_endpoint_public_access  = true
  cluster_endpoint_private_access = true

  # Cluster addons
  cluster_addons = {
    coredns = { most_recent = true }
    kube-proxy = { most_recent = true }
    vpc-cni = { most_recent = true }
    aws-ebs-csi-driver = { most_recent = true }
    aws-efs-csi-driver = { most_recent = true }
  }

  # Node Groups
  eks_managed_node_groups = {

    # CPU nodes — microservices
    cpu_general = {
      name           = "cpu-general"
      instance_types = ["m5.2xlarge"]  # 8 vCPU, 32GB RAM
      min_size       = 3
      max_size       = 20
      desired_size   = 5

      labels = {
        node-type = "cpu"
        workload  = "general"
      }

      block_device_mappings = {
        xvda = {
          device_name = "/dev/xvda"
          ebs = {
            volume_size           = 100
            volume_type           = "gp3"
            iops                  = 3000
            throughput            = 125
            encrypted             = true
            delete_on_termination = true
          }
        }
      }
    }

    # GPU nodes — vision service, OCR service
    gpu_inference = {
      name           = "gpu-inference"
      instance_types = ["g5.4xlarge"]  # 1x A10G 24GB, 16 vCPU, 64GB RAM
      ami_type       = "AL2_x86_64_GPU"
      min_size       = 2
      max_size       = 10
      desired_size   = 3

      labels = {
        node-type    = "gpu"
        accelerator  = "nvidia-a10g"
        workload     = "inference"
      }

      taints = [{
        key    = "nvidia.com/gpu"
        value  = "true"
        effect = "NO_SCHEDULE"
      }]

      block_device_mappings = {
        xvda = {
          device_name = "/dev/xvda"
          ebs = {
            volume_size = 200   # Models + Docker layers
            volume_type = "gp3"
            encrypted   = true
          }
        }
      }
    }

    # Memory-optimized — data processing
    memory_optimized = {
      name           = "memory-optimized"
      instance_types = ["r5.4xlarge"]  # 16 vCPU, 128GB RAM
      min_size       = 2
      max_size       = 8
      desired_size   = 3

      labels = {
        node-type = "memory"
        workload  = "data"
      }
    }
  }
}

# ─────────────────────────────────────────────────────────────────────────────
# RDS PostgreSQL (TimescaleDB via custom AMI)
# ─────────────────────────────────────────────────────────────────────────────

resource "aws_db_subnet_group" "itams" {
  name       = "itams-db-subnet-group"
  subnet_ids = module.vpc.private_subnets
}

resource "aws_rds_cluster" "itams" {
  cluster_identifier      = "itams-aurora-postgres"
  engine                  = "aurora-postgresql"
  engine_version          = "16.1"
  database_name           = "itams"
  master_username         = "itams"
  manage_master_user_password = true   # Secrets Manager integration

  db_subnet_group_name   = aws_db_subnet_group.itams.name
  vpc_security_group_ids = [aws_security_group.rds.id]

  # Storage
  storage_encrypted = true
  kms_key_id        = aws_kms_key.itams.arn

  # Performance Insights
  performance_insights_enabled          = true
  performance_insights_retention_period = 731  # 2 years

  # Backup
  backup_retention_period = 35         # 35 days
  preferred_backup_window = "03:00-04:00"
  deletion_protection     = true

  # Parameters
  db_cluster_parameter_group_name = aws_rds_cluster_parameter_group.itams.name

  tags = {
    Name = "itams-postgres"
  }
}

resource "aws_rds_cluster_instance" "itams" {
  count               = 3              # 1 writer + 2 readers
  identifier          = "itams-postgres-${count.index}"
  cluster_identifier  = aws_rds_cluster.itams.id
  instance_class      = var.postgres_instance_class
  engine              = aws_rds_cluster.itams.engine
  engine_version      = aws_rds_cluster.itams.engine_version

  performance_insights_enabled = true
  monitoring_interval          = 60
  monitoring_role_arn          = aws_iam_role.rds_monitoring.arn

  publicly_accessible = false
}

resource "aws_rds_cluster_parameter_group" "itams" {
  name   = "itams-aurora-pg16"
  family = "aurora-postgresql16"

  parameter {
    name  = "shared_preload_libraries"
    value = "timescaledb,pg_stat_statements,pgvector"
  }

  parameter {
    name  = "max_connections"
    value = "1000"
  }

  parameter {
    name  = "work_mem"
    value = "65536"  # 64MB
  }

  parameter {
    name  = "maintenance_work_mem"
    value = "1048576"  # 1GB
  }
}

# ─────────────────────────────────────────────────────────────────────────────
# ElastiCache Redis (Cluster Mode)
# ─────────────────────────────────────────────────────────────────────────────

resource "aws_elasticache_replication_group" "itams" {
  replication_group_id = "itams-redis"
  description          = "AI-ITAMS Redis cluster"

  node_type               = var.redis_node_type
  num_cache_clusters      = 3          # 1 primary + 2 replicas
  automatic_failover_enabled = true
  multi_az_enabled        = true

  at_rest_encryption_enabled  = true
  transit_encryption_enabled  = true
  auth_token                  = random_password.redis_auth.result
  auth_token_update_strategy  = "ROTATE"

  engine_version = "7.2"
  port           = 6379

  subnet_group_name  = aws_elasticache_subnet_group.itams.name
  security_group_ids = [aws_security_group.redis.id]

  snapshot_retention_limit = 7
  snapshot_window          = "04:00-05:00"

  log_delivery_configuration {
    destination      = aws_cloudwatch_log_group.redis.name
    destination_type = "cloudwatch-logs"
    log_format       = "json"
    log_type         = "slow-log"
  }
}

# ─────────────────────────────────────────────────────────────────────────────
# Amazon MSK (Managed Kafka)
# ─────────────────────────────────────────────────────────────────────────────

resource "aws_msk_cluster" "itams" {
  cluster_name           = "itams-kafka"
  kafka_version          = "3.6.0"
  number_of_broker_nodes = 6    # 2 per AZ, 3 AZs

  broker_node_group_info {
    instance_type   = "kafka.m5.4xlarge"  # 16 vCPU, 64GB RAM
    client_subnets  = module.vpc.private_subnets
    security_groups = [aws_security_group.kafka.id]

    storage_info {
      ebs_storage_info {
        provisioned_throughput {
          enabled           = true
          volume_throughput = 500   # 500 MB/s
        }
        volume_size = 2000          # 2TB per broker
      }
    }
  }

  encryption_info {
    encryption_in_transit {
      client_broker = "TLS"
      in_cluster    = true
    }
    encryption_at_rest_kms_key_arn = aws_kms_key.itams.arn
  }

  client_authentication {
    sasl {
      iam   = true
      scram = true
    }
  }

  configuration_info {
    arn      = aws_msk_configuration.itams.arn
    revision = 1
  }

  open_monitoring {
    prometheus {
      jmx_exporter { enabled_in_broker = true }
      node_exporter { enabled_in_broker = true }
    }
  }
}

resource "aws_msk_configuration" "itams" {
  name          = "itams-kafka-config"
  kafka_versions = ["3.6.0"]

  server_properties = <<-PROPERTIES
    num.io.threads=8
    num.network.threads=5
    auto.create.topics.enable=true
    default.replication.factor=3
    min.insync.replicas=2
    log.retention.hours=168
    log.retention.bytes=10737418240
    message.max.bytes=10485760
  PROPERTIES
}

# ─────────────────────────────────────────────────────────────────────────────
# OpenSearch (ElasticSearch)
# ─────────────────────────────────────────────────────────────────────────────

resource "aws_opensearch_domain" "itams" {
  domain_name    = "itams-search"
  engine_version = "OpenSearch_2.11"

  cluster_config {
    instance_type            = "r6g.2xlarge.search"  # 8 vCPU, 64GB
    instance_count           = 6
    multi_az_with_standby_enabled = true
    zone_awareness_enabled   = true
    zone_awareness_config {
      availability_zone_count = 3
    }
    dedicated_master_enabled = true
    dedicated_master_type    = "r6g.large.search"
    dedicated_master_count   = 3
  }

  ebs_options {
    ebs_enabled = true
    volume_type = "gp3"
    volume_size = 500
    throughput  = 500
    iops        = 3000
  }

  encrypt_at_rest {
    enabled    = true
    kms_key_id = aws_kms_key.itams.key_id
  }

  node_to_node_encryption {
    enabled = true
  }

  domain_endpoint_options {
    enforce_https       = true
    tls_security_policy = "Policy-Min-TLS-1-2-2019-07"
  }

  vpc_options {
    subnet_ids         = slice(module.vpc.private_subnets, 0, 3)
    security_group_ids = [aws_security_group.opensearch.id]
  }

  advanced_security_options {
    enabled                        = true
    internal_user_database_enabled = false
    master_user_options {
      master_user_arn = aws_iam_role.opensearch.arn
    }
  }
}

# ─────────────────────────────────────────────────────────────────────────────
# S3 — Asset photos, model artifacts, audit reports
# ─────────────────────────────────────────────────────────────────────────────

resource "aws_s3_bucket" "itams_assets" {
  bucket = "itams-assets-${data.aws_caller_identity.current.account_id}"
}

resource "aws_s3_bucket_versioning" "itams_assets" {
  bucket = aws_s3_bucket.itams_assets.id
  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "itams_assets" {
  bucket = aws_s3_bucket.itams_assets.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm     = "aws:kms"
      kms_master_key_id = aws_kms_key.itams.arn
    }
  }
}

resource "aws_s3_bucket_lifecycle_configuration" "itams_assets" {
  bucket = aws_s3_bucket.itams_assets.id

  rule {
    id     = "inference-frames-cleanup"
    status = "Enabled"
    filter { prefix = "inference-frames/" }
    expiration { days = 90 }          # Delete raw frames after 90 days
  }

  rule {
    id     = "audit-reports-glacier"
    status = "Enabled"
    filter { prefix = "audit-reports/" }
    transition {
      days          = 90
      storage_class = "GLACIER"       # Archive audit reports after 90 days
    }
    expiration { days = 2555 }        # Delete after 7 years (compliance)
  }

  rule {
    id     = "models-ia"
    status = "Enabled"
    filter { prefix = "models/" }
    transition {
      days          = 30
      storage_class = "STANDARD_IA"
    }
  }
}

# ─────────────────────────────────────────────────────────────────────────────
# KMS Keys
# ─────────────────────────────────────────────────────────────────────────────

resource "aws_kms_key" "itams" {
  description             = "AI-ITAMS master encryption key"
  deletion_window_in_days = 30
  enable_key_rotation     = true
}

resource "aws_kms_alias" "itams" {
  name          = "alias/itams-master"
  target_key_id = aws_kms_key.itams.key_id
}

# ─────────────────────────────────────────────────────────────────────────────
# WAF
# ─────────────────────────────────────────────────────────────────────────────

resource "aws_wafv2_web_acl" "itams" {
  name  = "itams-waf"
  scope = "REGIONAL"

  default_action {
    allow {}
  }

  rule {
    name     = "AWSManagedRulesCommonRuleSet"
    priority = 1
    override_action { none {} }
    statement {
      managed_rule_group_statement {
        name        = "AWSManagedRulesCommonRuleSet"
        vendor_name = "AWS"
      }
    }
    visibility_config {
      cloudwatch_metrics_enabled = true
      metric_name                = "CommonRuleSet"
      sampled_requests_enabled   = true
    }
  }

  rule {
    name     = "RateLimitRule"
    priority = 2
    action { block {} }
    statement {
      rate_based_statement {
        limit              = 6000   # 100 req/min * 60 seconds
        aggregate_key_type = "IP"
      }
    }
    visibility_config {
      cloudwatch_metrics_enabled = true
      metric_name                = "RateLimit"
      sampled_requests_enabled   = true
    }
  }

  visibility_config {
    cloudwatch_metrics_enabled = true
    metric_name                = "itams-waf"
    sampled_requests_enabled   = true
  }
}

# ─────────────────────────────────────────────────────────────────────────────
# Outputs
# ─────────────────────────────────────────────────────────────────────────────

output "eks_cluster_name" {
  value = module.eks.cluster_name
}

output "eks_cluster_endpoint" {
  value     = module.eks.cluster_endpoint
  sensitive = true
}

output "rds_cluster_endpoint" {
  value     = aws_rds_cluster.itams.endpoint
  sensitive = true
}

output "redis_endpoint" {
  value     = aws_elasticache_replication_group.itams.primary_endpoint_address
  sensitive = true
}

output "kafka_bootstrap_brokers_tls" {
  value     = aws_msk_cluster.itams.bootstrap_brokers_sasl_iam
  sensitive = true
}

output "opensearch_endpoint" {
  value = aws_opensearch_domain.itams.endpoint
}

output "s3_bucket_name" {
  value = aws_s3_bucket.itams_assets.bucket
}

# ─────────────────────────────────────────────────────────────────────────────
# Data Sources
# ─────────────────────────────────────────────────────────────────────────────

data "aws_caller_identity" "current" {}

# ─────────────────────────────────────────────────────────────────────────────
# Security Groups (abbreviated)
# ─────────────────────────────────────────────────────────────────────────────

resource "aws_security_group" "rds" {
  name_prefix = "itams-rds-"
  vpc_id      = module.vpc.vpc_id

  ingress {
    from_port       = 5432
    to_port         = 5432
    protocol        = "tcp"
    security_groups = [module.eks.node_security_group_id]
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_security_group" "redis" {
  name_prefix = "itams-redis-"
  vpc_id      = module.vpc.vpc_id

  ingress {
    from_port       = 6379
    to_port         = 6379
    protocol        = "tcp"
    security_groups = [module.eks.node_security_group_id]
  }
}

resource "aws_security_group" "kafka" {
  name_prefix = "itams-kafka-"
  vpc_id      = module.vpc.vpc_id

  ingress {
    from_port       = 9094
    to_port         = 9094
    protocol        = "tcp"
    security_groups = [module.eks.node_security_group_id]
  }
}

resource "aws_security_group" "opensearch" {
  name_prefix = "itams-opensearch-"
  vpc_id      = module.vpc.vpc_id

  ingress {
    from_port       = 443
    to_port         = 443
    protocol        = "tcp"
    security_groups = [module.eks.node_security_group_id]
  }
}

# Random passwords
resource "random_password" "redis_auth" {
  length  = 32
  special = false
}
