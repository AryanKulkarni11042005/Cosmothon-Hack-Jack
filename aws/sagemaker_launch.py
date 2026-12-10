"""Package Quasar code + v1_aws dataset and launch an AWS SageMaker g5.xlarge Training Job.

Usage:
    uv run python -m aws.sagemaker_launch --dry-run
    uv run python -m aws.sagemaker_launch --follow
"""
from __future__ import annotations

import argparse
import io
import json
import tarfile
import time
from pathlib import Path

import boto3

from quasar.config import DATA_V1_DIR, REPO_ROOT
from quasar.sync_hf import prepare_data_aws_bundle, resolve_token

from .watch_logs import watch_job

DEFAULT_REGION = "ap-south-1"
DEFAULT_BUCKET = "sagemaker-ap-south-1-319484641910"
DEFAULT_ROLE = "arn:aws:iam::319484641910:role/service-role/AmazonSageMaker-ExecutionRole-20260903T200520"
DEFAULT_IMAGE = "763104351884.dkr.ecr.ap-south-1.amazonaws.com/pytorch-training:2.9.0-gpu-py312-cu130-ubuntu22.04-sagemaker-v2.1"
DEFAULT_HF_REPO = "TearCake/quasar-artifacts"
DEFAULT_SFT_HF_REPO = "AryanKulkarni1104/quasar-sft"
DEFAULT_SFT_HF_SUBPATH = "v1"

CODE_INCLUDE = ("pyproject.toml", "CONTRACTS.md", "quasar", "aws")
SKIP_DIR_PARTS = {"__pycache__", ".venv", ".git", "node_modules", ".pytest_cache"}


def build_source_tarball(repo_root: Path = REPO_ROOT) -> bytes:
    """Create deterministic sourcedir.tar.gz containing only Quasar Python + AWS pipeline files."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel_name in CODE_INCLUDE:
            target = repo_root / rel_name
            if not target.exists():
                continue
            if target.is_file():
                tf.add(target, arcname=rel_name)
                continue
            for p in sorted(target.rglob("*")):
                if p.is_dir() or any(part in SKIP_DIR_PARTS for part in p.parts) or p.suffix == ".pyc":
                    continue
                arc = str(p.relative_to(repo_root)).replace("\\", "/")
                if p.suffix == ".sh":
                    data = p.read_bytes().replace(b"\r\n", b"\n")
                    ti = tarfile.TarInfo(name=arc)
                    ti.size = len(data)
                    ti.mode = 0o755
                    tf.addfile(ti, io.BytesIO(data))
                else:
                    tf.add(p, arcname=arc)
        sm_entry = repo_root / "aws" / "sm_entry.py"
        if sm_entry.exists():
            tf.add(sm_entry, arcname="sm_entry.py")
    return buf.getvalue()


def sync_data_to_s3(s3_client, bucket: str, prefix: str, v1_dir: Path = DATA_V1_DIR.parent) -> str:
    """Compress v1_aws (~330 MB) and upload changed files to S3 input channel."""
    stage_dir = REPO_ROOT / "data" / ".cache" / "v1_aws"
    prepare_data_aws_bundle(v1_dir, stage_dir)

    for p in sorted(stage_dir.rglob("*")):
        if p.is_dir():
            continue
        rel = str(p.relative_to(stage_dir)).replace("\\", "/")
        key = f"{prefix.strip('/')}/{rel}"
        size = p.stat().st_size
        try:
            head = s3_client.head_object(Bucket=bucket, Key=key)
            if head["ContentLength"] == size:
                print(f"S3 cached ({size / 1e6:.1f} MB): s3://{bucket}/{key}")
                continue
        except s3_client.exceptions.ClientError:
            pass
        print(f"Uploading ({size / 1e6:.1f} MB) -> s3://{bucket}/{key} ...")
        s3_client.upload_file(str(p), bucket, key)

    return f"s3://{bucket}/{prefix.strip('/')}"


def _encode_hf_token_env(hf_token: str, chunk_size: int = 400) -> dict[str, str]:
    """Split tokens >512 chars across HF_TOKEN_P1..PN to satisfy SageMaker Environment value limits."""
    if len(hf_token) <= 500:
        return {"HF_TOKEN": hf_token}
    return {
        f"HF_TOKEN_P{i + 1}": hf_token[j : j + chunk_size]
        for i, j in enumerate(range(0, len(hf_token), chunk_size))
    }


def build_training_job_config(
    *,
    job_name: str,
    role_arn: str,
    image_uri: str,
    bucket: str,
    source_s3_uri: str,
    data_s3_uri: str,
    hf_repo: str,
    hf_token: str,
    sft_hf_repo: str = DEFAULT_SFT_HF_REPO,
    sft_hf_subpath: str = DEFAULT_SFT_HF_SUBPATH,
    instance_type: str = "ml.g5.xlarge",
    volume_gb: int = 100,
    max_runtime_s: int = 14400,
    teacher_model: str = "Qwen/Qwen3.5-9B",
    sft_total: int = 6000,
    spot: bool = False,
) -> dict:
    stopping = {"MaxRuntimeInSeconds": max_runtime_s}
    if spot:
        stopping["MaxWaitTimeInSeconds"] = max_runtime_s + 3600

    cfg = {
        "TrainingJobName": job_name,
        "RoleArn": role_arn,
        "AlgorithmSpecification": {
            "TrainingImage": image_uri,
            "TrainingInputMode": "File",
        },
        "ResourceConfig": {
            "InstanceType": instance_type,
            "InstanceCount": 1,
            "VolumeSizeInGB": volume_gb,
        },
        "StoppingCondition": stopping,
        "EnableManagedSpotTraining": spot,
        "InputDataConfig": [
            {
                "ChannelName": "training",
                "DataSource": {
                    "S3DataSource": {
                        "S3DataType": "S3Prefix",
                        "S3Uri": data_s3_uri,
                        "S3DataDistributionType": "FullyReplicated",
                    }
                },
            }
        ],
        "OutputDataConfig": {
            "S3OutputPath": f"s3://{bucket}/quasar/output",
        },
        "HyperParameters": {
            "sagemaker_program": json.dumps("sm_entry.py"),
            "sagemaker_submit_directory": json.dumps(source_s3_uri),
        },
        "Environment": {
            "HF_REPO": hf_repo,
            "SFT_HF_REPO": sft_hf_repo,
            "SFT_HF_SUBPATH": sft_hf_subpath,
            **_encode_hf_token_env(hf_token),
            "TEACHER_MODEL": teacher_model,
            "SFT_TOTAL": str(sft_total),
        },
    }
    return cfg


def launch(args: argparse.Namespace) -> str:
    sess = boto3.Session(region_name=args.region)
    s3 = sess.client("s3")
    sm = sess.client("sagemaker")

    ts = time.strftime("%Y-%m-%d-%H-%M-%S", time.gmtime())
    job_name = args.job_name or f"quasar-2b-{ts}"
    source_key = f"quasar/jobs/{job_name}/source/sourcedir.tar.gz"
    source_s3_uri = f"s3://{args.bucket}/{source_key}"
    data_s3_uri = f"s3://{args.bucket}/quasar/data/v1_aws"

    tar_bytes = build_source_tarball()
    hf_tok = resolve_token()

    cfg = build_training_job_config(
        job_name=job_name,
        role_arn=args.role,
        image_uri=args.image,
        bucket=args.bucket,
        source_s3_uri=source_s3_uri,
        data_s3_uri=data_s3_uri,
        hf_repo=args.hf_repo,
        hf_token=hf_tok,
        sft_hf_repo=args.sft_hf_repo,
        sft_hf_subpath=args.sft_hf_subpath,
        instance_type=args.instance_type,
        volume_gb=args.volume_gb,
        max_runtime_s=args.max_runtime,
        teacher_model=args.teacher_model,
        sft_total=args.sft_total,
        spot=args.spot,
    )

    if args.dry_run:
        redacted_env = {
            k: ("***" if k.startswith("HF_TOKEN") else v)
            for k, v in cfg["Environment"].items()
        }
        redacted = {**cfg, "Environment": redacted_env}
        print(f"[DRY-RUN] source tarball size: {len(tar_bytes) / 1024:.1f} KB")
        print(json.dumps(redacted, indent=2))
        return job_name

    print(f"Uploading code tarball ({len(tar_bytes) / 1024:.1f} KB) -> {source_s3_uri}")
    s3.put_object(Bucket=args.bucket, Key=source_key, Body=tar_bytes)

    if not args.skip_data_upload:
        sync_data_to_s3(s3, args.bucket, "quasar/data/v1_aws")

    resp = sm.create_training_job(**cfg)
    print(f"Started SageMaker Training Job: {job_name}")
    print(f"ARN: {resp['TrainingJobArn']}")
    print(
        f"Check CloudWatch Logs anytime:\n"
        f"  uv run python -m aws.watch_logs --job {job_name}\n"
        f"  aws logs tail /aws/sagemaker/TrainingJobs --log-stream-name-prefix {job_name} --follow --region {args.region}"
    )

    if args.follow:
        watch_job(job_name, region=args.region, follow=True)
    return job_name


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--job-name", default=None)
    ap.add_argument("--region", default=DEFAULT_REGION)
    ap.add_argument("--bucket", default=DEFAULT_BUCKET)
    ap.add_argument("--role", default=DEFAULT_ROLE)
    ap.add_argument("--image", default=DEFAULT_IMAGE)
    ap.add_argument("--hf-repo", default=DEFAULT_HF_REPO)
    ap.add_argument("--sft-hf-repo", default=DEFAULT_SFT_HF_REPO, help="Pre-built SFT HF repo (empty string to generate)")
    ap.add_argument("--sft-hf-subpath", default=DEFAULT_SFT_HF_SUBPATH)
    ap.add_argument("--instance-type", default="ml.g5.xlarge")
    ap.add_argument("--volume-gb", type=int, default=100)
    ap.add_argument("--max-runtime", type=int, default=14400)
    ap.add_argument("--teacher-model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--sft-total", type=int, default=6000)
    ap.add_argument("--spot", action="store_true", help="Use Managed Spot Training (lower cost)")
    ap.add_argument("--skip-data-upload", action="store_true")
    ap.add_argument("--follow", action="store_true", help="Stream CloudWatch logs until job finishes")
    ap.add_argument("--dry-run", action="store_true", help="Print SageMaker payload without uploading or starting job")
    args = ap.parse_args()
    launch(args)


if __name__ == "__main__":
    main()
