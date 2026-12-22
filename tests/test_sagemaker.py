"""Tests for SageMaker packaging, job config, and CloudWatch log event pagination."""
from __future__ import annotations

import io
import tarfile

from aws.sagemaker_launch import build_source_tarball, build_training_job_config
from aws.sm_entry import _assemble_hf_token
from aws.watch_logs import fetch_new_log_events


def test_long_hf_token_chunking_satisfies_sagemaker_512_limit():
    long_tok = "hf_oauth_" + ("x" * 700)
    cfg = build_training_job_config(
        job_name="quasar-tok",
        role_arn="arn:aws:iam::123:role/sm",
        image_uri="123.dkr.ecr.ap-south-1.amazonaws.com/pytorch:latest",
        bucket="my-bucket",
        source_s3_uri="s3://my-bucket/source.tar.gz",
        data_s3_uri="s3://my-bucket/data",
        hf_repo="TearCake/quasar-artifacts",
        hf_token=long_tok,
    )
    assert all(len(v) <= 512 for v in cfg["Environment"].values())
    env = dict(cfg["Environment"])
    _assemble_hf_token(env)
    assert env["HF_TOKEN"] == long_tok


def test_build_source_tarball_contains_code_without_caches():
    raw = build_source_tarball()
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        names = set(tf.getnames())
    assert "pyproject.toml" in names
    assert "sm_entry.py" in names
    assert "aws/sm_entry.py" in names
    assert "aws/run_g5_pipeline.sh" in names
    assert "quasar/train/train_sft.py" in names
    assert not any(".venv" in n or "__pycache__" in n for n in names)


def test_build_training_job_config_spot_and_hyperparams():
    cfg = build_training_job_config(
        job_name="quasar-test",
        role_arn="arn:aws:iam::123:role/sm",
        image_uri="123.dkr.ecr.ap-south-1.amazonaws.com/pytorch:latest",
        bucket="my-bucket",
        source_s3_uri="s3://my-bucket/source.tar.gz",
        data_s3_uri="s3://my-bucket/data",
        hf_repo="TearCake/quasar-artifacts",
        hf_token="hf_secret",
        instance_type="ml.g5.xlarge",
        spot=True,
    )
    assert cfg["ResourceConfig"]["InstanceType"] == "ml.g5.xlarge"
    assert cfg["ResourceConfig"]["VolumeSizeInGB"] == 100
    assert cfg["EnableManagedSpotTraining"] is True
    assert cfg["StoppingCondition"]["MaxWaitTimeInSeconds"] > cfg["StoppingCondition"]["MaxRuntimeInSeconds"]
    assert cfg["HyperParameters"]["sagemaker_program"] == '"sm_entry.py"'
    assert cfg["Environment"]["SFT_HF_REPO"] == "AryanKulkarni1104/quasar-sft"
    assert cfg["Environment"]["SFT_HF_SUBPATH"] == "v1"

    regen_cfg = build_training_job_config(
        job_name="quasar-regen",
        role_arn="arn:aws:iam::123:role/sm",
        image_uri="123.dkr.ecr.ap-south-1.amazonaws.com/pytorch:latest",
        bucket="my-bucket",
        source_s3_uri="s3://my-bucket/source.tar.gz",
        data_s3_uri="s3://my-bucket/data",
        hf_repo="TearCake/quasar-artifacts",
        hf_token="hf_secret",
        sft_hf_repo="",
    )
    assert regen_cfg["Environment"]["SFT_HF_REPO"] == ""


def test_fetch_new_log_events_orders_and_tracks_tokens():
    class _FakeLogs:
        def describe_log_streams(self, **kw):
            return {"logStreams": [{"logStreamName": "quasar-test/algo-1-abc"}]}

        def get_log_events(self, **kw):
            if kw.get("nextToken") == "tok1":
                return {"events": [], "nextForwardToken": "tok1"}
            return {
                "events": [
                    {"timestamp": 200, "message": "Step 2\n"},
                    {"timestamp": 100, "message": "Step 1\n"},
                ],
                "nextForwardToken": "tok1",
            }

    tokens: dict[str, str | None] = {}
    evs = fetch_new_log_events(_FakeLogs(), "quasar-test", tokens)
    assert [(s, m) for s, _t, m in evs] == [("algo-1-abc", "Step 1"), ("algo-1-abc", "Step 2")]
    assert tokens["quasar-test/algo-1-abc"] == "tok1"
    assert fetch_new_log_events(_FakeLogs(), "quasar-test", tokens) == []
