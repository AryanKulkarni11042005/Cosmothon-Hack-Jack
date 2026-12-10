"""Tail SageMaker Training Job status and CloudWatch Logs (/aws/sagemaker/TrainingJobs).

Usage:
    uv run python -m aws.watch_logs --job <training-job-name> [--follow]
"""
from __future__ import annotations

import argparse
import time

import boto3

LOG_GROUP = "/aws/sagemaker/TrainingJobs"
TERMINAL_STATUSES = {"Completed", "Failed", "Stopped"}


def fetch_new_log_events(
    logs_client,
    job_name: str,
    tokens: dict[str, str | None],
) -> list[tuple[str, int, str]]:
    """Fetch unseen CloudWatch log events across all streams for `job_name`."""
    out: list[tuple[str, int, str]] = []
    streams = logs_client.describe_log_streams(
        logGroupName=LOG_GROUP,
        logStreamNamePrefix=f"{job_name}/",
    ).get("logStreams", [])

    for st in streams:
        sname = st["logStreamName"]
        prev_tok = tokens.get(sname)
        while True:
            kwargs: dict = {
                "logGroupName": LOG_GROUP,
                "logStreamName": sname,
                "startFromHead": True,
            }
            if prev_tok:
                kwargs["nextToken"] = prev_tok
            resp = logs_client.get_log_events(**kwargs)
            next_tok = resp.get("nextForwardToken")
            events = resp.get("events", [])
            for ev in events:
                out.append((sname.rsplit("/", 1)[-1], ev["timestamp"], ev["message"].rstrip()))
            tokens[sname] = next_tok
            if not events or not next_tok or next_tok == prev_tok:
                break
            prev_tok = next_tok
    out.sort(key=lambda x: x[1])
    return out


def watch_job(
    job_name: str,
    *,
    region: str = "ap-south-1",
    follow: bool = True,
    poll_s: float = 10.0,
) -> str:
    sm = boto3.client("sagemaker", region_name=region)
    logs = boto3.client("logs", region_name=region)
    tokens: dict[str, str | None] = {}
    last_status = None

    print(f"Watching SageMaker job: {job_name} (region={region})", flush=True)
    print(
        f"CLI equivalent: aws logs tail {LOG_GROUP} --log-stream-name-prefix {job_name} --follow --region {region}\n",
        flush=True,
    )

    while True:
        desc = sm.describe_training_job(TrainingJobName=job_name)
        status = desc["TrainingJobStatus"]
        sec = desc.get("SecondaryStatus", "")
        state_line = f"{status} ({sec})" if sec else status
        if state_line != last_status:
            print(f"[STATUS] {state_line}", flush=True)
            last_status = state_line

        try:
            for stream_short, _ts, msg in fetch_new_log_events(logs, job_name, tokens):
                print(f"[{stream_short}] {msg}", flush=True)
        except logs.exceptions.ResourceNotFoundException:
            pass

        if status in TERMINAL_STATUSES:
            # One final drain after terminal state
            try:
                for stream_short, _ts, msg in fetch_new_log_events(logs, job_name, tokens):
                    print(f"[{stream_short}] {msg}", flush=True)
            except logs.exceptions.ResourceNotFoundException:
                pass
            if desc.get("FailureReason"):
                print(f"[FAILURE] {desc['FailureReason']}", flush=True)
            if desc.get("ModelArtifacts", {}).get("S3ModelArtifacts"):
                print(f"[MODEL S3] {desc['ModelArtifacts']['S3ModelArtifacts']}", flush=True)
            return status

        if not follow:
            return status
        time.sleep(poll_s)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--job", required=True, help="SageMaker TrainingJobName")
    ap.add_argument("--region", default="ap-south-1")
    ap.add_argument("--no-follow", action="store_true", help="Print current status & logs once and exit")
    ap.add_argument("--poll-seconds", type=float, default=10.0)
    args = ap.parse_args()
    watch_job(args.job, region=args.region, follow=not args.no_follow, poll_s=args.poll_seconds)


if __name__ == "__main__":
    main()
