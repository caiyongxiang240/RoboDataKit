"""Commands for staging inputs, running Ray tasks and restoring S3 collections."""

import json
from pathlib import Path
import sys

COMMANDS = ("s3-stage", "ray-batch", "s3-verify", "s3-fetch")


def register(commands):
    stage = commands.add_parser("s3-stage", help="Upload a batch plan and print its immutable input ID")
    stage.add_argument("plan", type=Path)
    stage.add_argument("--store", required=True, help="Shared s3://bucket/prefix")
    run = commands.add_parser("ray-batch", help="Convert a staged S3 snapshot with Ray")
    run.add_argument("snapshot", help="Full input ID returned by s3-stage")
    run.add_argument("--store", required=True, help="Shared s3://bucket/prefix")
    run.add_argument("--address", default="local", help="local, auto or the Ray head address")
    run.add_argument("--max-in-flight", type=int, default=4, help="Maximum outstanding Ray tasks")
    run.add_argument("--shard-size", type=int, default=4, help="Recordings per task")
    run.add_argument("--max-shards", type=int, help="Limit the run to a leading group of shards")
    run.add_argument(
        "--progress-timeout", type=float, help="Stop if no shard finishes within this many seconds"
    )
    run.add_argument("--task-retries", type=int, default=2, help="Ray retries after worker loss")
    run.add_argument("--retries", type=int, default=2, help="Retries per transient recording failure")
    run.add_argument("--backoff", type=float, default=0.25, help="First retry delay in seconds")
    verify = commands.add_parser("s3-verify", help="Verify an S3 manifest and all its artifacts")
    fetch = commands.add_parser("s3-fetch", help="Restore an S3 version as a local batch store")
    for cmd in (verify, fetch):
        cmd.add_argument("store", help="Shared s3://bucket/prefix")
        cmd.add_argument("--version", help="Full output ID, defaults to CURRENT")
    fetch.add_argument("--output", required=True, type=Path, help="New local directory")


def dispatch(args):
    from . import distributed

    try:
        from botocore.exceptions import BotoCoreError, ClientError
    except ImportError as exc:
        raise ImportError("install robodatakit[distributed,convert] to use S3 commands") from exc
    try:
        if args.command == "s3-stage":
            print(distributed.stage_plan(args.plan, args.store))
        elif args.command == "ray-batch":
            from ray.exceptions import RayError

            options = {k: v for k, v in vars(args).items() if k != "command"}
            try:
                report = distributed.run_distributed(**options)
            except RayError as exc:
                raise RuntimeError(f"Ray execution stopped: {exc}") from exc
            print(json.dumps({k: v for k, v in report.items() if k not in ("jobs", "recipe")}, indent=2))
            for job in report["jobs"]:
                if job["record"] is None:
                    print(f"{job['id']} failed: {job['errors'][-1]['message']}", file=sys.stderr)
            return int(report["status"] == "failed")
        elif args.command == "s3-verify":
            manifest = distributed.verify_version(args.store, args.version)
            print(f"Verified {manifest['version']} ({len(manifest['recordings'])} recordings)")
        else:
            print(distributed.fetch_version(args.store, args.output, args.version))
    except (BotoCoreError, ClientError) as exc:
        raise RuntimeError(f"S3 operation failed: {exc}") from exc
    return 0
