"""Expose streaming commands without importing training libraries during ordinary audits."""

import json
from pathlib import Path
from zipfile import BadZipFile

COMMANDS = ("stream-pack", "stream-publish", "stream-train", "stream-benchmark")


def register(commands):
    pack = commands.add_parser("stream-pack", help="Pack training decisions from a versioned collection")
    pack.add_argument("store", help="Local batch store or s3:// collection")
    pack.add_argument("--output", required=True, help="New local stream directory")
    pack.add_argument("--version", help="Collection ID, defaults to CURRENT at the start of packing")
    pack.add_argument("--shard-size", type=int, default=256, help="Decisions per TAR archive")
    pack.add_argument("--history", type=int, default=2)
    pack.add_argument("--horizon", type=int, default=4)
    pack.add_argument("--images", action="store_true", help="Include all synchronized views")
    publish = commands.add_parser("stream-publish", help="Publish a stream to S3 and print its ID")
    publish.add_argument("root", help="Local stream directory")
    publish.add_argument("--store", required=True, help="Destination s3://bucket/prefix")
    train = commands.add_parser("stream-train", help="Train one policy with one process per device")
    bench = commands.add_parser("stream-benchmark", help="Compare serial and prefetched loading")
    for cmd in (train, bench):
        cmd.add_argument("root", help="Local stream directory or s3://bucket/prefix")
        cmd.add_argument("--stream-id", help="Full stream ID, required on S3")
        cmd.add_argument("--batch-size", type=int, default=32, help="Decisions per process batch")
        cmd.add_argument(
            "--workers",
            type=int,
            default=0 if cmd is train else 2,
            help="Loader processes per rank, positive for benchmarks",
        )
        cmd.add_argument(
            "--prefetch", type=int, default=2, help="Batches per worker, at least 2 for benchmarks"
        )
        cmd.add_argument(
            "--shuffle",
            type=int,
            default=128,
            help="Buffer size in decisions, 1 shuffles only shards, 0 disables shuffling",
        )
        cmd.add_argument("--seed", type=int, default=0)
        cmd.add_argument("--cache", help="Local S3 cache directory or benchmark scratch parent")
        cmd.add_argument(
            "--cache-bytes",
            type=int,
            default=0 if cmd is train else 1 << 30,
            help="Committed TAR budget in bytes, defaults to 0 for training and 1 GiB for benchmarks",
        )
    train.add_argument("--output", required=True, help="New local run directory")
    train.add_argument(
        "--epochs", type=int, default=1, help="Total number of epochs, including resumed epochs"
    )
    train.add_argument("--model", choices=["mlp", "transformer", "act", "diffusion"], default="mlp")
    train.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    train.add_argument("--lr", type=float, default=0.001)
    train.add_argument("--resume", type=Path, help="Checkpoint from a completed epoch")
    from .experiment_cli import register_tracking

    register_tracking(train)
    bench.add_argument("--output", required=True, help="New local JSON report")
    bench.add_argument("--warmup", type=int, default=1, help="Unmeasured rounds")
    bench.add_argument("--repeats", type=int, default=3, help="Measured rounds")
    bench.add_argument("--storage-label", help="Public description of the storage system")


def dispatch(args):
    options = {k: v for k, v in vars(args).items() if k != "command"}
    try:
        from botocore.exceptions import BotoCoreError, ClientError
    except ImportError as exc:
        raise ImportError("install robodatakit[streaming,convert] for streaming commands") from exc
    try:
        if args.command == "stream-pack":
            from .stream_pack import pack_stream

            manifest = pack_stream(**options)
            result = dict(
                id=manifest["id"],
                version=manifest["version"],
                shards=len(manifest["shards"]),
                samples=manifest["samples"],
            )
        elif args.command == "stream-publish":
            from .stream_store import publish_stream

            print(publish_stream(**options))
            return 0
        elif args.command == "stream-benchmark":
            from .stream_benchmark import benchmark_stream

            result = benchmark_stream(**options)["medians"]
        else:
            from .stream_train import train_stream

            from .experiment_cli import extract_tracking

            tracking = extract_tracking(options)
            result = train_stream(**options, tracking=tracking)
            if result is None:
                return 0
    except (BotoCoreError, ClientError, BadZipFile) as exc:
        raise RuntimeError(f"stream transfer failed: {exc}") from exc
    print(json.dumps(result, indent=2))
    return 0
