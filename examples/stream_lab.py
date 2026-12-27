"""Read a two-camera stream from loopback S3 and check a two-process training epoch."""

import argparse
from contextlib import closing
import json
import logging
import math
import os
from pathlib import Path
import subprocess
import sys

from make_batch_demo import make_batch_demo


def run(*args, distributed=False):
    command = [sys.executable, "-m"]
    if distributed:
        command.extend(
            [
                "torch.distributed.run",
                "--rdzv-backend=c10d",
                "--rdzv-endpoint=127.0.0.1:0",
                "--local-addr=127.0.0.1",
                "--nproc-per-node=2",
                "--module",
            ]
        )
    result = subprocess.run(
        [*command, "robodatakit", *args], check=True, stdout=subprocess.PIPE, text=True, timeout=600
    )
    return result.stdout.strip()


def exercise(args):
    from robodatakit.s3_store import S3Store

    root = args.root
    source = make_batch_demo(root / "input", args.recordings, args.frames)
    collection = json.loads(run("batch", source, "--store", root / "local"))
    stream = root / "train"
    packed = json.loads(
        run(
            "stream-pack",
            root / "local",
            "--output",
            stream,
            "--images",
            "--shard-size",
            str(args.shard_size),
        )
    )
    uri = "s3://robodatakit-stream-lab/train"
    store = S3Store(uri)
    with closing(store.client):
        store.client.create_bucket(Bucket=store.bucket)
    identity = run("stream-publish", stream, "--store", uri)
    if identity != packed["id"] or packed["version"] != collection["version"]:
        raise RuntimeError("publication changed the collection or stream identity")

    manifest = json.loads((stream / "manifest.json").read_text(encoding="utf-8"))
    shards = manifest["shards"]
    counts = [sum(s["count"] for s in shards[r::2]) for r in range(2)]
    cache_size = str(sum(s["bytes"] for s in shards))
    common = (uri, "--stream-id", identity, "--cache", root / "cache", "--cache-bytes", cache_size)
    output = root / "two-ranks"
    run(
        "stream-train",
        *common,
        "--shuffle",
        "0",
        "--device",
        "cpu",
        "--workers",
        "1",
        "--batch-size",
        "4",
        "--output",
        output,
        distributed=True,
    )
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    epoch = report["history"][0]
    if not (
        report["stream_id"] == identity
        and report["backend"] == "gloo"
        and report["world_size"] == 2
        and len(report["schema"]["cameras"]) == 2
        and epoch["samples"] == args.frames * args.recordings
        and epoch["samples_per_rank"] == counts
        and epoch["steps"] == math.ceil(max(counts) / 4)
        and math.isfinite(epoch["loss"])
        and (output / "latest.pt").is_file()
    ):
        raise RuntimeError("the distributed epoch differs from the expected shard assignment")
    print(json.dumps(epoch, indent=2), flush=True)
    if args.benchmark:
        print(
            run(
                "stream-benchmark",
                *common,
                "--workers",
                "2",
                "--prefetch",
                "2",
                "--batch-size",
                "16",
                "--shuffle",
                "16",
                "--storage-label",
                "Moto on loopback",
                "--output",
                root / "benchmark.json",
            )
        )
        data = json.loads((root / "benchmark.json").read_text(encoding="utf-8"))
        for row in data["runs"]:
            event = "miss" if row["phase"] == "cold" else "hit"
            if row["shard_access"] != {event: len(shards)}:
                raise RuntimeError("the cache did not retain the complete stream")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="New directory for the experiment")
    parser.add_argument("--recordings", type=int, default=16)
    parser.add_argument("--frames", type=int, default=48)
    parser.add_argument("--shard-size", type=int, default=48)
    parser.add_argument("--benchmark", action="store_true", help="Measure cold and repeat reads")
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=False)
    # Isolate both the parent and all spawned processes from external AWS and launcher settings.
    for key in list(os.environ):
        if key.startswith(("AWS_", "TORCHELASTIC_")) or key in {
            "MASTER_ADDR",
            "MASTER_PORT",
            "RANK",
            "LOCAL_RANK",
            "WORLD_SIZE",
        }:
            del os.environ[key]
    os.environ.update(
        AWS_ACCESS_KEY_ID="testing",
        AWS_SECRET_ACCESS_KEY="testing",
        AWS_DEFAULT_REGION="us-east-1",
        AWS_CONFIG_FILE=os.devnull,
        AWS_SHARED_CREDENTIALS_FILE=os.devnull,
        AWS_EC2_METADATA_DISABLED="true",
        MOTO_S3_DEFAULT_KEY_BUFFER_SIZE=str(1 << 20),
        NO_PROXY="127.0.0.1,localhost",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        GLOO_SOCKET_IFNAME="lo0" if sys.platform == "darwin" else "lo",
    )
    from moto.server import ThreadedMotoServer

    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    server = ThreadedMotoServer(ip_address="127.0.0.1", port=0, verbose=False)
    server.start()
    try:
        host, port = server.get_host_and_port()
        os.environ["AWS_ENDPOINT_URL_S3"] = f"http://{host}:{port}"
        exercise(args)
    finally:
        server.stop()


if __name__ == "__main__":
    main()
