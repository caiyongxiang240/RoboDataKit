"""Reproduce a restart on a replacement Ray node with an ephemeral loopback S3 server."""

import argparse
import json
import logging
import os
from pathlib import Path
import subprocess
import sys

from make_batch_demo import make_batch_demo


def cli(*args):
    result = subprocess.run(
        [sys.executable, "-m", "robodatakit", *args],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
        timeout=300,
    )
    return result.stdout.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="New local directory for generated recordings and results"
    )
    parser.add_argument("--benchmark", action="store_true", help="Also measure three repetitions")
    parser.add_argument("--recordings", type=int, default=8)
    parser.add_argument("--frames", type=int, default=24)
    args = parser.parse_args()
    if args.recordings < 4:
        parser.error("choose at least four recordings")
    args.root.mkdir(parents=True, exist_ok=False)
    plan = make_batch_demo(args.root / "input", args.recordings, args.frames)
    # The lab is a standalone process. Keep its AWS configuration independent of user profiles.
    for name in list(os.environ):
        if name.startswith("AWS_") or name == "RAY_ADDRESS":
            del os.environ[name]
    os.environ.update(
        AWS_ACCESS_KEY_ID="testing",
        AWS_SECRET_ACCESS_KEY="testing",
        AWS_DEFAULT_REGION="us-east-1",
        AWS_CONFIG_FILE=os.devnull,
        AWS_SHARED_CREDENTIALS_FILE=os.devnull,
        AWS_EC2_METADATA_DISABLED="true",
        MOTO_S3_DEFAULT_KEY_BUFFER_SIZE=str(1 << 20),
        NO_PROXY="127.0.0.1,localhost",
        RAY_USAGE_STATS_ENABLED="0",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    from moto.server import ThreadedMotoServer
    from ray.cluster_utils import Cluster
    from robodatakit.s3_store import S3Store

    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    server = ThreadedMotoServer(ip_address="127.0.0.1", port=0, verbose=False)
    server.start()
    host, port = server.get_host_and_port()
    os.environ["AWS_ENDPOINT_URL_S3"] = f"http://{host}:{port}"
    cluster = Cluster()
    try:
        uri = "s3://robodatakit-lab/recordings"
        remote = S3Store(uri)
        remote.client.create_bucket(Bucket=remote.bucket)
        snapshot = cli("s3-stage", plan, "--store", uri)
        # Match the address that Ray selects when a new driver joins on Linux.
        # Only the S3 emulator requires an explicit loopback binding.
        node = dict(include_dashboard=False)
        cluster.add_node(num_cpus=0, **node)
        original = cluster.add_node(num_cpus=2, **node)
        cluster.wait_for_nodes()
        command = (
            "ray-batch",
            snapshot,
            "--store",
            uri,
            "--address",
            cluster.address,
            "--progress-timeout",
            "120",
        )
        prefix = json.loads(cli(*command, "--shard-size", "2", "--max-shards", "1"))
        if prefix["status"] != "paused" or prefix["version"] is not None:
            raise RuntimeError("expected an unpublished prefix")
        cluster.remove_node(original)
        cluster.add_node(num_cpus=2, **node)
        cluster.add_node(num_cpus=2, **node)
        cluster.wait_for_nodes()
        final = json.loads(cli(*command, "--shard-size", "1"))

        def nodes(report):
            data = remote.get_json(f"runs/{report['run']}.json")
            return {job["node_id"] for job in data["jobs"]}

        if nodes(prefix) & nodes(final) or final["metrics"]["cache_hits"] != 2:
            raise RuntimeError("expected both receipts to survive the node change")
        version = final["version"]
        print(cli("s3-verify", uri, "--version", version))
        output = args.root / "restored"
        if cli("s3-fetch", uri, "--version", version, "--output", output) != version:
            raise RuntimeError("the restored version changed")
        local = json.loads(cli("batch", plan, "--store", args.root / "local"))
        if local["version"] != version:
            raise RuntimeError("the local and distributed versions differ")
        print("Reused both checkpoints on replacement nodes. The local version matches.", flush=True)
        if args.benchmark:
            subprocess.run(
                [
                    sys.executable,
                    Path(__file__).with_name("benchmark_distributed.py"),
                    plan,
                    "--address",
                    cluster.address,
                    "--store",
                    uri + "/measure",
                    "--storage-label",
                    "Moto on loopback",
                    "--output",
                    args.root / "benchmark.json",
                ],
                check=True,
            )
    finally:
        cluster.shutdown()
        server.stop()


if __name__ == "__main__":
    main()
