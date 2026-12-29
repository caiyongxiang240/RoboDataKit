"""Compare serial and distributed benchmark results across a Ray node replacement."""

import argparse
from contextlib import closing
from importlib.metadata import version
import json
import logging
from math import isfinite
import os
from pathlib import Path
import platform


def _isolate():
    """Keep this standalone example independent of configured credentials and live clusters."""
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
        NO_PROXY="127.0.0.1,localhost",
        no_proxy="127.0.0.1,localhost",
        RAY_USAGE_STATS_ENABLED="0",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )


def measure(plan, cluster, workers, hourly_usd, limit):
    """Check the score and trace of every submitted job, outside each timed interval."""
    import ray
    from robodatakit.batch_store import digest
    from robodatakit.bench_engine import score, simulate
    from robodatakit.bench_plan import jobs_for
    from robodatakit.bench_store import SCORE_REVISION, read_trace, run_jobs, score_key
    from robodatakit.s3_store import S3Store

    jobs = jobs_for(plan)[:limit]
    deadline = float(plan["recovery_s"])
    shorter = deadline / 3
    keys = [digest(job) for job in jobs]
    n = len(keys)
    if n < 2 or len(set(keys)) != n:
        raise ValueError("provide at least two distinct simulation jobs")
    uri = "s3://robodatakit-benchmark/session"
    remote = S3Store(uri)
    with closing(remote.client):
        endpoint = os.environ["AWS_ENDPOINT_URL_S3"]
        if not endpoint.startswith("http://127.0.0.1:") or remote.client.meta.endpoint_url != endpoint:
            raise RuntimeError("this example requires the isolated S3 endpoint")
        remote.client.create_bucket(Bucket=remote.bucket)

    phases = {}

    def run(name, prefix, count, concurrency, hits, recovery_s=deadline):
        store = f"{uri}/{prefix}"
        rows, metrics = run_jobs(
            jobs[:count],
            store=store,
            workers=concurrency,
            address=cluster.address,
            hourly_usd=hourly_usd,
            recovery_s=recovery_s,
        )
        if (metrics["trace_hits"], metrics["score_hits"]) != hits:
            raise RuntimeError(f"{name} reused unexpected receipts")
        remote = S3Store(store)
        with closing(remote.client):
            index = remote.get_json(f"benchmark/indexes/{metrics['manifest']}.json")
        if digest(index) != metrics["manifest"] or index["rows"] != rows:
            raise RuntimeError(f"{name} published inconsistent results")
        if [r["score_key"] for r in rows] != [score_key(k, recovery_s) for k in keys[:count]]:
            raise RuntimeError(f"{name} returned scores for a different job order or deadline")
        phases[name] = metrics
        return rows

    # The head has no CPU slots. Every job must execute on a worker node.
    node = dict(include_dashboard=False, object_store_memory=96 << 20)
    cluster.add_node(num_cpus=0, **node)
    first = cluster.add_node(num_cpus=1, **node)
    cluster.wait_for_nodes()
    ray.init(address=cluster.address, include_dashboard=False, log_to_driver=False)

    def active():
        return {r["NodeID"] for r in ray.nodes() if r["Alive"] and r["Resources"].get("CPU", 0)}

    original = active()
    partial = n // 2
    prefix = run("prefix", "shared", partial, 1, (0, 0))
    cluster.remove_node(first)
    # On one physical machine, allocate at most two logical workers with separate object stores.
    for count in (workers // 2, workers - workers // 2):
        if count:
            cluster.add_node(num_cpus=count, **node)
    cluster.wait_for_nodes()
    replacement = active()
    if len(original) != 1 or len(replacement) != min(2, workers) or original & replacement:
        raise RuntimeError("the worker node did not change")

    resumed = run("resume", "shared", n, workers, (partial, partial))
    cold = run("cold", "fresh", n, workers, (0, 0))
    repeat = run("repeat", "shared", n, workers, (n, n))
    revised = run("rescore", "shared", n, workers, (n, 0), shorter)
    if prefix != cold[:partial] or resumed != cold or repeat != cold:
        raise RuntimeError("a restart changed the ordered index")
    for i, key in enumerate(keys):
        raw = simulate(jobs[i])
        if raw != read_trace(uri + "/shared", key):
            raise RuntimeError(f"distributed trace {i} differs from serial execution")
        if score(raw, deadline) != cold[i]["score"] or score(raw, shorter) != revised[i]["score"]:
            raise RuntimeError(f"distributed score {i} differs from serial evaluation")

    return dict(
        format="robodatakit.benchmark.cluster/1",
        storage="Moto on loopback",
        platform=platform.system(),
        architecture=platform.machine(),
        logical_cpus=os.cpu_count(),
        blas_threads=1,
        python=platform.python_version(),
        packages={name: version(name) for name in ("ray", "moto", "boto3", "Pillow", "numpy")},
        plan_sha256=digest(plan),
        simulator=jobs[0]["simulator"],
        scoring=SCORE_REVISION,
        unique_jobs=n,
        serial_matches=n,
        replacement_nodes=len(replacement),
        changed_scores=sum(a["score"] != b["score"] for a, b in zip(cold, revised)),
        phases=phases,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path, help="Benchmark manifest")
    parser.add_argument("output", type=Path, help="New directory for benchmark.json")
    parser.add_argument("--workers", type=int, default=2, help="Maximum concurrent Ray jobs")
    parser.add_argument("--all-seeds", action="store_true", help="Include every paired training seed")
    parser.add_argument("--limit", type=int, help="Use only the first N jobs for a scheduling test")
    parser.add_argument("--hourly-usd", type=float, help="Assumed hourly price for the entire cluster")
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 2):
        parser.error("choose a positive worker count and a limit of at least two jobs")
    if args.hourly_usd is not None and (not isfinite(args.hourly_usd) or args.hourly_usd < 0):
        parser.error("choose a finite nonnegative hourly price")
    _isolate()
    import ray
    from moto.server import ThreadedMotoServer
    from ray.cluster_utils import Cluster
    from robodatakit.bench_plan import load_plan
    from robodatakit.mining_runs import publish, write

    plan = load_plan(args.plan, all_seeds=args.all_seeds)
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    with publish(args.output) as root:
        server = ThreadedMotoServer(ip_address="127.0.0.1", port=0, verbose=False)
        cluster = Cluster()
        server.start()
        try:
            host, port = server.get_host_and_port()
            os.environ["AWS_ENDPOINT_URL_S3"] = f"http://{host}:{port}"
            report = measure(plan, cluster, args.workers, args.hourly_usd, args.limit)
        finally:
            ray.shutdown()
            cluster.shutdown()
            server.stop()
        write(root / "benchmark.json", report)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
