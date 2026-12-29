"""Measure Ray simulation, worker replacement and score reuse against loopback S3."""

import argparse
from contextlib import closing
from importlib.metadata import version
import json
import logging
from math import isfinite
import os
from pathlib import Path
import platform
from unittest.mock import patch


def _check_endpoint(client):
    endpoint = os.environ["AWS_ENDPOINT_URL_S3"]
    if not endpoint.startswith("http://127.0.0.1:") or client.meta.endpoint_url != endpoint:
        raise RuntimeError("the benchmark requires the isolated loopback endpoint")


def _interruption(driver):
    """Interrupt only the first attempt of the first job in this disposable cluster."""

    def worker(index, items, **params):
        from robodatakit import mining_store as execution

        if index:
            return execution._worker(index, items, **params)
        score = execution._score

        def after_trace(remote, key, *args, **kwargs):
            # Record evidence only after a second S3 client can read the complete trace.
            _check_endpoint(remote.client)
            if os.getpid() == driver:
                raise RuntimeError("the interruption requires a separate Ray worker")
            try:
                initial = remote.get_json("interruption.json")
            except FileNotFoundError:
                execution.read_trace(params["store"], key)
                remote.put_once("interruption.json", dict(key=key, pid=os.getpid()))
                os._exit(10)
            if initial["key"] != key or initial["pid"] == os.getpid():
                raise RuntimeError("expected a replacement worker to resume the original job")
            remote.put_once("replacement.json", dict(key=key, pid=os.getpid()))
            return score(remote, key, *args, **kwargs)

        with patch.object(execution, "_score", after_trace):
            return execution._worker(index, items, **params)

    return worker


def benchmark(jobs, workers, hourly_usd):
    from robodatakit import mining_store
    from robodatakit.batch_store import digest
    from robodatakit.mining_scene import score, simulate
    from robodatakit.s3_store import S3Store

    uri = "s3://robodatakit-simulation/benchmark"
    store = S3Store(uri)
    with closing(store.client):
        _check_endpoint(store.client)
        store.client.create_bucket(Bucket=store.bucket)
    keys = [digest(job) for job in jobs]
    n = len(jobs)
    if not n or len(set(keys)) != n or any(j["split"] != "development" for j in jobs):
        raise ValueError("expected distinct development jobs")
    phases = {}

    def run(name, prefix, hits, recovery_s=3.0):
        rows, metrics = mining_store.run_jobs(
            jobs, store=prefix, workers=workers, recovery_s=recovery_s, hourly_usd=hourly_usd
        )
        if [row["key"] for row in rows] != keys or [row["score_key"] for row in rows] != [
            mining_store.score_key(key, recovery_s) for key in keys
        ]:
            raise RuntimeError(f"{name} did not return exactly one ordered result per job")
        if (metrics["trace_hits"], metrics["score_hits"]) != hits:
            raise RuntimeError(f"{name} produced unexpected cache counts")
        remote = S3Store(prefix)
        with closing(remote.client):
            index = remote.get_json(f"mining/indexes/{metrics['manifest']}.json")
        if digest(index) != metrics["manifest"] or index["rows"] != rows:
            raise RuntimeError(f"{name} returned different results from its S3 index")
        phases[name] = metrics
        return rows

    cold = run("cold", uri + "/cold", (0, 0))
    # Start with an empty prefix again to measure recovery separately from the cold baseline.
    resume = uri + "/resume"
    print("Interrupting a Ray worker after trace publication. Expect one worker exit.", flush=True)
    with patch.object(mining_store, "_worker", _interruption(os.getpid())):
        recovered = run("interrupted", resume, (1, 0))
    remote = S3Store(resume)
    with closing(remote.client):
        before = remote.get_json("interruption.json")
        after = remote.get_json("replacement.json")
    if before["key"] != keys[0] or after["key"] != keys[0] or before["pid"] == after["pid"]:
        raise RuntimeError("the interrupted job did not move to a replacement worker")
    repeat = run("repeat", resume, (n, n))
    if cold != recovered or cold != repeat:
        raise RuntimeError("the interruption changed the published results")
    rescored = run("rescore", resume, (n, 0), recovery_s=1.0)
    if not any(a["score"] != b["score"] for a, b in zip(cold, rescored)):
        raise RuntimeError("the shorter recovery interval should change at least one result")
    # Independent simulation and scoring are outside the timing interval.
    for i in (0, n - 1):
        raw = mining_store.read_trace(resume, keys[i])
        if raw != simulate(jobs[i]):
            raise RuntimeError("the published trace differs from local execution")
        if cold[i]["score"] != score(raw, 3.0) or rescored[i]["score"] != score(raw, 1.0):
            raise RuntimeError("the published score differs from local evaluation")
    return dict(
        format="robodatakit.mining-benchmark/1",
        storage="Moto on loopback",
        platform=platform.system(),
        architecture=platform.machine(),
        logical_cpus=os.cpu_count(),
        blas_threads=1,
        python=platform.python_version(),
        packages={name: version(name) for name in ("ray", "moto", "boto3", "Pillow", "numpy")},
        unique_jobs=n,
        recovered_job=keys[0],
        replacement_verified=True,
        changed_scores=sum(a["score"] != b["score"] for a, b in zip(cold, rescored)),
        phases=phases,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for benchmark.json")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--dataset", type=Path, help="Add history classifiers from this mobile corpus")
    parser.add_argument("--seeds", type=int, nargs="+", help="Training seeds for the classifiers")
    parser.add_argument("--hourly-usd", type=float, help="Assumed hourly cost of the entire cluster")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("choose a positive worker count")
    if args.hourly_usd is not None and (not isfinite(args.hourly_usd) or args.hourly_usd < 0):
        parser.error("choose a finite nonnegative hourly cost")
    if args.seeds and (not args.dataset or len(set(args.seeds)) != len(args.seeds)):
        parser.error("supply --dataset and distinct training seeds")
    args.output.mkdir(parents=True, exist_ok=False)

    # Configure the standalone process before importing the SDK or starting any children.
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
    import ray
    from moto.server import ThreadedMotoServer
    from robodatakit.memory_cpu import fit
    from robodatakit.memory_replay import Rule
    from robodatakit.mining_scene import jobs_for
    from robodatakit.vision_corpus import read_corpus

    jobs = list(jobs_for(Rule(), "development"))
    seeds = []
    if args.dataset:
        seeds = args.seeds or [28, 29, 30]
        corpus = read_corpus(args.dataset)
        for seed in seeds:
            jobs.extend(jobs_for(fit(corpus, mode="history", seed=seed), "development"))
    if ray.is_initialized():
        raise RuntimeError("run in a fresh process to isolate the interruption")
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    server = ThreadedMotoServer(ip_address="127.0.0.1", port=0, verbose=False)
    server.start()
    try:
        host, port = server.get_host_and_port()
        os.environ["AWS_ENDPOINT_URL_S3"] = f"http://{host}:{port}"
        ray.init(address="local", num_cpus=args.workers, include_dashboard=False, log_to_driver=False)
        report = benchmark(jobs, args.workers, args.hourly_usd)
    finally:
        ray.shutdown()
        server.stop()
    report["history_seeds"] = seeds
    report["training_corpus"] = corpus.digest if args.dataset else None
    content = json.dumps(report, indent=2, allow_nan=False)
    (args.output / "benchmark.json").write_text(content + "\n", encoding="utf-8")
    print(content)


if __name__ == "__main__":
    main()
