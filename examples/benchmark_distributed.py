"""Measure Ray conversion, recovery and shared cache reuse against one input snapshot."""

import argparse
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter
from uuid import uuid4

from robodatakit.batch import read_plan
from robodatakit.batch_store import recipe
from robodatakit.distributed import run_distributed, stage_plan, verify_version


def _trial(snapshot, store, slots, size, count, hits, *, limit=None, expected=None):
    start = perf_counter()
    report = run_distributed(snapshot, store, max_in_flight=slots, shard_size=size, max_shards=limit)
    seconds = perf_counter() - start
    metrics = report["metrics"]
    identity = report["version"]
    if report["status"] != ("paused" if limit else "published"):
        raise RuntimeError("unexpected publication state")
    if metrics["completed"] != count or metrics["cache_hits"] != hits:
        raise RuntimeError("unexpected number of completed or reused recordings")
    # Verify the selected collection independently, outside the timed interval.
    if limit:
        if identity is not None:
            raise RuntimeError("a partial run published a version")
    elif (
        not identity
        or identity != verify_version(store)["version"]
        or (expected and identity != expected)
    ):
        raise RuntimeError("the selected dataset differs from the reference version")

    counts = Counter(job["node_id"] for job in report["jobs"])
    return dict(
        seconds=seconds,
        version=identity,
        max_in_flight=slots,
        shard_size=size,
        nodes_used=len(counts),
        recordings_per_node=sorted(counts.values(), reverse=True),
        episodes=metrics["episodes"],
        frames=metrics["frames"],
        input_bytes=metrics["input_bytes"],
        output_bytes=metrics["output_bytes"],
        cache_hits=hits,
        converted=count - hits,
        retries=metrics["retries"],
        p95_recording_s=metrics["p95_recording_s"],
        episodes_per_second=metrics["episodes"] / seconds,
        new_recordings_per_second=(count - hits) / seconds,
    )


def benchmark(plan, store, *, max_in_flight=4, shard_size=2, repeats=3):
    """Compare fresh stores on an initialized cluster. Retain each prefix for inspection."""
    options, rows = read_plan(plan)
    count = len(rows)
    if max_in_flight < 2 or shard_size < 1 or count <= shard_size or repeats < 1:
        raise ValueError("use at least two slots, two shards and one repeat")
    prefix_count = count // 2
    # Change the prefix granularity while keeping all complete runs comparable.
    prefix_size = 2 if shard_size == 1 and prefix_count % 2 == 0 else 1
    limit = prefix_count // prefix_size
    scratch = "benchmark-" + uuid4().hex
    root = store.rstrip("/") + "/" + scratch
    print(f"Using scratch prefix {scratch}", flush=True)
    warm = root + "/warmup"
    snapshot = stage_plan(plan, warm)
    reference = _trial(snapshot, warm, max_in_flight, shard_size, count, 0)["version"]
    runs = []
    for repeat in range(repeats):
        folder = f"{root}/{repeat + 1}"
        order = ["serial", "parallel"]
        if repeat % 2:
            order.reverse()
        record = {"order": order, "staging_seconds": {}}
        for name in [*order, "restart"]:
            target = folder + "/" + name
            before = perf_counter()
            if stage_plan(plan, target) != snapshot:
                raise RuntimeError("the input snapshot changed during the benchmark")
            record["staging_seconds"][name] = perf_counter() - before
            if name == "restart":
                record["prefix"] = _trial(
                    snapshot, target, max_in_flight, prefix_size, prefix_count, 0, limit=limit
                )
                for condition, hits in (("resume", prefix_count), ("cached", count)):
                    record[condition] = _trial(
                        snapshot, target, max_in_flight, shard_size, count, hits, expected=reference
                    )
            else:
                slots = 1 if name == "serial" else max_in_flight
                record[name] = _trial(snapshot, target, slots, shard_size, count, 0, expected=reference)
        runs.append(record)
        print(f"Completed repeat {repeat + 1} of {repeats}", flush=True)

    metrics = (
        "seconds",
        "p95_recording_s",
        "episodes_per_second",
        "new_recordings_per_second",
        "cache_hits",
        "converted",
        "nodes_used",
        "retries",
    )
    summary = {
        name: {key: median(run[name][key] for run in runs) for key in metrics}
        for name in ("serial", "parallel", "prefix", "resume", "cached")
    }
    return dict(
        snapshot=snapshot,
        version=reference,
        recipe=recipe(options),
        scratch=scratch,
        recordings=count,
        repeats=repeats,
        max_in_flight=max_in_flight,
        shard_size=shard_size,
        prefix_shard_size=prefix_size,
        prefix_shards=limit,
        median=summary,
        speedup=summary["serial"]["seconds"] / summary["parallel"]["seconds"],
        runs=runs,
    )


def main():
    import ray

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--store", required=True, help="S3 prefix for retained benchmark stores")
    parser.add_argument(
        "--storage-label", default="unspecified", help="Storage service name for the report"
    )
    parser.add_argument("--address", default="local")
    parser.add_argument("--max-in-flight", type=int, default=4)
    parser.add_argument("--shard-size", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(args.plan.resolve().parent) or args.output.exists():
        parser.error("choose a new report file outside the plan directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    connect = not ray.is_initialized()
    if connect:
        ray.init(address=args.address, include_dashboard=False)
    try:
        environment = dict(
            python=platform.python_version(),
            system=platform.system(),
            machine=platform.machine(),
            ray=ray.__version__,
            boto3=version("boto3"),
            storage=args.storage_label,
            ray_nodes=sum(node["Alive"] for node in ray.nodes()),
            ray_cpus=ray.cluster_resources().get("CPU", 0),
            compute_nodes=sum(n["Alive"] and n["Resources"].get("CPU", 0) > 0 for n in ray.nodes()),
        )
        data = benchmark(
            args.plan,
            args.store,
            max_in_flight=args.max_in_flight,
            shard_size=args.shard_size,
            repeats=args.repeats,
        )
    finally:
        if connect:
            ray.shutdown()
    with args.output.open("x", encoding="utf-8") as report:
        json.dump(dict(environment=environment, **data), report, indent=2, allow_nan=False)
        report.write("\n")
    print(json.dumps(data["median"], indent=2))


if __name__ == "__main__":
    main()
