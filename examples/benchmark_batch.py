"""Measure verified serial, parallel, restart and cached conversion in fresh processes."""

import argparse
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
import time

import psutil

from robodatakit.batch import read_plan
from robodatakit.batch_store import load_version


def _rss(pid):
    try:
        root = psutil.Process(pid)
        processes = [root, *root.children(recursive=True)]
    except psutil.NoSuchProcess:
        return 0
    total = 0
    for p in processes:
        try:
            total += p.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return total


def _trial(plan, store, workers, size, *, limit=None):
    args = [
        sys.executable,
        "-m",
        "robodatakit",
        "batch",
        str(plan),
        "--store",
        str(store),
        "--workers",
        str(workers),
        "--shard-size",
        str(size),
    ]
    if limit is not None:
        args.extend(["--max-shards", str(limit)])
    existing = set((store / "runs").glob("*.json"))
    start = time.perf_counter()
    with subprocess.Popen(args, stdout=subprocess.DEVNULL) as proc:
        peak = 0
        while True:
            peak = max(peak, _rss(proc.pid))
            try:
                proc.wait(timeout=0.025)
                break
            except subprocess.TimeoutExpired:
                continue
        elapsed = time.perf_counter() - start
        if proc.returncode:
            raise RuntimeError(f"batch failed in {store}")
    created = set((store / "runs").glob("*.json")) - existing
    if len(created) != 1:
        raise RuntimeError("expected exactly one new run record")
    run = created.pop()
    data = json.loads(run.read_text(encoding="utf-8"))
    if data["status"] != ("published" if limit is None else "paused"):
        raise RuntimeError("unexpected publication state")
    metrics = data["metrics"]
    return {
        "workers": data["workers"],
        "seconds": elapsed,
        "peak_rss_mib": peak / (1 << 20),
        "episodes_per_second": metrics["episodes"] / elapsed,
        "frames_per_second": metrics["frames"] / elapsed,
        "cache_hits": metrics["cache_hits"],
        "published": bool(data["version"]),
        "version": data["version"],
        "episodes": metrics["episodes"],
        "frames": metrics["frames"],
        "input_bytes": metrics["input_bytes"],
    }


def benchmark(plan, output, workers, size, repeats):
    plan, output = plan.resolve(), output.resolve()
    _, rows = read_plan(plan)
    count = len(rows)
    if workers < 2 or size < 1 or repeats < 1 or count <= size:
        raise ValueError("use at least two workers, two shards and one repeat")
    if output.is_relative_to(plan.parent):
        raise ValueError("place benchmark output outside the plan directory")
    output.mkdir(parents=True, exist_ok=False)
    prefix = max(1, count // (2 * size))
    runs = []
    for rep in range(repeats):
        folder = output / str(rep + 1)
        record = {}
        # Alternate the order to reduce the effect of file-system warmup.
        order = [("serial", 1), ("parallel", workers)]
        for label, n in reversed(order) if rep % 2 else order:
            record[label] = _trial(plan, folder / label, n, size)
        record["prefix"] = _trial(plan, folder / "restart", workers, size, limit=prefix)
        record["resume"] = _trial(plan, folder / "restart", workers, size)
        record["cached"] = _trial(plan, folder / "restart", workers, size)
        for name in ("serial", "parallel", "restart"):
            load_version(folder / name, verify=True)
        if (
            record["prefix"]["published"]
            or record["resume"]["cache_hits"] != prefix * size
            or record["cached"]["cache_hits"] != count
            or record["resume"]["version"] != record["cached"]["version"]
            or any(record[k]["cache_hits"] for k in ("serial", "parallel", "prefix"))
        ):
            raise RuntimeError("unmatched cache or version state")
        versions = {record[k]["version"] for k in ("serial", "parallel", "resume", "cached")}
        if runs:
            versions.add(runs[0]["serial"]["version"])
        if len(versions) != 1:
            raise RuntimeError("output versions differ across benchmark conditions or repeats")
        runs.append(record)
        print(f"Completed repeat {rep + 1} of {repeats}", flush=True)
    summary = {
        key: {
            metric: median(r[key][metric] for r in runs)
            for metric in (
                "seconds",
                "episodes_per_second",
                "frames_per_second",
                "peak_rss_mib",
                "cache_hits",
            )
        }
        for key in runs[0]
    }
    result = dict(
        python=platform.python_version(),
        system=platform.system(),
        cpu=platform.machine(),
        logical_cpus=os.cpu_count(),
        memory_gib=psutil.virtual_memory().total / (1 << 30),
        psutil=psutil.__version__,
        workers=workers,
        shard_size=size,
        recordings=count,
        repeats=repeats,
        prefix_shards=prefix,
        median=summary,
        runs=runs,
        recipe=load_version(folder / "restart")["recipe"],
    )
    (output / "benchmark.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--shard-size", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    result = benchmark(args.plan, args.output, args.workers, args.shard_size, args.repeats)
    print(json.dumps(result["median"], indent=2))
