"""Time finite data-loading epochs with an exact decision coverage check."""

from collections import Counter
from importlib.metadata import version
import math
from pathlib import Path
import platform
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from .batch_store import atomic_json
from .stream_store import read_manifest, validate_cache
from .streaming import _integer, make_loader


def _measure(root, manifest, options):
    """Time the entire pass, including worker startup, validation and shutdown."""
    n = manifest["samples"]
    seen = bytearray((n + 7) // 8)
    count = valid = 0
    waits, access = [], Counter()
    start = perf_counter()
    batches = iter(make_loader(root, **options))
    while True:
        before = perf_counter()
        batch = next(batches, None)
        now = perf_counter()
        if batch is None:
            break
        waits.append(1000 * (now - (before if waits else start)))
        for index in batch["index"].tolist():
            offset, bit = divmod(index, 8)
            if not 0 <= index < n or seen[offset] & (1 << bit):
                raise ValueError("duplicate or out-of-range decision in benchmark")
            seen[offset] |= 1 << bit
            count += 1
        valid += int(batch["valid"].sum())
        access.update(m["access"] for m in batch["metadata"] if "access" in m)
    elapsed = perf_counter() - start
    if count != n or sum(access.values()) != len(manifest["shards"]):
        raise ValueError("benchmark missed a decision or shard")
    tail = sorted(waits[1:])
    return dict(
        samples=count,
        valid_actions=valid,
        batches=len(waits),
        shard_access=dict(access),
        seconds=elapsed,
        samples_per_second=n / elapsed,
        first_batch_ms=waits[0],
        next_p95_ms=tail[math.ceil(0.95 * len(tail)) - 1] if tail else None,
    )


def benchmark_stream(
    root,
    output,
    *,
    stream_id=None,
    workers=2,
    prefetch=2,
    batch_size=32,
    shuffle=128,
    cache=None,
    cache_bytes=1 << 30,
    seed=0,
    repeats=3,
    warmup=1,
    storage_label=None,
):
    """Rotate loader settings and pair each cold S3 pass with a read of the same cache."""
    for name, value, minimum in (
        ("repeats", repeats, 1),
        ("warmup", warmup, 0),
        ("workers", workers, 1),
        ("prefetch", prefetch, 2),
        ("cache_bytes", cache_bytes, 0),
    ):
        _integer(value, name, minimum)
    validate_cache(cache)
    remote = str(root).startswith("s3://")
    if str(output).startswith("s3://"):
        raise ValueError("choose a local benchmark file")
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError("choose a new benchmark file")
    if not remote and output.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError("write the benchmark outside the stream")
    manifest = read_manifest(root, stream_id)
    output.parent.mkdir(parents=True, exist_ok=True)
    if remote and cache is not None:
        Path(cache).mkdir(parents=True, exist_ok=True)
    variants = [("serial", 0, 0), ("workers", workers, 1), ("prefetch", workers, prefetch)]
    options = dict(stream_id=manifest["id"], batch_size=batch_size, seed=seed, shuffle=shuffle)
    runs = []
    valid_actions = None
    for rep in range(-warmup, repeats):
        offset = rep % len(variants)
        for label, processes, depth in variants[offset:] + variants[:offset]:
            with TemporaryDirectory(dir=cache if remote else None) as folder:
                settings = dict(options, workers=processes, prefetch=depth or 1)
                if remote:
                    settings.update(cache=folder, cache_bytes=cache_bytes)
                for phase in ("cold", "repeat") if remote else ("local",):
                    row = _measure(root, manifest, settings)
                    if valid_actions is not None and row["valid_actions"] != valid_actions:
                        raise ValueError("the number of supervised actions changed")
                    valid_actions = row["valid_actions"]
                    if rep >= 0:
                        runs.append(
                            dict(
                                repetition=rep + 1,
                                setting=label,
                                phase=phase,
                                workers=processes,
                                prefetch=depth,
                                **row,
                            )
                        )
    summary = []
    for setting, phase in dict.fromkeys((r["setting"], r["phase"]) for r in runs):
        rows = [r for r in runs if (r["setting"], r["phase"]) == (setting, phase)]
        measures = {}
        for name in ("seconds", "samples_per_second", "first_batch_ms", "next_p95_ms"):
            values = [r[name] for r in rows if r[name] is not None]
            measures[name] = median(values) if values else None
        summary.append(dict(setting=setting, phase=phase, **measures))
    packages = ["torch", "webdataset", "numpy"] + (["boto3", "botocore"] if remote else [])
    report = dict(
        format="robodatakit.stream-benchmark/1",
        version=manifest["version"],
        samples=manifest["samples"],
        schema=manifest["schema"],
        shards=len(manifest["shards"]),
        shard_size=manifest["shard_size"],
        bytes=sum(s["bytes"] for s in manifest["shards"]),
        environment=dict(
            system=platform.system(),
            machine=platform.machine(),
            python=platform.python_version(),
            packages={p: version(p) for p in packages},
        ),
        storage=storage_label or ("S3" if remote else "local"),
        config=dict(
            options,
            workers=workers,
            prefetch=prefetch,
            repeats=repeats,
            warmup=warmup,
            cache_bytes=cache_bytes if remote else 0,
        ),
        medians=summary,
        runs=runs,
    )
    atomic_json(output, report)
    return report
