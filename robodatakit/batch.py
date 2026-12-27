"""Bounded parallel conversion of independent recordings with per-recording checkpoints."""

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import errno
import json
import multiprocessing
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
import uuid

import numpy as np

from . import batch_store as storage
from .conversion import convert
from .conversion_model import _policy


def _local(root, name):
    if not isinstance(name, str) or not name or Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError("use relative paths inside the plan directory")
    path = root / name
    if path == root or any(p.is_symlink() for p in (path, *path.parents) if p.is_relative_to(root)):
        raise ValueError("expected a local recording or mapping without symbolic links")
    return path


def read_plan(path):
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict) or obj.keys() - {"to", "alignment", "max_skew_ms", "recordings"}:
        raise ValueError("unexpected batch options")
    if obj.get("to") not in ("lerobot", "hdf5"):
        raise ValueError("choose lerobot or hdf5 for batch output")
    rows = obj.get("recordings")
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected a nonempty recordings list")
    options = dict(
        to=obj["to"], alignment=obj.get("alignment", "causal"), max_skew_ms=obj.get("max_skew_ms")
    )
    _policy(options["alignment"], options["max_skew_ms"], 1)
    ids = set()
    for row in rows:
        if not isinstance(row, dict) or row.keys() - {"id", "source", "mapping"}:
            raise ValueError("invalid recording entry")
        label = row.get("id")
        if not isinstance(label, str) or not label.strip() or label in ids:
            raise ValueError("provide a distinct nonempty ID for every recording")
        ids.add(label)
        _local(path.parent, row.get("source"))
        if "mapping" in row:
            _local(path.parent, row["mapping"])
    return options, sorted(rows, key=lambda r: r["id"])


def _inputs(root, row):
    return {k: storage.fingerprint(_local(root, row[k])) for k in ("source", "mapping") if k in row}


def _convert(root, store, row, recipe):
    inputs = _inputs(root, row)
    key = storage.digest(dict(recipe=recipe, recording=row, inputs=inputs))
    options = recipe["options"]
    target = options["to"]
    result = storage.cached(store, key, target)
    hit = result is not None
    if not hit:
        with TemporaryDirectory(dir=store / "staging") as staging:
            folder = Path(staging) / "object"
            folder.mkdir()
            output = folder / ("data.h5" if target == "hdf5" else "data")
            result = convert(
                root / row["source"],
                output,
                mapping=root / row["mapping"] if "mapping" in row else None,
                **options,
            )
            if not result["verified"] or _inputs(root, row) != inputs:
                raise ValueError("source or mapping changed during conversion")
            result = storage.commit_object(store, folder, key, target, result)
    return dict(row, inputs=inputs, **result), hit


def _transient(exc):
    return isinstance(exc, (TimeoutError, ConnectionError, InterruptedError, BlockingIOError)) or (
        isinstance(exc, OSError) and exc.errno in (errno.EBUSY, errno.ETIMEDOUT, errno.EAGAIN)
    )


def _attempt(root, store, row, recipe, retries, backoff):
    started = perf_counter()
    failures = []
    for attempt in range(retries + 1):
        try:
            record, hit = _convert(root, store, row, recipe)
        except Exception as exc:
            retry = _transient(exc) and attempt < retries
            delay = min(30.0, backoff * 2 ** min(attempt, 30)) if retry else 0
            failures.append(dict(type=type(exc).__name__, message=str(exc), delay_s=delay))
            if retry:
                sleep(delay)
                continue
            record, hit = None, False
        return dict(
            id=row["id"],
            record=record,
            cache_hit=hit,
            errors=failures,
            attempts=attempt + 1,
            seconds=perf_counter() - started,
        )


def _shard(index, rows, params):
    return [dict(_attempt(row=row, **params), shard=index) for row in rows]


def _schedule(shards, params, workers):
    if workers == 1:
        for index, rows in shards:
            yield from _shard(index, rows, params)
        return
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        pending = set()
        while True:
            while len(pending) < 2 * workers:
                task = next(shards, None)
                if task is None:
                    break
                pending.add(pool.submit(_shard, *task, params))
            if not pending:
                return
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                yield from future.result()


def _metrics(jobs, elapsed):
    finished = [j["record"] for j in jobs if j["record"]]
    episodes = sum(r["episodes"] for r in finished)
    frames = sum(r["frames"] for r in finished)
    return dict(
        seconds=elapsed,
        completed=len(finished),
        failed=len(jobs) - len(finished),
        cache_hits=sum(j["cache_hit"] for j in jobs),
        retries=sum(j["attempts"] - 1 for j in jobs),
        input_bytes=sum(r["inputs"]["source"]["bytes"] for r in finished),
        output_bytes=sum(r["artifact"]["bytes"] for r in finished),
        episodes=episodes,
        frames=frames,
        episodes_per_second=episodes / elapsed,
        frames_per_second=frames / elapsed,
        p95_recording_s=float(np.quantile([j["seconds"] for j in jobs], 0.95)),
    )


def run_batch(plan, store, *, workers=1, shard_size=8, retries=2, backoff=0.25, max_shards=None):
    """Convert one collection, reusing only intact artifacts. Publish only a complete snapshot."""
    started = perf_counter()
    plan = Path(plan).resolve(strict=True)
    store = Path(store).resolve()
    if store.is_relative_to(plan.parent) or plan.is_relative_to(store):
        raise ValueError("keep the store separate from the plan directory")
    if any(
        type(n) is not int or n < 1
        for n in (workers, shard_size, max_shards if max_shards is not None else 1)
    ):
        raise ValueError("provide positive worker, shard size and shard limit values")
    if (
        type(retries) is not int
        or not 0 <= retries <= 20
        or type(backoff) not in (int, float)
        or not 0 <= backoff <= 30
    ):
        raise ValueError("choose 0 to 20 retries and a backoff from 0 to 30 seconds")
    options, rows = read_plan(plan)
    recipe = storage.recipe(options)
    scheduled = len(rows) if max_shards is None else min(len(rows), max_shards * shard_size)
    count = (scheduled + shard_size - 1) // shard_size
    shards = ((i // shard_size, rows[i : i + shard_size]) for i in range(0, scheduled, shard_size))
    params = dict(root=plan.parent, store=store, recipe=recipe, retries=retries, backoff=backoff)
    with storage.writer(store):
        run = uuid.uuid4().hex
        jobs = sorted(_schedule(shards, params, min(workers, count)), key=lambda j: j["id"])
        version = None
        status = "paused"
        if any(j["record"] is None for j in jobs):
            status = "failed"
        elif scheduled == len(rows):
            # A later shard can take minutes. Check earlier recordings again before publishing.
            if (options, rows) != read_plan(plan):
                raise ValueError("batch plan changed during conversion")
            for row, job in zip(rows, jobs):
                if _inputs(plan.parent, row) != job["record"]["inputs"]:
                    raise ValueError(f"input changed before publication: {row['id']}")
                artifact = job["record"]["artifact"]
                path = storage.payload(store, artifact["sha256"], options["to"])
                if not storage.intact(path, artifact):
                    raise ValueError(f"artifact changed before publication: {row['id']}")
            version = storage.publish(store, recipe, [job["record"] for job in jobs])
            status = "published"
        report = dict(
            run=run,
            status=status,
            version=version,
            recipe=recipe,
            workers=min(workers, count),
            shard_size=shard_size,
            shards=count,
            planned=len(rows),
            jobs=jobs,
            metrics=_metrics(jobs, perf_counter() - started),
        )
        storage.atomic_json(store / "runs" / (run + ".json"), report)
        return report


COMMANDS = ("batch", "batch-verify", "batch-diff", "batch-select")


def register(commands):
    run = commands.add_parser(
        "batch", help="Convert recording shards and publish a verified dataset version"
    )
    run.add_argument("plan", type=Path)
    run.add_argument("--store", type=Path, required=True)
    run.add_argument("--workers", type=int, default=1)
    run.add_argument("--shard-size", type=int, default=8, help="Recordings per scheduling unit")
    run.add_argument(
        "--retries", type=int, default=2, help="Additional attempts for transient I/O errors"
    )
    run.add_argument("--backoff", type=float, default=0.25, help="Initial retry delay in seconds")
    run.add_argument(
        "--max-shards", type=int, help="Process only this many leading shards for a recovery drill"
    )
    check = commands.add_parser("batch-verify", help="Verify a snapshot and all stored artifacts")
    check.add_argument("store", type=Path)
    check.add_argument("--version", help="Full version ID, defaults to CURRENT")
    diff = commands.add_parser("batch-diff", help="Compare two immutable dataset manifests")
    diff.add_argument("store", type=Path)
    diff.add_argument("before")
    diff.add_argument("after")
    pin = commands.add_parser("batch-select", help="Verify and activate a stored version")
    pin.add_argument("store", type=Path)
    pin.add_argument("version")


def dispatch(args):
    if args.command == "batch":
        result = run_batch(
            args.plan,
            args.store,
            workers=args.workers,
            shard_size=args.shard_size,
            retries=args.retries,
            backoff=args.backoff,
            max_shards=args.max_shards,
        )
        print(json.dumps({k: v for k, v in result.items() if k not in ("jobs", "recipe")}, indent=2))
        for job in result["jobs"]:
            if not job["record"]:
                print(f"{job['id']} failed: {job['errors'][-1]['message']}", file=sys.stderr)
        return int(result["status"] == "failed")
    if args.command == "batch-select":
        storage.select_version(args.store, args.version)
        print(f"Current version {args.version}")
    elif args.command == "batch-diff":
        print(json.dumps(storage.diff_versions(args.store, args.before, args.after), indent=2))
    else:
        data = storage.load_version(args.store, args.version, verify=True)
        print(f"Verified {data['version']} ({len(data['recordings'])} recordings)")
    return 0
