"""Run recording conversions on Ray with portable checkpoints in an S3 prefix."""

from contextlib import contextmanager
from functools import partial
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from uuid import uuid4

from . import batch, batch_store as local
from .s3_store import S3Store, transient

SNAPSHOT = "robodatakit.inputs/1"


def _identity(value):
    if not isinstance(value, str) or not local.SHA.fullmatch(value):
        raise ValueError("expected a full snapshot or version ID")
    return value


def _pinned(remote, folder, identity, schema):
    data = remote.get_json(f"{folder}/{_identity(identity)}.json")
    if not isinstance(data, dict) or local.digest(data) != identity or data.get("format") != schema:
        raise ValueError(f"invalid {folder} manifest")
    return data


def stage_plan(plan, store):
    """Freeze local sources and mappings before admitting the snapshot to the queue."""
    plan = Path(plan).resolve(strict=True)
    options, rows = batch.read_plan(plan)
    remote = S3Store(store)
    inputs = []
    seen = set()
    for row in rows:
        signatures = batch._inputs(plan.parent, row)
        for field, expected in signatures.items():
            if expected["sha256"] not in seen:
                remote.upload(plan.parent / row[field], expected)
                remote.verify(expected)
                seen.add(expected["sha256"])
        inputs.append(signatures)
    if batch.read_plan(plan) != (options, rows) or any(
        batch._inputs(plan.parent, row) != sig for row, sig in zip(rows, inputs)
    ):
        raise ValueError("plan or inputs changed while staging")
    snapshot = dict(format=SNAPSHOT, plan=dict(options, recordings=rows), inputs=inputs)
    identity = local.digest(snapshot)
    remote.put_once(f"inputs/{identity}.json", snapshot)
    return identity


def _read_snapshot(remote, identity):
    data = _pinned(remote, "inputs", identity, SNAPSHOT)
    # Apply the same path, option and ID checks even to remotely supplied snapshots.
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "plan.json"
        local.atomic_json(path, data["plan"])
        options, rows = batch.read_plan(path)
    inputs = data["inputs"]
    if rows != data["plan"]["recordings"] or len(inputs) != len(rows):
        raise ValueError("input manifest order or length mismatch")
    for row, sig in zip(rows, inputs):
        if set(sig) != row.keys() - {"id"}:
            raise ValueError("missing or unexpected input signature")
    return options, [dict(entry=row, inputs=sig) for row, sig in zip(rows, inputs)]


def _key(item, recipe):
    return local.digest(dict(recipe=recipe, recording=item["entry"], inputs=item["inputs"]))


def _matches(record, key, item):
    row = item["entry"]
    return (
        isinstance(record, dict)
        and record.keys() == row.keys() | {"key", "inputs", "episodes", "frames", "images", "artifact"}
        and record["key"] == key
        and record["inputs"] == item["inputs"]
        and all(record[k] == v for k, v in row.items())
        and all(type(record[k]) is int and record[k] >= 0 for k in ("episodes", "frames", "images"))
    )


def _cached(remote, key, item):
    try:
        receipt, tag = remote.read_json(f"cache/{key}.json", tolerate_damage=True)
    except FileNotFoundError:
        return None, None
    try:
        record = receipt["value"]
        if local.digest(record) == receipt["digest"] and _matches(record, key, item):
            remote.verify(record["artifact"])
            return record, tag
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        pass
    # Repair only the damaged revision we actually observed.
    return None, tag


def _convert(remote, item, recipe):
    row, inputs = item["entry"], item["inputs"]
    key = _key(item, recipe)
    cached, tag = _cached(remote, key, item)
    if cached is not None:
        return cached, True
    with TemporaryDirectory() as tmp:
        root, store = Path(tmp) / "input", Path(tmp) / "store"
        for field in ("source", "mapping"):
            if field not in row:
                continue
            path = batch._local(root, row[field])
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():  # A mapping can live inside the source directory.
                if local.fingerprint(path) != inputs[field]:
                    raise ValueError("overlapping inputs disagree")
            else:
                remote.download(inputs[field], path)
        with local.writer(store):
            record, _ = batch._convert(root, store, row, recipe)
            if record["key"] != key:
                raise ValueError("downloaded inputs do not match the snapshot")
            artifact = record["artifact"]
            output = local.payload(store, artifact["sha256"], recipe["options"]["to"])
            remote.upload(output, artifact)
            remote.verify(artifact)
        remote.compare_and_set(f"cache/{key}.json", dict(value=record, digest=local.digest(record)), tag)
        return record, False


def _attempt(operation, retries, backoff):
    """Retry a transient recording failure without redoing its successful neighbors."""
    errors = []
    for index in range(retries + 1):
        try:
            result = operation()
        except Exception as exc:
            retry = index < retries and (batch._transient(exc) or transient(exc))
            delay = min(30.0, backoff * 2**index) if retry else 0
            errors.append(dict(type=type(exc).__name__, message=str(exc), delay_s=delay))
            if retry:
                sleep(delay)
                continue
            result = (None, False)
        return result, errors, index + 1


def _verify(remote, record):
    remote.verify(record["artifact"])
    return record, False


def _worker(index, items, store, recipe, retries, backoff, verify):
    import ray

    if local.recipe(recipe["options"]) != recipe:
        raise ValueError("the worker and driver have different conversion code or runtimes")
    # Retries here apply to a whole recording. Disable nested SDK retries.
    remote = S3Store(store, attempts=1)
    node = ray.get_runtime_context().get_node_id()
    jobs = []
    for item in items:
        start = perf_counter()
        if verify:
            operation = partial(_verify, remote, item)
        else:
            operation = partial(_convert, remote, item, recipe)
        (record, hit), errors, attempts = _attempt(operation, retries, backoff)
        jobs.append(
            dict(
                id=item["id"] if verify else item["entry"]["id"],
                node_id=node,
                shard=index,
                record=record,
                cache_hit=hit,
                attempts=attempts,
                errors=errors,
                seconds=perf_counter() - start,
            )
        )
    return jobs


def _schedule(ray, task, rows, params, size, limit, timeout=None):
    """Bound outstanding object references and consume shards as soon as they finish."""
    pending = []
    cursor = 0
    try:
        while pending or cursor < len(rows):
            while cursor < len(rows) and len(pending) < limit:
                group = rows[cursor : cursor + size]
                pending.append(task.remote(cursor // size, group, **params))
                cursor += size
            ready, pending = ray.wait(pending, num_returns=1, timeout=timeout)
            if not ready:
                raise TimeoutError(
                    "no shard finished within the progress timeout. Resume the snapshot when capacity is available"
                )
            yield from ray.get(ready[0])
    finally:
        for ref in pending:
            ray.cancel(ref, force=False)


@contextmanager
def _cluster(address):
    import ray

    owned = not ray.is_initialized()
    if owned:
        ray.init(address=address, include_dashboard=False, log_to_driver=False)
    try:
        yield ray
    finally:
        if owned:
            ray.shutdown()


def _current(remote):
    try:
        value, tag = remote.read_json("CURRENT")
    except FileNotFoundError:
        return None
    _identity(value)
    return tag


def run_distributed(
    snapshot,
    store,
    *,
    address="local",
    max_in_flight=4,
    shard_size=4,
    max_shards=None,
    retries=2,
    backoff=0.25,
    task_retries=2,
    progress_timeout=None,
):
    """Convert a pinned S3 input snapshot and conditionally publish a complete version."""
    start = perf_counter()
    if any(
        type(n) is not int or n < 1
        for n in (max_in_flight, shard_size, 1 if max_shards is None else max_shards)
    ):
        raise ValueError("choose positive shard and concurrency limits")
    if any(type(n) is not int or not 0 <= n <= 20 for n in (retries, task_retries)):
        raise ValueError("choose 0 to 20 retries")
    if type(backoff) not in (int, float) or not 0 <= backoff <= 30:
        raise ValueError("choose a backoff from 0 to 30 seconds")
    if progress_timeout is not None and (
        type(progress_timeout) not in (int, float)
        or not isfinite(progress_timeout)
        or progress_timeout <= 0
    ):
        raise ValueError("choose a positive timeout in seconds")
    remote = S3Store(store)
    options, rows = _read_snapshot(remote, snapshot)
    recipe = local.recipe(options)
    original = _current(remote)
    scheduled = rows if max_shards is None else rows[: max_shards * shard_size]
    params = dict(store=store, recipe=recipe, retries=retries, backoff=backoff, verify=False)
    version = None
    with _cluster(address) as ray:
        task = ray.remote(
            num_cpus=1, scheduling_strategy="SPREAD", max_retries=task_retries, retry_exceptions=False
        )(_worker)
        jobs = sorted(
            _schedule(ray, task, scheduled, params, shard_size, max_in_flight, progress_timeout),
            key=lambda j: j["id"],
        )
        if [j["id"] for j in jobs] != [x["entry"]["id"] for x in scheduled]:
            raise ValueError("the returned jobs do not match the scheduled recordings")
        status = "failed" if any(j["record"] is None for j in jobs) else "paused"
        if status != "failed" and len(scheduled) == len(rows):
            records = [j["record"] for j in jobs]
            if not all(
                _matches(record, _key(item, recipe), item) for item, record in zip(rows, records)
            ):
                raise ValueError("the conversion results do not match the input snapshot")
            # Recheck early results after the last shard finishes. Keep the bytes off the driver.
            by_id = {j["id"]: j for j in jobs}
            params["verify"] = True
            checked = set()
            for check in _schedule(
                ray, task, records, params, shard_size, max_in_flight, progress_timeout
            ):
                job = by_id[check["id"]]
                job["errors"].extend(check["errors"])
                job["attempts"] += check["attempts"] - 1
                job["seconds"] += check["seconds"]
                if check["record"] is None:
                    job["record"] = None
                    job["cache_hit"] = False
                    status = "failed"
                checked.add(check["id"])
            if checked != by_id.keys():
                raise ValueError("incomplete verification pass")
            if status != "failed":
                manifest = dict(format=local.VERSION, recipe=recipe, recordings=records)
                version = local.digest(manifest)
                remote.put_once(f"versions/{version}.json", manifest)
                remote.compare_and_set("CURRENT", version, original)
                status = "published"
    metrics = batch._metrics(jobs, perf_counter() - start)
    metrics["nodes_used"] = len({j["node_id"] for j in jobs})
    report = dict(
        run=uuid4().hex,
        snapshot=snapshot,
        version=version,
        status=status,
        recipe=recipe,
        planned=len(rows),
        shards=(len(scheduled) + shard_size - 1) // shard_size,
        shard_size=shard_size,
        max_in_flight=max_in_flight,
        task_retries=task_retries,
        progress_timeout=progress_timeout,
        retries=retries,
        backoff=backoff,
        jobs=jobs,
        metrics=metrics,
    )
    _save_report(remote, report)
    return report


def _save_report(remote, report):
    try:
        remote.put_json(f"runs/{report['run']}.json", report)
    except Exception as exc:
        # Losing an optional diagnostic cannot undo the conditional write to CURRENT.
        report["warning"] = f"Run report upload failed ({type(exc).__name__}). Save this result locally."


def _version(remote, version):
    if version is None:
        version = remote.get_json("CURRENT")
    return dict(_pinned(remote, "versions", version, local.VERSION), version=version)


def verify_version(store, version=None):
    """Read a complete version without relying on mutable receipts or local inputs."""
    remote = S3Store(store)
    manifest = _version(remote, version)
    for record in manifest["recordings"]:
        remote.verify(record["artifact"])
    return manifest


def fetch_version(store, destination, version=None):
    """Install a verified S3 version as a local batch store in a new directory."""
    remote = S3Store(store)
    manifest = _version(remote, version)
    destination = Path(destination).absolute()
    if destination.exists() or destination.is_symlink():
        raise ValueError("choose a new destination for the downloaded collection")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        root = Path(tmp) / "store"
        recipe = manifest["recipe"]
        with local.writer(root):
            for record in manifest["recordings"]:
                artifact = record["artifact"]
                path = local.payload(root, artifact["sha256"], recipe["options"]["to"])
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    remote.download(artifact, path)
                if not local.intact(path, artifact):
                    raise ValueError("downloaded artifact mismatch")
            identity = local.publish(root, recipe, manifest["recordings"])
            if identity != manifest["version"]:
                raise ValueError("downloaded version mismatch")
        root.rename(destination)
    return identity
