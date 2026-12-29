"""Schedule bounded Ray simulations and publish independently reusable traces and scores."""

from contextlib import closing
from gzip import BadGzipFile
from math import isfinite
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import zlib

from .batch_store import SHA, digest, fingerprint
from .distributed import _cluster, _schedule
from .s3_store import S3Store

SCORE_REVISION = "robodatakit.mining.score/1"


def _key(key):
    if not isinstance(key, str) or not SHA.fullmatch(key):
        raise ValueError("expected a simulation digest")
    return key


def _seconds(value):
    if type(value) not in (int, float) or not isfinite(value) or value <= 0:
        raise ValueError("expected a finite positive duration")
    return float(value)


def score_key(key, recovery_s):
    """Keep the scoring rule independent of the sensor and policy inputs."""
    return digest(dict(trace=_key(key), revision=SCORE_REVISION, recovery_s=_seconds(recovery_s)))


def _read(remote, path, key):
    """Retain the ETag of a broken receipt so repairs cannot overwrite a newer publication."""
    try:
        receipt, tag = remote.read_json(path, tolerate_damage=True)
    except FileNotFoundError:
        return None, None
    try:
        value = receipt["value"]
        if value["key"] == key and digest(value) == receipt["digest"]:
            return value, tag
    except (KeyError, TypeError, ValueError):
        pass
    return None, tag


def _publish(remote, path, value, tag):
    remote.compare_and_set(path, dict(value=value, digest=digest(value)), tag)


def _trace(remote, key, job=None):
    """Download and verify the media even on a score hit. Only a worker may repair a trace."""
    from .mining_scene import simulate, unpack

    path = f"mining/traces/{_key(key)}.json"
    receipt, tag = _read(remote, path, key)
    with TemporaryDirectory() as tmp:
        local = Path(tmp) / "trace.gz"
        if receipt is not None:
            try:
                remote.download(receipt["artifact"], local)
                raw = local.read_bytes()
                unpack(raw, key)
                return raw, receipt["artifact"], True
            except (
                FileNotFoundError,
                KeyError,
                ValueError,
                TypeError,
                BadGzipFile,
                EOFError,
                IsADirectoryError,
                zlib.error,
            ):
                pass
        if job is None:
            raise ValueError(f"missing or damaged simulation trace {key}")

        raw = simulate(job)
        local = Path(tmp) / "replacement.gz"
        local.write_bytes(raw)
        artifact = fingerprint(local)
        remote.upload(local, artifact)
        remote.verify(artifact)
        _publish(remote, path, dict(key=key, artifact=artifact), tag)
        return raw, artifact, False


def read_trace(store, key):
    """Fetch one verified compressed trajectory by simulation digest."""
    _key(key)
    remote = S3Store(store)
    with closing(remote.client):
        return _trace(remote, key)[0]


def _score(remote, key, raw, artifact, recovery_s):
    from .mining_scene import score

    identity = score_key(key, recovery_s)
    path = f"mining/scores/{identity}.json"
    cached, tag = _read(remote, path, identity)
    if cached and cached.get("artifact") == artifact and isinstance(cached.get("score"), dict):
        return cached["score"], True
    result = score(raw, recovery_s=recovery_s)
    _publish(remote, path, dict(key=identity, artifact=artifact, score=result), tag)
    return result, False


def _worker(index, items, *, store, recovery_s, retries):
    import ray
    import resource

    start = perf_counter()
    (job,) = items
    key = digest(job)
    remote = S3Store(store, attempts=retries + 1)
    with closing(remote.client):
        raw, artifact, reused = _trace(remote, key, job)
        result, hit = _score(remote, key, raw, artifact, recovery_s)
    row = dict(key=key, score_key=score_key(key, recovery_s), score=result)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return [
        dict(
            index=index,
            row=row,
            node=ray.get_runtime_context().get_node_id(),
            seconds=perf_counter() - start,
            peak_mib=rss / ((1 << 20) if sys.platform == "darwin" else 1024),
            trace_hit=reused,
            score_hit=hit,
        )
    ]


def _ordered(completed, keys, recovery_s):
    """Reject missing, substituted or repeated results before publishing the index."""
    ordered = sorted(completed, key=lambda x: x["index"])
    if len(keys) != len(ordered):
        raise ValueError("incomplete simulation results")
    for i, (key, result) in enumerate(zip(keys, ordered)):
        row = result["row"]
        if (
            result["index"] != i
            or row["key"] != key
            or row["score_key"] != score_key(key, recovery_s)
            or not isinstance(row["score"], dict)
        ):
            raise ValueError("simulation results do not match the submitted jobs")
    return [item["row"] for item in ordered]


def run_jobs(
    jobs,
    *,
    store,
    workers=2,
    address=None,
    retries=2,
    recovery_s=3.0,
    hourly_usd=None,
    progress_timeout=180,
):
    """Return ordered scores and timing for one complete simulation index.

    Each task has a retry budget for worker loss. The S3 client independently
    retries transient transport errors. A duplicate delivery can reuse either
    receipt and cannot add another row to the index.

    The cost estimate uses the hourly price of the whole cluster. Peak memory
    is the highest process lifetime RSS among workers that returned a result.
    """
    if type(workers) is not int or workers < 1 or type(retries) is not int or not 0 <= retries <= 20:
        raise ValueError("choose a positive concurrency limit and 0 to 20 retries")
    if hourly_usd is not None and (
        type(hourly_usd) not in (int, float) or not isfinite(hourly_usd) or hourly_usd < 0
    ):
        raise ValueError("supply a finite nonnegative hourly cost for the entire cluster")
    recovery_s = _seconds(recovery_s)
    timeout = _seconds(progress_timeout)
    jobs = list(jobs)
    if not jobs or any(not isinstance(job, dict) for job in jobs):
        raise ValueError("expected a nonempty collection of simulation jobs")
    keys = [digest(job) for job in jobs]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate simulation jobs would bias the result")

    start = perf_counter()
    remote = S3Store(store, attempts=retries + 1)
    with closing(remote.client), _cluster(address or "local") as ray:
        task = ray.remote(
            num_cpus=1, scheduling_strategy="SPREAD", max_retries=retries, retry_exceptions=False
        )(_worker)
        params = dict(store=remote.uri, recovery_s=recovery_s, retries=retries)
        completed = list(_schedule(ray, task, jobs, params, 1, workers, timeout))
        rows = _ordered(completed, keys, recovery_s)
        index = dict(revision=SCORE_REVISION, recovery_s=recovery_s, rows=rows)
        manifest = digest(index)
        remote.put_once(f"mining/indexes/{manifest}.json", index)
    elapsed = perf_counter() - start
    metrics = dict(
        jobs=len(rows),
        workers=workers,
        nodes_used=len({r["node"] for r in completed}),
        wall_s=elapsed,
        episodes_per_s=len(rows) / elapsed,
        trace_hits=sum(r["trace_hit"] for r in completed),
        score_hits=sum(r["score_hit"] for r in completed),
        peak_worker_mib=max(r["peak_mib"] for r in completed),
        worker_seconds=sum(r["seconds"] for r in completed),
        hourly_usd=hourly_usd,
        cost_per_1000_usd=None
        if hourly_usd is None
        else elapsed * hourly_usd * 1000 / (3600 * len(rows)),
        manifest=manifest,
        recovery_s=recovery_s,
    )
    return rows, metrics
