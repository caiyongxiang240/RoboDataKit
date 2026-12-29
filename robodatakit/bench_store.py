"""Run paired benchmark episodes through the shared Ray scheduler and S3 receipts."""

from . import mining_store

SCORE_REVISION = "robodatakit.benchmark.score/1"


def _engine():
    from . import bench_engine

    return bench_engine


def _benchmark():
    return mining_store.Simulation("benchmark", SCORE_REVISION, _engine)


def score_key(key, recovery_s):
    """Version the evaluation independently of the simulated trajectory."""
    return _benchmark().score_key(key, recovery_s)


def read_trace(store, key):
    """Read and verify a compressed benchmark episode from shared storage."""
    return mining_store.read_trace(store, key, simulation=_benchmark())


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
    """Publish one complete benchmark index in submission order and return its rows and timing."""
    return mining_store.run_jobs(
        jobs,
        store=store,
        workers=workers,
        address=address,
        retries=retries,
        recovery_s=recovery_s,
        hourly_usd=hourly_usd,
        progress_timeout=progress_timeout,
        simulation=_benchmark(),
    )
