"""Run a fixed split and retain decision evidence independently of the scheduling backend."""

from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .batch_store import digest
from .memory_cpu import fit
from .mining_review import event, evidence, locate, viewer
from .mining_scene import jobs_for, score, simulate, unpack
from .mining_store import read_trace, run_jobs, score_key
from .vision_corpus import read_corpus


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, allow_nan=False, indent=2)
        stream.write("\n")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@contextmanager
def publish(output):
    """The driver exposes a directory only after every job and report succeeds."""
    dest = Path(output)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f"output already exists: {dest}")
    with TemporaryDirectory(dir=dest.parent, prefix=".robodatakit-") as tmp:
        root = Path(tmp) / "result"
        root.mkdir()
        yield root
        root.rename(dest)


def _plan(models, split):
    jobs = {}
    entries = []
    for arm, policy in models:
        for job in jobs_for(policy, split):
            key = digest(job)
            jobs[key] = job
            entries.append(
                dict(
                    arm=arm,
                    seed=job["policy"]["seed"],
                    session=job["session"],
                    scene=job["scene"],
                    key=key,
                )
            )
    return jobs, entries


def run_split(root, models, split, *, store=None, workers=2, address=None):
    """Execute identical checkpoints once. Preserve each arm's pairing in the event index."""
    if address and not store:
        raise ValueError("a Ray cluster requires a shared S3 store")
    folder = root / split
    media = folder / "traces"
    media.mkdir(parents=True)
    jobs, entries = _plan(models, split)
    start = perf_counter()
    if store:
        results, metrics = run_jobs(jobs.values(), store=store, workers=workers, address=address)
        remote = {r["key"]: r for r in results}
    else:
        metrics = dict(jobs=len(jobs), workers=1)
    rows = {}
    sampled = set()
    for key, job in jobs.items():
        if store:
            row = remote[key]
            raw = None
        else:
            raw = simulate(job)
            row = dict(key=key, score_key=score_key(key, 3.0), score=score(raw))
        s = row["score"]
        model = digest(job["policy"])
        if s["failed"] or (s["outcome"] == "verified" and model not in sampled):
            if not s["failed"]:
                sampled.add(model)
            if raw is None:
                raw = read_trace(store, key)
            unpack(raw, key)
            if score(raw) != s:
                raise ValueError("stored score disagrees with simulation evidence")
            (media / f"{key}.json.gz").write_bytes(raw)
            row["trace_sha256"] = sha256(raw).hexdigest()
        rows[key] = row
    if not store:
        elapsed = perf_counter() - start
        metrics.update(wall_s=elapsed, episodes_per_s=len(jobs) / elapsed)
    index = [dict(e, **rows[e["key"]]) for e in entries]
    write(folder / "index.json", index)
    write(folder / "metrics.json", metrics)
    return index


def _inputs(corpus, seeds):
    if (
        not seeds
        or any(type(s) is not int or not 0 <= s < 2**63 for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("choose distinct nonnegative training seeds")
    return [("baseline", fit(corpus, mode="history", seed=seed)) for seed in seeds]


def _batch(root, corpus, seeds, models, index):
    """Recover the review queue from verified failures, never from browser-supplied features."""
    jobs, expected = _plan(models, "development")
    if len(index) != len(expected):
        raise ValueError("incomplete development index")
    representatives = {}
    groups = {}
    failures = 0
    for row, entry in zip(index, expected):
        key = entry["key"]
        if any(row[k] != v for k, v in entry.items()) or row["score_key"] != score_key(key, 3.0):
            raise ValueError("development run differs from the registered training plan")
        if not row["score"]["failed"]:
            continue
        failures += 1
        raw = (root / "development" / "traces" / f"{key}.json.gz").read_bytes()
        if sha256(raw).hexdigest() != row["trace_sha256"] or row["score"] != score(raw):
            raise ValueError("failure evidence has changed")
        run = unpack(raw, key)
        frame = locate(run, row["score"])
        signature = evidence(run, frame)
        groups.setdefault(signature, []).append(key)
        representatives.setdefault(signature, (run, frame))
    events = [event(run, i, groups[sig]) for sig, (run, i) in representatives.items()]
    batch = dict(
        format="robodatakit.mining.batch/1",
        corpus=corpus.digest,
        seeds=list(seeds),
        index=digest(index),
        episodes=len(jobs),
        failures=failures,
        events=events,
    )
    return dict(batch=digest(batch), **batch), {r["key"]: r for r, _ in representatives.values()}


def collect(dataset, output, *, seeds=(28, 29, 30), **backend):
    corpus = read_corpus(dataset)
    models = _inputs(corpus, seeds)
    with publish(output) as root:
        index = run_split(root, models, "development", **backend)
        batch, traces = _batch(root, corpus, seeds, models, index)
        write(root / "batch.json", batch)
        viewer(root / "review.html", batch, traces)
    return dict(
        episodes=batch["episodes"],
        failures=batch["failures"],
        events=len(batch["events"]),
        batch=batch["batch"],
    )


def load_batch(corpus, directory):
    root = Path(directory)
    saved = read(root / "batch.json")
    if saved["corpus"] != corpus.digest:
        raise ValueError("the review and the training corpus differ")
    models = _inputs(corpus, saved["seeds"])
    batch, traces = _batch(
        root, corpus, saved["seeds"], models, read(root / "development" / "index.json")
    )
    if saved != batch:
        raise ValueError("the development evidence or review batch changed")
    return models, batch, traces
