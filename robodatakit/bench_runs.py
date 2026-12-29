"""Publish a paired run atomically and reconstruct its scorecard from saved episodes."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from time import perf_counter

from . import bench_store
from .batch_store import digest
from .bench_analysis import contrast, pair_info, summary, window_id
from .bench_engine import evaluate, simulate, unpack
from .bench_plan import ARMS, SPLITS, jobs_for, revision
from .bench_report import media, viewer
from .mining_review import event, evidence, locate, viewer as review_page
from .mining_runs import publish, read, write

SCOPES = {"all": SPLITS, "development": ("development",), "test": ("test",)}


def schedule(jobs, recovery_s, *, store=None, address=None, workers=2):
    if address and not store:
        raise ValueError("a Ray cluster requires shared storage")
    if type(workers) is not int or workers < 1:
        raise ValueError("choose a positive task limit")
    if store:
        return bench_store.run_jobs(
            jobs, store=store, workers=workers, address=address, recovery_s=recovery_s
        )
    return None, dict(jobs=len(jobs), workers=1)


def _record(root, plan, jobs, options):
    seconds = plan["recovery_s"]
    start = perf_counter()
    remote, metrics = schedule(jobs, seconds, **options)
    folder = root / "traces"
    folder.mkdir()
    rows = []
    for i, job in enumerate(jobs):
        key = digest(job)
        raw = bench_store.read_trace(options["store"], key) if remote is not None else simulate(job)
        run = unpack(raw, key)
        row = dict(key=key, score_key=bench_store.score_key(key, seconds), score=evaluate(run, seconds))
        if remote is not None and remote[i] != row:
            raise ValueError("worker score disagrees with its evidence")
        (folder / (key + ".json.gz")).write_bytes(raw)
        rows.append(dict(**row, trace_sha256=sha256(raw).hexdigest()))
    elapsed = perf_counter() - start
    metrics["collection_s"] = elapsed
    if remote is None:
        metrics.update(wall_s=elapsed, episodes_per_s=len(rows) / elapsed)
    write(root / "metrics.json", metrics)
    write(root / "index.json", rows)
    return rows


def _trace(root, row):
    raw = (root / "traces" / (row["key"] + ".json.gz")).read_bytes()
    if sha256(raw).hexdigest() != row["trace_sha256"]:
        raise ValueError("changed simulation evidence")
    return unpack(raw, row["key"])


def _queue(plan, records, episodes):
    groups = {}
    for run, score, probes in records:
        frame = locate(run, score)
        key = evidence(run, frame)
        matched = any(
            p["arm"] == "baseline"
            and p["change"] == "wait_once"
            and p["frame"] == frame
            and p["restored"]
            for p in probes
        )
        sources = groups.setdefault(key, (run, frame, matched, []))[3]
        sources.append(run["key"])
    entries = []
    traces = {}
    for run, frame, matched, sources in groups.values():

        def correction(run, index):
            return ("wait", "verified") if matched else (None, None)

        entries.append(event(run, frame, sources, intervention=correction))
        traces[run["key"]] = run
    data = dict(
        format="robodatakit.benchmark.review/1",
        manifest=digest(plan),
        failures=len(records),
        episodes=episodes,
        events=entries,
    )
    return dict(batch=digest(data), **data), traces


def _analyze(root, plan, rows, *, pages=False, saved=None):
    pairs, displays, failed = [], [], []
    searches = []
    for i in range(0, len(rows), 2):
        runs = [_trace(root, r) for r in rows[i : i + 2]]
        scores = [row["score"] for row in rows[i : i + 2]]
        info = pair_info(runs, scores, diagnose=saved is None)
        if saved is not None:
            info["interventions"] = saved[i // 2]["interventions"]
        pairs.append(dict(**info, **dict(zip(ARMS, scores))))
        if pages:
            displays.append(dict(**info, **{a: media(run, s) for a, run, s in zip(ARMS, runs, scores)}))
        if info["split"] == "development" and scores[0]["failed"]:
            failed.append((runs[0], scores[0], info["interventions"]))
        if info["split"] == "test" and scores[0]["failed"] and scores[0]["first_search"] is not None:
            searches.append(
                dict(
                    id=info["id"],
                    session=info["session"],
                    seed=info["seed"],
                    window=window_id(runs[0], scores[0]["first_search"]),
                )
            )
    batch, traces = _queue(plan, failed, sum(p["split"] == "development" for p in pairs))
    for search in searches:
        search["matches"] = [
            e["id"]
            for e in batch["events"]
            if window_id(traces[e["key"]], e["frame"]) == search["window"]
        ]
    excluded = sorted({s["session"] for s in searches if s["matches"]})
    remaining = [p for p in pairs if p["split"] == "test" and p["session"] not in excluded]
    sensitivity = contrast(remaining) if excluded and remaining else None
    overlap = dict(
        comparable=bool(batch["episodes"] and any(p["split"] == "test" for p in pairs)),
        searches=searches,
        excluded_sessions=excluded,
        remaining=sensitivity,
    )
    if pages:
        viewer(root / "report.html", plan, displays, overlap)
        if batch["episodes"]:
            review_page(root / "review.html", batch, traces)
    return dict(pairs=pairs, summary=summary(plan, pairs), overlap=overlap, batch=batch), traces


def run(plan, output, *, scope="all", **backend):
    """Freeze all jobs before dispatch. A development collection never schedules reserved cases."""
    jobs = jobs_for(plan, splits=SCOPES[scope])
    if not jobs:
        raise ValueError("the requested scope has no cases")
    with publish(output) as root:
        write(root / "plan.json", plan)
        rows = _record(root, plan, jobs, backend)
        artifacts, _ = _analyze(root, plan, rows, pages=True)
        for name, value in artifacts.items():
            write(root / (name + ".json"), value)
        write(
            root / "audit.json",
            dict(
                format="robodatakit.benchmark.audit/1",
                scope=scope,
                simulator=revision(),
                plan=digest(plan),
                index=digest(rows),
                artifacts={k: digest(v) for k, v in artifacts.items()},
            ),
        )
    return artifacts["summary"]


def audit(directory, *, replay=False, development=False):
    """Bind every index entry to its job, check its media and optionally rerun all policies."""
    root = Path(directory)
    plan = read(root / "plan.json")
    audit = read(root / "audit.json")
    if audit["format"] != "robodatakit.benchmark.audit/1" or digest(plan) != audit["plan"]:
        raise ValueError("unexpected benchmark record")
    if development and audit["scope"] != "development":
        raise ValueError("fit requires an isolated development collection")
    rows = read(root / "index.json")
    jobs = jobs_for(plan, splits=SCOPES[audit["scope"]])
    if digest(rows) != audit["index"] or len(rows) != len(jobs) or not rows:
        raise ValueError("changed benchmark index")
    for job, row in zip(jobs, rows):
        if not replay:
            job["simulator"] = audit["simulator"]
        key = digest(job)
        if key != row["key"] or row["score_key"] != bench_store.score_key(key, plan["recovery_s"]):
            raise ValueError("trace differs from the declared job or runtime")
        run = _trace(root, row)
        if evaluate(run, plan["recovery_s"]) != row["score"]:
            raise ValueError("score disagrees with saved events")
        if replay and digest(unpack(simulate(job))) != digest(run):
            raise ValueError("independent execution diverged")
    saved = read(root / "pairs.json")
    if len(saved) * 2 != len(rows) or digest(saved) != audit["artifacts"]["pairs"]:
        raise ValueError("changed paired evidence")
    rebuilt, traces = _analyze(root, plan, rows, saved=None if replay else saved)
    for name, expected in rebuilt.items():
        if audit["artifacts"][name] != digest(expected) or digest(
            read(root / (name + ".json"))
        ) != digest(expected):
            raise ValueError(f"inconsistent benchmark {name}")
    return plan, rebuilt, traces
