"""Publish a decision-level audit without replacing the benchmark scores or training data."""

from __future__ import annotations

import gzip
from hashlib import sha256
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from . import bench_probe, bench_runs
from .bench_engine import unpack
from .batch_store import _encode, digest
from .bench_events import analyze, searches
from .bench_overlap import Index
from .bench_sensor import Sensor
from .bench_statistics import compare
from .bench_score import evaluate
from .bench_store import SCORE_REVISION, score_key
from .mining_runs import publish, read, write
from .reports import write_standalone
from .scenario import ACTIONS
from .vision_corpus import read_corpus

SCORE = "robodatakit.benchmark.score/2"
FORMAT = "robodatakit.benchmark.integrity/1"
SWEEP = 0.05


def _table(path, rows, *, strings="", integers="", numbers="", flags=""):
    """Keep nullable columns typed even when an entire run has no matching events."""
    schema = pa.schema(
        [
            (name, kind)
            for fields, kind in (
                (strings, pa.string()),
                (integers, pa.int64()),
                (numbers, pa.float64()),
                (flags, pa.bool_()),
            )
            for name in fields.split()
        ]
    )
    names = set(schema.names)
    if any(row.keys() != names for row in rows):
        raise ValueError(f"unexpected columns in {path.name}")
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path, compression="zstd")


def _tables(root, decisions, examples, scans, edges):
    strings = "dataset split episode trace_key window relative instruction view_digest state_digest"
    integers = "frame start_frame length"
    _table(
        root / "decisions.parquet",
        decisions,
        strings=strings
        + " decision arm session family path recording policy corpus review proposal status action control applied_control",
        integers=integers
        + " seed tick held_from rgb depth complete due issued_frame applied_frame search_start search_end swept_frame",
        numbers="sweep_rad yaw_rad applied_yaw_rad next_yaw_rad",
        flags="low_information",
    )
    _table(
        root / "examples.parquet",
        examples,
        strings=strings + " corpus label",
        integers=integers,
        flags="low_information",
    )
    _table(
        root / "search_events.parquet",
        scans,
        strings="dataset trace_key decision",
        integers="frame search_start search_end swept_frame",
        numbers="sweep_rad",
    )
    _table(
        root / "matches.parquet",
        edges,
        strings="left_dataset left_split left_window left_relative right_dataset right_split right_window right_relative kind instruction",
        integers="left_count right_count pairs",
        numbers="image_mae range_m bearing_rad",
    )


def _examples(index, path):
    if path is None:
        return [], None
    corpus = read_corpus(path)
    rows = index.add_corpus(corpus)
    labels = {
        (s, episode): data["u"]
        for s in ("train", "validation")
        for episode, data in zip(corpus.meta[s + "_ids"], getattr(corpus, s))
    }
    for r in rows:
        target = labels[r["split"], r["episode"]][r["frame"]]
        r.update(corpus=corpus.digest, label=ACTIONS[int(target.argmax())])
    return rows, corpus.digest


def _metadata(run, dataset, plan, seconds, trace_sha256):
    job = run["job"]
    rig = Sensor(job["world"], job.get("sensor", {}))
    return dict(
        dataset=dataset,
        key=run["key"],
        trace_sha256=trace_sha256,
        plan=plan,
        simulator=job["simulator"],
        recovery_s=seconds,
        clock_hz=run["clock_hz"],
        id=job["id"],
        session=job["session"],
        split=job["split"],
        arm=job["arm"],
        seed=job["policy"]["seed"],
        policy=digest(job["policy"]),
        corpus=job["policy"].get("corpus"),
        controller=job["controller"],
        family=rig.world["kind"],
        path=digest(rig.world),
        recording=rig.motion_id,
        transform=digest(
            dict(
                scene={k: job.get(k) for k in ("world", "sensor", "timing", "clear_s", "study")},
                wait_once=job["arm"] == "Wait once",
            )
        ),
        score_key=digest([SCORE, run["key"], trace_sha256, seconds, SWEEP]),
    )


def _decision(run, row, event, episode, reviews):
    i = row["frame"]
    f = run["frames"][i]
    if i != event["frame"]:
        raise ValueError("decision and execution frames disagree")
    source = run["frames"][f["held_from"]]["source"] if f["held_from"] is not None else f["source"]
    identifiers = {
        k: episode[k] for k in ("session", "family", "path", "recording", "policy", "corpus", "seed")
    }
    j = event["applied_frame"]
    delivered = run["frames"][j] if j is not None else None
    row.update(event)
    row.update(
        **identifiers,
        decision=digest([row["dataset"], run["key"], i]),
        review=reviews.get((run["key"], i)),
        tick=f["tick"],
        held_from=f["held_from"],
        rgb=source["rgb"]["index"] if source["rgb"] else None,
        depth=source["depth"]["index"] if source["depth"] else None,
        arm=episode["arm"],
        action=f["action"],
        issued_frame=f["issued_frame"],
        applied_control=_encode(delivered["control"]).decode("ascii") if delivered else None,
        applied_yaw_rad=delivered["pose"][2] if delivered else None,
        next_yaw_rad=run["frames"][j + 1]["pose"][2]
        if delivered and j + 1 < len(run["frames"])
        else None,
        control=_encode(f["control"]).decode("ascii"),
        yaw_rad=f["pose"][2],
    )


def _records(index, run, episode, events, reviews):
    dataset = episode["dataset"]
    rows = index.add_run(run, dataset)
    if len(rows) != len(events):
        raise ValueError("policy calls and audited decisions disagree")
    ids = {}
    for row, event in zip(rows, events):
        _decision(run, row, event, episode, reviews)
        event.update(window=row["window"])
        ids[row["frame"]] = row["decision"]
    scans = [
        dict(dataset=dataset, trace_key=run["key"], decision=ids[scan["frame"]], **scan)
        for scan in searches(run, SWEEP)
    ]
    return rows, scans


def _display(episode, run, events):
    keys = ("t", "pose", "action", "issued_frame", "proposal", "status", "tracked")
    return dict(episode, frames=[{k: f[k] for k in keys} for f in run["frames"]], events=events)


class _Evidence:
    def __init__(self, root):
        self.root = root
        self.index = Index()
        self.decisions = []
        self.episodes = []
        self.scans = []
        self.displays = []
        self.sources = {}
        (root / "traces").mkdir()

    def add(self, run, dataset, manifest, seconds, reviews, raw=None):
        if raw is None:
            raw = gzip.compress(_encode(run), compresslevel=2, mtime=0)
        trace_hash = sha256(raw).hexdigest()
        folder = self.root / "traces" / dataset
        folder.mkdir(exist_ok=True)
        with (folder / (run["key"] + ".json.gz")).open("xb") as stream:
            stream.write(raw)
        score, events = analyze(run, seconds, SWEEP)
        episode = dict(_metadata(run, dataset, manifest, seconds, trace_hash), **score)
        self.episodes.append(episode)
        rows, scans = _records(self.index, run, episode, events, reviews)
        self.decisions.extend(rows)
        self.scans.extend(scans)
        if dataset == "reference":
            self.displays.append(_display(episode, run, events))
        return score

    def source(self, directory, dataset):
        path = Path(directory)
        plan, artifacts, _ = bench_runs.audit(path)
        receipt = read(path / "audit.json")
        rows = read(path / "index.json")
        if digest(rows) != receipt["index"] or digest(plan) != receipt["plan"]:
            raise ValueError("benchmark inputs changed during audit")
        batch = artifacts["batch"]
        reviews = {(source, e["frame"]): e["id"] for e in batch["events"] for source in e["sources"]}
        self.sources[dataset] = dict(
            receipt=receipt, batch=batch, plan=plan, scorecard=digest(artifacts["summary"])
        )
        for row in rows:
            raw = (path / "traces" / (row["key"] + ".json.gz")).read_bytes()
            if sha256(raw).hexdigest() != row["trace_sha256"]:
                raise ValueError("changed trace during audit")
            run = unpack(raw, row["key"])
            score = self.add(run, dataset, receipt["plan"], plan["recovery_s"], reviews, raw)
            if row["score"] != {k: score[k] for k in row["score"]}:
                raise ValueError("execution audit changed a reference score")
        return plan, artifacts

    def study(self, plan):
        rows = []
        fingerprint = digest(plan)
        for run in bench_probe.trials(plan):
            score = self.add(run, "probe", fingerprint, plan["recovery_s"], {})
            rows.append(bench_probe.record(run, score))
        write(self.root / "probes.json", rows)
        return bench_probe.summarize(rows)

    def diagnostic(self, plan):
        run = bench_probe.expiry(plan)
        score, events = analyze(run, plan["recovery_s"], SWEEP)
        for event, row in zip(events, Index().add_run(run, "diagnostic")):
            event.update(window=row["window"])
        raw = gzip.compress(_encode(run), compresslevel=2, mtime=0)
        (self.root / "expiry.json.gz").write_bytes(raw)
        meta = _metadata(run, "diagnostic", digest(plan), plan["recovery_s"], sha256(raw).hexdigest())
        self.displays.append(_display(dict(**meta, **score), run, events))
        return _expiry_metrics(run, score)


def _expiry_metrics(run, score):
    return dict(
        requested_frame=score["requested_frame"],
        applied_frame=score["applied_frame"],
        swept_frame=score["swept_frame"],
        expired=score["expired"],
        busy=score["busy"],
        frames=score["frames"],
        distinct_poses=len({tuple(f["pose"]) for f in run["frames"]}),
    )


def _comparisons(edges, groups, decisions):
    """Count compressed edges against the reference test without pooling partitions."""
    target = ("reference", "test")
    if not any((g["dataset"], g["split"]) == target for g in groups):
        return []
    lengths = {r["window"]: r["length"] for r in decisions if (r["dataset"], r["split"]) == target}
    rows = {
        (g["dataset"], g["split"]): dict(
            dataset=g["dataset"], split=g["split"], exact=0, relative=0, near=0, single_frame=0
        )
        for g in groups
        if (g["dataset"], g["split"]) != target
    }
    for edge in edges:
        left, right = [(edge[side + "_dataset"], edge[side + "_split"]) for side in ("left", "right")]
        if target in (left, right):
            row = rows[right if left == target else left]
            row[edge["kind"]] += 1
            if edge["kind"] == "exact" and lengths[edge["left_window"]] == 1:
                row["single_frame"] += 1
    return list(rows.values())


def _files(root):
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("unexpected link in integrity report")
        if path.is_file() and path != root / "receipt.json":
            result[path.relative_to(root).as_posix()] = sha256(path.read_bytes()).hexdigest()
    return result


def _check(summary, reference):
    if reference and digest(read(reference)) != digest(summary):
        raise ValueError("integrity results differ from the locked reference")


def _reconcile(root, summary):
    """Check table joins against trace bytes even if a file receipt has been replaced."""
    episodes = read(root / "episodes.json")
    sources = read(root / "sources.json")
    decisions = pq.read_table(root / "decisions.parquet").to_pylist()
    scans = pq.read_table(root / "search_events.parquet").to_pylist()
    edges = pq.read_table(root / "matches.parquet").to_pylist()
    examples = pq.read_table(root / "examples.parquet").to_pylist()
    if (len(episodes), len(decisions), len(scans), len(examples)) != tuple(
        summary[k] for k in ("episodes", "calls", "intervals", "examples")
    ):
        raise ValueError("unexpected integrity table length")
    if digest(examples) != summary["example_digest"] or digest(edges) != summary["match_digest"]:
        raise ValueError("changed example or match records")
    if set(sources) not in ({"reference"}, {"reference", "comparison"}):
        raise ValueError("unexpected benchmark sources")
    reviews = {}
    for dataset, source in sources.items():
        receipt = source["receipt"]
        if (
            digest(source["plan"]) != receipt["plan"]
            or digest(source["batch"]) != receipt["artifacts"]["batch"]
        ):
            raise ValueError("changed source lineage")
        reviews[dataset] = {
            (k, e["frame"]): e["id"] for e in source["batch"]["events"] for k in e["sources"]
        }
    indexes = {d: [] for d in sources}
    index = Index()
    offset = 0
    expected_scans = []
    pilots = []
    for episode in episodes:
        dataset, key = episode["dataset"], episode["key"]
        if dataset != "probe" and dataset not in sources:
            raise ValueError("unknown episode source")
        source = sources["reference" if dataset == "probe" else dataset]
        plan = source["plan"]
        raw = (root / "traces" / dataset / (key + ".json.gz")).read_bytes()
        run = unpack(raw, key)
        score, events = analyze(run, plan["recovery_s"], SWEEP)
        meta = _metadata(
            run, dataset, source["receipt"]["plan"], plan["recovery_s"], sha256(raw).hexdigest()
        )
        if dict(**meta, **score) != episode:
            raise ValueError("episode disagrees with trace")
        rows, intervals = _records(index, run, episode, events, reviews.get(dataset, {}))
        if decisions[offset : offset + len(rows)] != rows:
            raise ValueError("decision disagrees with trace")
        offset += len(rows)
        expected_scans.extend(intervals)
        if dataset == "probe":
            pilots.append(bench_probe.record(run, score))
        else:
            seconds = plan["recovery_s"]
            indexes[dataset].append(
                dict(
                    key=key,
                    score=evaluate(run, seconds),
                    score_key=score_key(key, seconds),
                    trace_sha256=meta["trace_sha256"],
                )
            )
    for dataset, rows in indexes.items():
        receipt = sources[dataset]["receipt"]
        field = "benchmark" if dataset == "reference" else "comparison"
        if digest(rows) != receipt["index"] or receipt["artifacts"]["summary"] != summary[field]:
            raise ValueError("source scorecard or index mismatch")
    simulation_edges = [e for e in edges if "corpus" not in (e["left_dataset"], e["right_dataset"])]
    if index.matches()[0] != simulation_edges:
        raise ValueError("simulation matches disagree with observations")
    if scans != expected_scans or offset != len(decisions):
        raise ValueError("unmatched search or decision")
    if pilots and (
        pilots != read(root / "probes.json") or bench_probe.summarize(pilots) != summary["probe"]
    ):
        raise ValueError("pilot disagrees with trace")
    if summary["expiry"]:
        control = unpack((root / "expiry.json.gz").read_bytes())
        stats, _ = analyze(control, sources["reference"]["plan"]["recovery_s"], SWEEP)
        if _expiry_metrics(control, stats) != summary["expiry"]:
            raise ValueError("expiry control disagrees with trace")
    # Derive the published sensitivity from the original review queue.
    review_windows = {r["window"] for r in decisions if r["dataset"] == "reference" and r["review"]}
    first = {
        (e["key"], e["first_search"])
        for e in episodes
        if e["dataset"] == "reference"
        and e["split"] == "test"
        and e["failed"]
        and e["arm"] == "baseline"
    }
    published = sorted(
        {
            r["session"]
            for r in decisions
            if r["dataset"] == "reference"
            and (r["trace_key"], r["frame"]) in first
            and r["window"] in review_windows
        }
    )
    results = compare(episodes, decisions, published)
    results["comparisons"] = _comparisons(edges, summary["overlap"]["groups"], decisions)
    if any(summary[k] != v for k, v in results.items()):
        raise ValueError("changed test statistics")


def verify(directory, reference=None):
    """Check a saved bundle for changes and optionally compare its portable study results."""
    root = Path(directory)
    receipt = read(root / "receipt.json")
    if receipt["format"] != FORMAT or receipt["files"] != _files(root):
        raise ValueError("changed integrity evidence")
    summary = read(root / "summary.json")
    _check(summary, reference)
    _reconcile(root, summary)
    return dict(verified=True, episodes=summary["episodes"], files=len(receipt["files"]))


def build(directory, output, *, corpus=None, compare_run=None, probes=False, reference=None):
    """Keep optional training examples, comparison jobs and probes outside the test denominator."""
    for path in (directory, corpus, compare_run):
        if path and Path(output).resolve().is_relative_to(Path(path).resolve()):
            raise ValueError("choose an audit directory outside the source datasets")
    with publish(output) as root:
        evidence = _Evidence(root)
        plan, artifacts = evidence.source(directory, "reference")
        if compare_run:
            evidence.source(compare_run, "comparison")
        if probes and evidence.sources["reference"]["receipt"]["scope"] != "all":
            raise ValueError("the screen study requires all benchmark partitions")
        examples, corpus_id = _examples(evidence.index, corpus)
        declared = {r["corpus"] for r in evidence.episodes if r["corpus"]}
        if corpus_id and declared and corpus_id not in declared:
            raise ValueError("the supplied corpus does not match any declared checkpoint source")
        pilot = evidence.study(plan) if probes else None
        expiry = evidence.diagnostic(plan) if probes else None
        edges, overlap = evidence.index.matches()
        results = compare(
            evidence.episodes, evidence.decisions, artifacts["overlap"]["excluded_sessions"]
        )
        results["comparisons"] = _comparisons(edges, overlap["groups"], evidence.decisions)
        summary = dict(
            format=FORMAT,
            original_score=SCORE_REVISION,
            score=SCORE,
            sweep_rad=SWEEP,
            benchmark=digest(artifacts["summary"]),
            comparison=evidence.sources.get("comparison", {}).get("scorecard"),
            corpus=corpus_id,
            episodes=len(evidence.episodes),
            calls=len(evidence.decisions),
            examples=len(examples),
            example_digest=digest(examples),
            match_digest=digest(edges),
            intervals=len(evidence.scans),
            overlap=overlap,
            **results,
            probe=pilot,
            expiry=expiry,
        )
        _check(summary, reference)
        _tables(root, evidence.decisions, examples, evidence.scans, edges)
        write(root / "episodes.json", evidence.episodes)
        write(root / "sources.json", evidence.sources)
        write(
            root / "overlap.json",
            dict(
                **overlap,
                windows=results["windows"],
                matches=results["matches"],
                comparisons=results["comparisons"],
            ),
        )
        write(root / "summary.json", summary)
        payload = dict(
            **results,
            sweep_rad=SWEEP,
            episodes=evidence.displays,
            probes=pilot["results"] if pilot else [],
        )
        write_standalone(
            payload,
            Path(__file__).parent,
            None,
            root / "report.html",
            "bench_audit.html",
            "___BENCH_AUDIT_JSON___",
        )
        write(root / "receipt.json", dict(format=FORMAT, files=_files(root)))
    return dict(
        episodes=summary["episodes"],
        calls=summary["calls"],
        examples=len(examples),
        report=str(Path(output) / "report.html"),
    )
