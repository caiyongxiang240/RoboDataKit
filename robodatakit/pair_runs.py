"""Record matched runs, reconstruct their evidence and check a portable scorecard."""

from __future__ import annotations

from functools import partial
import gzip
import json
from pathlib import Path

import pyarrow.parquet as pq

from . import bench_audit, pair_depth, pair_plan
from .batch_store import SHA, _encode, digest
from .bench_engine import execute, unpack
from .bench_overlap import Index
from .bench_plan import ARMS, _fields, _models, load_plan
from .mining_runs import publish, write
from .pair_analysis import coverage, measure, overlap, summarize
from .pair_pilot import pilot
from .pair_plan import read, separate
from .pair_report import Viewer
from .pair_world import job_for, simulate

FORMAT = "robodatakit.paired.observability/1"
RESEARCH = ("development", "validation")


def historical(audit):
    """Retain only the keys needed to screen decisions against the audited histories."""
    audit = Path(audit)
    bench_audit.verify(audit)
    previous = read(audit / "summary.json")
    columns = ["dataset", "split", "instruction", "window", "relative"]
    rows = []
    for table in ("decisions", "examples"):
        rows.extend(pq.read_table(audit / (table + ".parquet"), columns=columns).to_pylist())
    return dict(source=digest(previous), corpus=previous["corpus"], pilot=pilot(audit), windows=rows)


def _save(path, obj):
    path.write_bytes(gzip.compress(_encode(obj), compresslevel=2, mtime=0))


def _trace(path, job, generate, mode, revisions):
    if mode == "record":
        run = generate()
        if run["key"] != digest(job):
            raise ValueError("unexpected simulation job")
        _save(path, run)
        return run
    run = unpack(path.read_bytes())
    # A portable inspection can read an older runtime. A replay binds the current code as well.
    for field in ("simulator", "renderer"):
        if field in job and mode == "verify":
            value = run["job"][field]
            if not isinstance(value, str) or not SHA.fullmatch(value):
                raise ValueError("invalid simulation revision")
            if revisions.setdefault(field, value) != value:
                raise ValueError("mixed simulation revisions")
            job[field] = value
    if run["key"] != digest(job):
        raise ValueError("trace does not match its assigned job")
    if mode == "replay" and digest(run) != digest(generate()):
        raise ValueError("paired replay differs from the archived trace")
    return run


def study(root, config, cases, history, mode, viewer=None):
    """Generate or read exactly the planned jobs, retaining one matched pair at a time."""
    selection = config["selection"]
    model = selection["policy"]
    design = config["design"]
    if not cases or any(c["split"] != config["split"] for c in cases):
        raise ValueError("expected a nonempty study in a single partition")
    traces = root / "traces"
    if mode == "record":
        traces.mkdir()
    revisions = {}
    calls, records = [], []
    for case in cases:
        runs = []
        for future in ("return", "departure"):
            trace = _trace(
                traces / f"{case['id']}-{future}.json.gz",
                job_for(case, future, model),
                partial(simulate, case, future, model),
                mode,
                revisions,
            )
            calls.extend(Index().add_run(trace, "paired"))
            runs.append(trace)
        row = measure(case, *runs)
        records.append(row)
        if viewer:
            viewer.add(row, *runs)
    depth = []
    if config["depth"]:
        depth = pair_depth.summarize(
            _trace(traces / f"depth-{job['mask']}.json.gz", job, partial(execute, job), mode, revisions)
            for job in pair_depth.jobs(model)
        )
    if len(list(traces.iterdir())) != len(cases) * 2 + len(depth):
        raise ValueError("unexpected traces in paired study")
    support = coverage(design, cases, records)
    summary = dict(
        format=FORMAT,
        design=digest(design),
        split=config["split"],
        selection=digest(selection),
        **summarize(records),
        coverage={k: v for k, v in support.items() if k != "cells"},
        coverage_digest=digest(support),
        calls_audited=len(calls),
        # The file receipt pins the exact historical keys for this renderer. Other runtimes
        # compare the verified source, population and measured overlap on their own pixels.
        history=history["source"] if history else None,
        history_records=len(history["windows"]) if history else 0,
        pilot=history["pilot"] if history else None,
        overlap=overlap(calls, history["windows"]) if history else [],
        depth=depth,
    )
    return dict(pairs=records, coverage=support, summary=summary), calls


def _commitment(folder, design):
    path = Path(folder) / "commitment.json"
    if not path.exists():
        return None
    receipt = read(path)
    _fields(receipt, ("design", "commitment"))
    if (
        receipt["design"] != digest(design)
        or not isinstance(receipt["commitment"], str)
        or not SHA.fullmatch(receipt["commitment"])
    ):
        raise ValueError("invalid public commitment")
    return receipt["commitment"]


def _cases(config):
    _fields(config, ("design", "selection", "split", "depth", "commitment"))
    pin = config["commitment"]
    if pin is not None and (not isinstance(pin, str) or not SHA.fullmatch(pin)):
        raise ValueError("invalid study commitment")
    s = config["selection"]
    _fields(s, ("arm", "policy", "name"))
    _models(dict(name=s["name"], models=[s["policy"]]))
    if s["arm"] not in ARMS or config["split"] not in RESEARCH or type(config["depth"]) is not bool:
        raise ValueError("invalid research selection")
    if config["depth"] and config["split"] != "development":
        raise ValueError("the depth panel belongs to development")
    public = pair_plan.public(config["design"])
    return [c for c in public["cases"] if c["split"] == config["split"]]


def _write_results(root, outputs):
    for name, obj in outputs.items():
        write(root / (name + ".json"), obj)
    write(root / "receipt.json", dict(format=FORMAT, files=bench_audit._files(root)))


def run(
    folder, benchmark, output, *, split="development", arm="baseline", seed=29, depth=False, audit=None
):
    for src in (folder, benchmark, audit):
        if src is not None:
            separate(src, output)
    design = pair_plan.load(folder)["design"]
    catalog = load_plan(benchmark, all_seeds=True)["policies"]
    if arm not in ARMS or type(seed) is not int:
        raise ValueError("invalid policy arm or training seed")
    models = catalog[arm]
    policy = next((m for m in models["models"] if m["seed"] == seed), None)
    if policy is None:
        raise ValueError("absent training seed")
    selection = dict(arm=arm, name=models["name"], policy=policy)
    config = dict(
        design=design,
        selection=selection,
        split=split,
        depth=depth,
        commitment=_commitment(folder, design),
    )
    cases = _cases(config)
    with publish(output) as root:
        history = historical(audit) if audit else None
        if history:
            _save(root / "history.json.gz", history)
        viewer = Viewer()
        results, _ = study(root, config, cases, history, "record", viewer)
        viewer.write(root / "report.html", selection, results["coverage"], results["summary"]["depth"])
        _write_results(root, dict(config=config, **results))
    score = results["summary"]
    return dict(
        split=split,
        pairs=len(cases),
        visible=score["visible"],
        censored=score["censored"],
        report=str(Path(output) / "report.html"),
    )


def inspect(directory, *, replay=False, reference=None, audit=None):
    root = Path(directory)
    receipt = read(root / "receipt.json")
    if (
        receipt != dict(format=FORMAT, files=bench_audit._files(root))
        or "report.html" not in receipt["files"]
    ):
        raise ValueError("changed paired evidence")
    config = read(root / "config.json")
    cases = _cases(config)
    path = root / "history.json.gz"
    history = json.loads(gzip.decompress(path.read_bytes())) if path.exists() else None
    if audit and digest(historical(audit)) != digest(history):
        raise ValueError("historical evidence differs from the supplied audit")
    results, calls = study(root, config, cases, history, "replay" if replay else "verify")
    for name, data in results.items():
        if digest(read(root / (name + ".json"))) != digest(data):
            raise ValueError(f"mismatch with recorded observations in {name}.json")
    if reference:
        expected, actual = read(reference), results["summary"]
        if not isinstance(expected, dict):
            raise ValueError("expected an observability scorecard")
        changed = sorted(
            key
            for key in expected.keys() | actual.keys()
            if key not in expected or key not in actual or digest(expected[key]) != digest(actual[key])
        )
        if changed:
            raise ValueError(
                "results differ from the locked observability reference in " + ", ".join(changed)
            )
    return config, calls, history, results["summary"]


def verify(directory, *, replay=False, reference=None, audit=None):
    _, _, _, summary = inspect(directory, replay=replay, reference=reference, audit=audit)
    return dict(
        verified=True,
        pairs=summary["observed"],
        replayed=replay,
        depth_trials=len(summary["depth"]),
        historical=bool(summary["history"]),
    )
