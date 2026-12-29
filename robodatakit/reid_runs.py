"""Execute matched worlds in parallel and verify each saved decision by deterministic replay."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory

from . import reid_analysis, reid_engine, reid_plan
from .batch_store import _encode, digest
from .bench_audit import _files
from .mining_runs import publish, write
from .pair_plan import read
from .reid_plan import FORMAT


def trace_path(root, index):
    return root / "traces" / f"{index:05d}.json.gz"


def _pair(item, *, plan, frozen, folder, record):
    number, pair = item
    cameras = [reid_engine.Camera(*world) for world in pair]
    policies = dict(reid_plan.policies(plan, frozen))
    settings = list(reid_plan.settings(plan["design"]))
    episodes, comparisons = [], []
    for slot, setting in enumerate(settings):
        runs = [
            reid_engine.simulate(*world, setting, policies[setting["policy"]], camera=camera)
            for world, camera in zip(pair, cameras)
        ]
        first = 2 * (number * len(settings) + slot)
        comparisons.append(dict(first=first, **reid_engine.compare(*runs)))
        for index, run in enumerate(runs, first):
            path = trace_path(folder, index)
            encoded = _encode(run)
            if record:
                path.write_bytes(gzip.compress(encoded, compresslevel=2, mtime=0))
            elif gzip.decompress(path.read_bytes()) != encoded:
                raise ValueError(f"identity trajectory {index} differs on replay")
            episodes.append(dict(index=index, **reid_analysis.measure(run)))
    for camera in cameras:
        camera.capture.cache_clear()
    return episodes, comparisons


def execute(plan, frozen, folder, workers, record):
    episodes, comparisons = [], []
    task = partial(_pair, plan=plan, frozen=frozen, folder=folder, record=record)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for records, pairs in pool.map(task, enumerate(reid_plan.pairs(plan))):
            episodes.extend(records)
            comparisons.extend(pairs)
    report = reid_analysis.aggregate(episodes, plan["design"])
    for row in episodes:
        del row["reliability"]
    return episodes, comparisons, report


def portable(plan, episodes, comparisons, report):
    """Use discrete outcomes across platforms. Compare all numeric trace fields on local replay."""
    fields = (
        "arrivals",
        "clean",
        "wrong_stops",
        "wrong_s",
        "identity_switches",
        "accepted",
        "opportunities",
        "coverage",
        "precision",
        "rejected_correct",
        "recovered",
        "recovery_s",
        "eligible",
    )

    def results(panel):
        return {
            name: {arm: {k: s[k] for k in fields} for arm, s in group.items()}
            for name, group in panel["scores"].items()
        }

    return dict(
        format=FORMAT,
        protocol=digest(plan),
        episodes=len(episodes),
        comparisons=len(comparisons),
        symmetric_pairs=sum(row["symmetric"] for row in comparisons),
        scores=results(report),
        stress=results(report["stress"]),
        outcomes=digest([{k: v for k, v in r.items() if k != "angular_travel"} for r in episodes]),
        observation_checks=digest(comparisons),
    )


def _receipt(folder, n):
    names = {
        "plan.json",
        "frozen.json",
        "episodes.json",
        "comparisons.json",
        "report.json",
        "report.html",
        "summary.json",
    }
    names.update(trace_path(folder, i).relative_to(folder).as_posix() for i in range(n))
    actual = _files(folder)
    if names != actual.keys():
        raise ValueError("unexpected identity study file set")
    return dict(format=FORMAT, files=actual)


def _study(plan, root, workers, record):
    from .reid_report import render

    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("choose between one and eight workers")
    emit = write if record else _check
    frozen = reid_plan.freeze(plan)
    if record:
        (root / "traces").mkdir()
        write(root / "plan.json", plan)
    emit(root / "frozen.json", frozen)
    episodes, comparisons, report = execute(plan, frozen, root, workers, record)
    summary = portable(plan, episodes, comparisons, report)
    emit(root / "episodes.json", episodes)
    emit(root / "comparisons.json", comparisons)
    emit(root / "report.json", report)
    emit(root / "summary.json", summary)
    destination = root / "report.html"
    if record:
        render(root, episodes, report, destination)
    else:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.html"
            render(root, episodes, report, path)
            if path.read_bytes() != destination.read_bytes():
                raise ValueError("the identity report differs from the replay")
    emit(root / "receipt.json", _receipt(root, len(episodes)))
    return summary


def _check(path, expected):
    if path.is_symlink() or not path.is_file() or digest(read(path)) != digest(expected):
        raise ValueError(f"missing or changed identity record {path.name}")


def run(path, output, *, workers=1):
    plan = reid_plan.load(path)
    with publish(output) as root:
        return _study(plan, root, workers, True)


def verify(folder, *, workers=1, reference=None):
    root = Path(folder)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("expected a local identity study")
    _check(root / "receipt.json", dict(format=FORMAT, files=_files(root)))
    summary = _study(read(root / "plan.json"), root, workers, False)
    if reference is not None:
        _check(Path(reference), summary)
    return summary
