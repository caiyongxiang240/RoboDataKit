"""Run controlled sensor experiments and verify every observation with deterministic replay."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory

from . import fidelity_analysis, fidelity_camera, fidelity_plan, reid_engine
from .batch_store import _encode
from .bench_audit import _files
from .mining_runs import publish, write
from .pair_plan import read
from .reid_runs import _check, trace_path


def _pair(item, *, plan, folder, record):
    number, (panel, worlds) = item
    policy = fidelity_plan.policy(plan)
    models = fidelity_plan.models(plan)
    settings = fidelity_plan.settings(plan)
    conditions = list(fidelity_plan.conditions(plan, worlds[0][0]))
    index = number * len(conditions) * len(settings) * 2
    episodes, checks = [], []
    for sensor, repeat, seed in conditions:
        angles = fidelity_camera.angles(models, sensor, seed)
        optics = [fidelity_camera.Optics(*world, angles) for world in worlds]
        for base in settings:
            setting = dict(base, sensor=sensor, repeat=repeat, seed=seed)
            runs = [
                fidelity_camera.simulate(
                    fidelity_camera.Camera(o, models, sensor, seed), setting, policy
                )
                for o in optics
            ]
            checks.append(dict(first=index, **reid_engine.compare(*runs)))
            for run in runs:
                path = trace_path(folder, index)
                data = _encode(run)
                if record:
                    path.write_bytes(gzip.compress(data, compresslevel=2, mtime=0))
                elif gzip.decompress(path.read_bytes()) != data:
                    raise ValueError(f"sensor trajectory {index} differs on replay")
                episodes.append(fidelity_analysis.measure(run, index, panel))
                index += 1
        for o in optics:
            o.expose.cache_clear()
    return episodes, checks


def execute(plan, folder, workers, record):
    rows, checks = [], []
    task = partial(_pair, plan=plan, folder=folder, record=record)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for episodes, comparisons in pool.map(task, enumerate(fidelity_plan.pairs(plan))):
            rows.extend(episodes)
            checks.extend(comparisons)
    panels = fidelity_analysis.aggregate(plan, rows)
    return rows, checks, panels


def _study(plan, root, workers, record):
    from .fidelity_report import render

    fidelity_plan.validate(plan)
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("choose between one and eight workers")
    emit = write if record else _check
    if record:
        (root / "traces").mkdir()
    emit(root / "plan.json", plan)
    rows, checks, panels = execute(plan, root, workers, record)
    summary = fidelity_analysis.summary(plan, rows, checks, panels)
    emit(root / "episodes.json", rows)
    emit(root / "comparisons.json", checks)
    emit(root / "report.json", dict(panels=panels, episodes=len(rows)))
    emit(root / "summary.json", summary)
    with TemporaryDirectory() as tmp:
        dest = root / "report.html"
        path = dest if record else Path(tmp) / "report.html"
        render(root, plan, rows, panels, path)
        if not record and path.read_bytes() != dest.read_bytes():
            raise ValueError("sensor report differs from replay")
    names = {
        "plan.json",
        "episodes.json",
        "comparisons.json",
        "report.json",
        "report.html",
        "summary.json",
    }
    names.update(trace_path(root, i).relative_to(root).as_posix() for i in range(len(rows)))
    files = _files(root)
    if files.keys() != names:
        raise ValueError("unexpected sensor study files")
    emit(root / "receipt.json", dict(format=fidelity_plan.FORMAT, files=files))
    return summary


def run(path, profiles, output, *, workers=1):
    plan = fidelity_plan.load(path, profiles)
    with publish(output) as root:
        return _study(plan, root, workers, True)


def verify(folder, *, workers=1, reference=None):
    root = Path(folder)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("expected a local sensor study")
    _check(root / "receipt.json", dict(format=fidelity_plan.FORMAT, files=_files(root)))
    summary = _study(read(root / "plan.json"), root, workers, False)
    if reference is not None:
        _check(Path(reference), summary)
    return summary
