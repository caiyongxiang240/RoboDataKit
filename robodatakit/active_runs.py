"""Fit on released development pairs, freeze selection, then evaluate unseen source sessions."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from . import active_analysis, active_evidence, active_memory, active_plan, active_report
from .active_evidence import Trial
from .active_policy import ARMS
from .batch_store import digest
from .bench_audit import _files
from .mining_runs import publish, write
from .pair_plan import read
from .search_ledger import check
from .search_proposals import grid


def _develop(root, panel, models, evaluate, record):
    timers = grid()
    tasks = [
        Trial(root / "traces", slot * len(panel) + i, case, seed, arm, "fixed", "zero", 0, models)
        for slot, arm in enumerate(["History", *timers])
        for i, (case, seed) in enumerate(panel)
    ]
    rows = evaluate(tasks)
    n = len(panel)
    controls = tasks[:n]
    selection = active_analysis.select(
        rows[:n], [(timer, rows[i * n : (i + 1) * n]) for i, timer in enumerate(timers, 1)]
    )
    winners = {
        role: dict(zip(("wait_calls", "scan_calls", "pause_calls"), selection[role]["timer"]))
        for role in ("legacy", "revised")
    }
    model = active_memory.fit(active_evidence.examples(controls))
    path = root / "timings.json"
    if record:
        write(path, active_evidence.profile(controls, model, winners))
    samples = read(path)
    calls = sum(
        f["decision"] is not None
        for run in active_evidence.training_runs(controls)
        for f in run["frames"]
    )
    return rows, dict(
        model=model,
        selection=selection,
        timers=winners,
        timings=digest(samples),
        profile=active_evidence.delays(samples, calls),
        calls=calls,
    )


def _schedule(folder, start, panel, models, frozen):
    subset = active_plan.diagnostic(panel)
    tasks = []
    for controller, delay in active_plan.CONDITIONS:
        main = (controller, delay) == ("fixed", "zero")
        for arm in ARMS:
            ms = active_plan.latency(delay, frozen["profile"], arm)
            for case, seed in panel if main else subset:
                tasks.append(
                    Trial(
                        folder,
                        start + len(tasks),
                        case,
                        seed,
                        arm,
                        controller,
                        delay,
                        ms,
                        models,
                        frozen["model"],
                        frozen["timers"],
                        main and (case, seed) in subset,
                    )
                )
    return tasks


def _study(root, plan, mode, workers):
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("choose between one and eight workers")
    development, validation = active_plan.panels(plan)
    models = plan["benchmark"]["policies"]
    record = mode == "record"
    emit = write if record else check
    if record:
        (root / "traces").mkdir()
        write(root / "plan.json", plan)
    with ProcessPoolExecutor(max_workers=workers) as pool:

        def evaluate(tasks):
            return list(pool.map(partial(active_evidence.evaluate, mode=mode), tasks))

        dev, frozen = _develop(root, development, models, evaluate, record)
        frozen["protocol"] = digest(plan)
        emit(root / "frozen.json", frozen)
        tasks = _schedule(root / "traces", len(dev), validation, models, frozen)
        rows = evaluate(tasks)
    emit(root / "pairs.json", dict(development=dev, validation=rows))
    report = active_report.aggregate(frozen, rows)
    summary = active_report.portable(report, len(dev), rows)
    emit(root / "report.json", report)
    emit(root / "summary.json", summary)
    if record:
        active_report.render(report, tasks, rows, root / "report.html")
    else:
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.html"
            active_report.render(report, tasks, rows, path)
            if path.read_bytes() != (root / "report.html").read_bytes():
                raise ValueError("the active report differs from the recorded evidence")
    return summary


def _receipt(root, count):
    files = _files(root)
    expected = {
        "plan.json",
        "timings.json",
        "frozen.json",
        "pairs.json",
        "report.json",
        "summary.json",
        "report.html",
    }
    expected.update(
        f"traces/{i:05d}-{f}.json.gz" for i in range(count // 2) for f in ("return", "departure")
    )
    if files.keys() != expected:
        raise ValueError("unexpected active study file set")
    return dict(format=active_plan.FORMAT, files=files)


def run(path, output, *, workers=1):
    plan = active_plan.load(path)
    with publish(output) as root:
        summary = _study(root, plan, "record", workers)
        write(root / "receipt.json", _receipt(root, summary["episodes"]))
    return summary


def verify(folder, *, workers=1, replay=False, reference=None):
    root = Path(folder)
    receipt = root / "receipt.json"
    if root.is_symlink() or not root.is_dir():
        raise ValueError("expected an active study directory")
    check(receipt, dict(format=active_plan.FORMAT, files=_files(root)))
    summary = _study(root, read(root / "plan.json"), "replay" if replay else "verify", workers)
    check(receipt, _receipt(root, summary["episodes"]))
    if reference is not None:
        check(Path(reference), summary)
    return summary
