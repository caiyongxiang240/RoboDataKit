"""Run matched development searches and validate their frozen finalists as one batch."""

from __future__ import annotations

from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from . import pair_plan, search_ledger as ledger, search_plan as plan
from . import search_proposals as proposals
from .batch_store import digest
from .bench_plan import _fields
from .pair_plan import read, separate
from .reports import write_standalone
from .search_policy import CONTROLS, rank, score
from .search_traces import Evidence


def schedule(config):
    yield "grid", None
    for method in ("random", "adaptive"):
        for seed in config["seeds"]:
            yield method, seed


def _cost(receipts):
    fresh = [r for r in receipts if not r["hit"]]
    return dict(
        computed=len(fresh),
        hits=len(receipts) - len(fresh),
        simulation_seconds=sum(r["seconds"] for r in fresh),
    )


def batch(evidence, panel, entries, stage):
    """Evaluate every registered entry before making a selection or releasing any score."""
    results, records, receipts = [], [], []
    baseline = None
    for name, candidate in entries:
        rows, jobs = evidence.panel(candidate, panel, owner=f"{stage}/{name}")
        if baseline is None:
            if candidate != "History":
                raise ValueError("History must be the first control")
            baseline = rows
        results.append(dict(name=name, candidate=candidate, score=score(rows, baseline)))
        records.append(rows)
        receipts.extend(jobs)
    best = min(results, key=lambda r: rank(r["score"]))
    return (
        dict(
            results=results,
            selected=best["name"],
            logical=len(entries) * len(panel) * 2,
            **_cost(receipts),
        ),
        records,
        receipts,
    )


def _interpret(reply, previous):
    if reply["response"] is None:
        return {}, "failed", "No model response"
    try:
        proposal = proposals.parse(reply["response"])
    except (ValueError, RecursionError, OverflowError):
        return {}, "invalid", "Invalid proposal"
    if proposal["candidate"] in [t["candidate"] for t in previous]:
        return proposal, "duplicate", "Already proposed in this run"
    return proposal, None, ""


def _trial(journal, evidence, panel, baseline, run, slot, reply, owner):
    prior = journal.peek("result", owner)
    info, status, reason = _interpret(reply, run["trials"])
    stats, rows, jobs = None, [], []
    start = perf_counter()
    if status is None:
        failed = prior is not None and prior["trial"]["status"] == "failed"
        if not failed:
            try:
                rows, jobs = evidence.panel(info["candidate"], panel, owner=owner)
            except RuntimeError:
                if prior is not None:
                    raise
                failed = True
        if failed:
            jobs = evidence.account(owner, candidate=info["candidate"], panel=panel)
            status, reason = "failed", "Incomplete simulation"
        else:
            stats = score(rows, baseline)
            status = "eligible" if stats["eligible"] else "rejected"
            reason = ", ".join(stats["reasons"])
    best = run["trials"][-1]["best_rate"] if run["trials"] else score(baseline, baseline)["rate"]
    if status == "eligible":
        best = max(best, stats["rate"])
    elapsed = perf_counter() - start + reply["seconds"]
    # Preserve the original cost on inspection, including work published before a restart.
    cost = _cost(jobs)
    minimum = cost["simulation_seconds"] + reply["seconds"]
    seconds = prior["trial"]["seconds"] if prior else max(elapsed, minimum)
    if type(seconds) not in (int, float) or not isfinite(seconds) or seconds < minimum:
        raise ValueError("invalid elapsed time for published work")
    trial = dict(
        slot=slot,
        candidate=info.get("candidate"),
        hypothesis=info.get("hypothesis", ""),
        prediction=info.get("prediction", ""),
        status=status,
        reason=reason,
        score=stats,
        best_rate=best,
        logical=len(panel) * 2,
        **cost,
        tokens=reply["tokens"],
        seconds=seconds,
    )
    journal.append(
        "result",
        owner,
        dict(trial=trial, config=digest(trial["candidate"]), records=rows, receipts=jobs),
    )
    run["trials"].append(trial)
    return jobs


def _summarize(run):
    trials = run["trials"]
    feasible = [t for t in trials if t["status"] == "eligible"]
    winner = min(feasible, key=lambda t: rank(t["score"])) if feasible else None
    run.update(
        finalist=winner["candidate"] if winner else "History",
        first_feasible=feasible[0]["slot"] if feasible else None,
        unique=len({digest(t["candidate"]) for t in trials if t["candidate"]}),
        outcomes={
            s: sum(t["status"] == s for t in trials)
            for s in ("eligible", "rejected", "invalid", "duplicate", "failed")
        },
        **{key: sum(t[key] for t in trials) for key in ("logical", "computed", "hits")},
    )


def _reconcile(receipts):
    """Each cache hit refers to a job already charged in this study."""
    owners = {}
    for receipt in receipts:
        key, owner = receipt["key"], receipt["owner"]
        if receipt["hit"]:
            if owners.get(key) != owner:
                raise ValueError("unaccounted cached search job")
        elif key in owners:
            raise ValueError("duplicate charge for a search job")
        else:
            owners[key] = owner


def _controls(journal, evidence, panel):
    evidence.readonly = journal.readonly or journal.peek("controls", "shared") is not None
    result, rows, receipts = batch(evidence, panel, [(c, c) for c in CONTROLS], "development")
    journal.append("controls", "shared", dict(result=result, records=rows, receipts=receipts))
    return result, rows[0], receipts


def _develop(root, study, evidence, *, readonly, exchange=None, wait=0, maximum=None):
    config = study["plan"]["config"]
    source = study["source"]
    cases = pair_plan.public(config["design"])["cases"]
    panel = plan.panel(cases, "development")
    journal = ledger.Journal(root, study, readonly=readonly)
    controls, baseline, receipts = _controls(journal, evidence, panel)
    rounds = []
    if exchange is not None and not readonly:
        ledger.bind_exchange(Path(exchange), journal.parent)
    runs, remaining, completed = [], maximum, 0
    for method, seed in schedule(config):
        name = method if seed is None else f"{method}/{seed}"
        run = dict(name=name, method=method, seed=seed, trials=[])
        for slot in range(1, config["slots"] + 1):
            owner = f"{name}/{slot}"
            if remaining == 0 and journal.index == journal.length:
                return dict(status="paused", completed=completed), receipts
            journal.append("reserve", owner, dict(episodes=len(panel) * 2))
            if method == "adaptive":
                query = proposals.request(
                    seed, slot, config["slots"], controls["results"], run["trials"]
                )
                reply = ledger.propose(journal, owner, source, query, exchange=exchange, wait=wait)
                if reply is None:
                    return dict(status="waiting", completed=completed, reserved=owner), receipts
                rounds.append(dict(seed=seed, slot=slot, **reply))
            else:
                reply = dict(response=proposals.fixed(method, seed, slot), seconds=0, tokens=None)
                journal.append("fixed", owner, reply)
            prior = journal.peek("result", owner)
            evidence.readonly = readonly or prior is not None
            if prior is None and remaining is not None:
                remaining -= 1
            receipts.extend(_trial(journal, evidence, panel, baseline, run, slot, reply, owner))
            completed += 1
        _summarize(run)
        runs.append(run)
    journal.finish()
    _reconcile(receipts)
    entries = [(c, c) for c in CONTROLS] + [(r["name"], r["finalist"]) for r in runs]
    frozen = dict(ledger=journal.parent, entries=entries)
    persist = ledger.check if readonly else ledger.create
    tape = dict(
        format=ledger.TRANSCRIPT,
        model=source["model"],
        protocol=study["plan"]["protocol"],
        rounds=rounds,
    )
    persist(root / "transcript.json", tape)
    persist(root / "finalists.json", frozen)
    study_name = f"{source['mode'].capitalize()} · {source['model']}"
    return dict(
        status="frozen",
        completed=completed,
        protocol=study["plan"]["protocol"],
        slots=config["slots"],
        episodes_per_slot=len(panel) * 2,
        proposer=study_name,
        proposals=digest(
            dict(tape, rounds=[{k: v for k, v in r.items() if k != "seconds"} for r in rounds])
        ),
        controls=controls["results"],
        control_cost={k: controls[k] for k in ("logical", "computed", "hits")},
        runs=runs,
        validation=None,
        frozen=digest(frozen),
    ), receipts


def summary(report):
    """Exclude machine timings, trace bytes and the evaluator's random commitment."""
    runs = []
    for r in report["runs"]:
        trials = [
            {k: v for k, v in t.items() if k not in ("seconds", "simulation_seconds")}
            for t in r["trials"]
        ]
        runs.append(dict(r, trials=digest(trials), best_rate=trials[-1]["best_rate"]))
    validation = report["validation"]
    if validation:
        validation = {k: v for k, v in validation.items() if k != "simulation_seconds"}
    return dict(
        format="robodatakit.search.summary/1",
        protocol=report["protocol"],
        proposals=report["proposals"],
        slots=report["slots"],
        controls=report["controls"],
        control_cost=report["control_cost"],
        **{k: sum(r[k] for r in runs) for k in ("logical", "computed", "hits")},
        runs=runs,
        validation=validation,
    )


def _publish(root, report):
    with TemporaryDirectory(dir=root) as folder:
        out = Path(folder)
        write_standalone(
            report,
            Path(__file__).parent,
            out / "report.json",
            out / "report.html",
            "search.html",
            "___SEARCH_JSON___",
        )
        ledger.create(out / "summary.json", summary(report))
        for name in ("report.json", "report.html", "summary.json"):
            (out / name).replace(root / name)


def run(
    folder,
    output,
    *,
    recording=None,
    exchange=None,
    port=None,
    model=None,
    timeout=60,
    wait=0,
    maximum=None,
):
    root = Path(output)
    for path in (folder, recording, exchange):
        if path is not None:
            separate(root, path)
    if exchange is not None:
        separate(folder, exchange)
        if Path(exchange).is_symlink():
            raise ValueError("unexpected link in proposal directory")
    if maximum is not None and (type(maximum) is not int or maximum < 1):
        raise ValueError("expected a positive slot limit")
    if not 0 <= wait <= 3600:
        raise ValueError("expected a wait between zero and 3600 seconds")
    record = plan.load(folder)
    source = ledger.source(
        record["config"], recording=recording, exchange=exchange, port=port, model=model, timeout=timeout
    )
    study = dict(plan=record, runtime=plan.runtime(), source=source)
    with ledger.exclusive(root):
        ledger.create(root / "study.json", study)
        if (root / "validation.json").exists():
            raise ValueError("validation is closed for this study")
        frozen = (root / "finalists.json").exists()
        evidence = Evidence(root / "traces", record["benchmark"]["policies"], readonly=frozen)
        report, _ = _develop(
            root, study, evidence, readonly=frozen, exchange=exchange, wait=wait, maximum=maximum
        )
        if report["status"] != "frozen":
            return report
        _publish(root, report)
        return dict(status="frozen", completed=report["completed"], finalists=report["frozen"])


def inspect(root, *, replay=False, validate=False):
    """Rebuild the exact development schedule without accessing a proposal service."""
    study = read(root / "study.json")
    _fields(study, ("plan", "runtime", "source"))
    record = plan.check(study["plan"])
    if study["runtime"] != plan.runtime():
        raise ValueError("search implementation changed")
    evidence = Evidence(root / "traces", record["benchmark"]["policies"], replay=replay, readonly=True)
    report, receipts = _develop(root, study, evidence, readonly=True)
    path = root / "validation.json"
    if validate or path.exists():
        evidence.readonly = path.exists() or not validate
        cases = pair_plan.public(record["config"]["design"])["cases"]
        panel = plan.panel(cases, "validation")
        entries = [(c, c) for c in CONTROLS] + [(r["name"], r["finalist"]) for r in report["runs"]]
        results, rows, jobs = batch(evidence, panel, entries, "validation")
        _reconcile(receipts + jobs)
        decision = dict(frozen=report["frozen"], results=results, records=rows, receipts=jobs)
        (ledger.create if validate else ledger.check)(path, decision)
        report.update(status="selected", validation=results, selection=digest(decision))
        receipts.extend(jobs)
    return record, report, evidence, receipts


def validate(folder):
    root = Path(folder)
    with ledger.exclusive(root):
        _, report, _, _ = inspect(root, validate=True)
        _publish(root, report)
        return dict(selected=report["validation"]["selected"], selection=report["selection"])


def verify(folder, *, reference=None, replay=False):
    root = Path(folder)
    with ledger.exclusive(root):
        _, report, _, _ = inspect(root, replay=replay)
        result = summary(report)
        ledger.check(root / "report.json", report)
        ledger.check(root / "summary.json", result)
        if reference:
            ledger.check(Path(reference), result)
        return dict(
            status=report["status"],
            completed=report["completed"],
            logical=result["logical"],
            computed=result["computed"],
            hits=result["hits"],
            summary=digest(result),
            selection=report.get("selection"),
        )
