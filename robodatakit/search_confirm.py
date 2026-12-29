"""Confirm the frozen comparison once and release only audited aggregate scores."""

from __future__ import annotations

from itertools import chain
import os
from pathlib import Path

from . import search_ledger as ledger, search_plan as plan
from .batch_store import SHA, digest
from .mining_runs import publish, write
from .pair_analysis import overlap
from .pair_confirm import HISTORY
from .pair_plan import open_reservation, read, separate
from .pair_runs import historical
from .search_runs import batch, inspect
from .search_traces import Evidence

_PUBLIC = (
    "groups",
    "pairs",
    "clean",
    "verified",
    "timely",
    "visible",
    "rate",
    "delta",
    "wrong_ticks",
    "wrong_seconds",
    "latency_s",
    "transitions",
    "eligible",
    "reasons",
)


def _calls(evidence, receipts, splits):
    """Count a decision once per physical trace, including panels shared by several methods."""
    jobs = {r["key"]: r for r in receipts}
    calls = list(evidence.calls(jobs.values()))
    if {r["split"] for r in calls} != splits:
        raise ValueError("incomplete or unexpected decision partitions")
    return calls


def _release(selected, results, calls, search, history):
    matches = overlap(calls, chain(search, history))
    counts = dict(
        selected=selected,
        calls_audited=len(calls),
        search_calls=len(search),
        history_records=len(history),
        overlap=matches,
    )
    if any(row["informative_full"] for row in matches):
        return dict(counts, eligible=False, reason="repeated informative decision window")
    return dict(
        counts,
        eligible=True,
        results=[dict(name=row["name"], score={k: row["score"][k] for k in _PUBLIC}) for row in results],
    )


def _validate(root, commitment, selection, audit):
    """Reconstruct both public partitions and the registered order before opening any test case."""
    record, report, evidence, receipts = inspect(root, replay=True)
    if (
        plan.pin(record) != commitment
        or report["status"] != "selected"
        or report["selection"] != selection
    ):
        raise ValueError("expected the pinned search commitment and completed validation selection")
    ledger.check(root / "report.json", report)
    frozen = read(root / "finalists.json")
    validation = report["validation"]
    entries = [[r["name"], r["candidate"]] for r in validation["results"]]
    if digest(frozen) != report["frozen"] or frozen["entries"] != entries:
        raise ValueError("validation must cover every frozen entry in order")

    history = historical(audit)
    models = record["benchmark"]["policies"]
    if (
        history["source"] != HISTORY
        or not history["windows"]
        or any(
            model["corpus"] != history["corpus"] for arm in models.values() for model in arm["models"]
        )
    ):
        raise ValueError("expected the original v3.1 audit and matching training corpus")
    calls = _calls(evidence, receipts, {"development", "validation"})
    return record, validation["selected"], entries, calls, history["windows"]


def confirm(folder, vault, *, commitment, selection, audit):
    """Replay public evidence and evaluate the predeclared comparison in a private directory."""
    root, vault = Path(folder), Path(vault)
    if not audit or any(not isinstance(k, str) or not SHA.fullmatch(k) for k in (commitment, selection)):
        raise ValueError("supply both pinned digests and the evaluator's v3.1 audit")
    separate(root, vault)
    separate(audit, vault)
    separate(root, audit)
    if vault.is_symlink() or not vault.is_dir() or (os.name == "posix" and vault.stat().st_mode & 0o077):
        raise ValueError("only the evaluator may access the reservation directory")
    lock, result = vault / "selection.json", vault / "result"
    if any(path.is_symlink() or path.exists() for path in (lock, result)):
        raise ValueError("this reservation has already been used")

    with ledger.exclusive(root):
        record, selected, entries, search, history = _validate(root, commitment, selection, audit)
        cases = open_reservation(vault, record["config"]["design"], record["reservation"])
        # Exclusive creation consumes the reservation even if a worker later fails.
        write(lock, dict(commitment=commitment, selection=selection, selected=selected, history=HISTORY))
        with publish(result) as private:
            private.chmod(0o700)
            evidence = Evidence(private / "traces", record["benchmark"]["policies"])
            scores, rows, receipts = batch(evidence, plan.panel(cases, "test"), entries, "test")
            calls = _calls(evidence, receipts, {"test"})
            # Validation fixes the choice. Test outcomes cannot select a different policy.
            scores["selected"] = selected
            release = _release(selected, scores["results"], calls, search, history)
            write(
                private / "report.json",
                dict(scores=scores, records=rows, receipts=receipts, release=release),
            )
    return release
