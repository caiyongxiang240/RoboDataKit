"""Freeze one candidate for a separately administered family of crossing paths."""

import os
from pathlib import Path

from .batch_store import SHA, digest
from .mining_runs import publish, write
from .pair_analysis import overlap
from .pair_plan import open_reservation, separate
from .pair_runs import _write_results, historical, inspect, study

# Pin the portable v3.1 audit and compare raw windows to the evaluator's own verified archive.
HISTORY = "61888b0d8623604eb234e1da4d9a9c0e0a4671ea1bf6acbac3ea73b4e6ac37be"


def _trusted_windows(model, history, validation, audit):
    if "corpus" in model and (not history or model["corpus"] != history["corpus"]):
        raise ValueError(
            "learned policies require the v3.1 decision and training history on development"
        )
    if not audit:
        if history or validation:
            raise ValueError("supply the evaluator's original v3.1 audit for confirmation")
        return []
    trusted = historical(audit)
    if trusted["source"] != HISTORY or any(
        h is not None and digest(h) != digest(trusted) for h in (history, validation)
    ):
        raise ValueError("historical evidence differs from the evaluator's audit")
    return trusted["windows"]


def _release(score, matches):
    """Withhold performance if any informative full window recurs across partitions."""
    if any(group["informative_full"] for group in matches):
        return dict(eligible=False, reason="repeated informative decision window")
    keys = ("observed", "visible", "censored", "calls", "changed", "arrivals", "searches")
    return dict(eligible=True, **{k: score[k] for k in keys})


def confirm(vault, commitment, development, validation, *, audit=None):
    """Only the evaluator runs this operation. Keep all detailed results inside the vault."""
    vault = Path(vault)
    for directory in (development, validation):
        separate(directory, vault)
    separate(development, validation)
    if audit:
        separate(audit, vault)
    lock = vault / "selection.json"
    if not SHA.fullmatch(commitment) or vault.is_symlink():
        raise ValueError("expected a pinned digest and local reservation directory")
    if os.name == "posix" and vault.stat().st_mode & 0o077:
        raise ValueError("only the evaluator may access the reservation directory")
    if lock.exists() or (vault / "result").exists():
        raise ValueError("this reservation has already been used")
    dev, dev_calls, history, _ = inspect(development, replay=True)
    val, val_calls, val_history, _ = inspect(validation, replay=True)
    if (
        dev["split"] != "development"
        or val["split"] != "validation"
        or any(c["commitment"] != commitment for c in (dev, val))
        or digest(dev["design"]) != digest(val["design"])
        or digest(dev["selection"]) != digest(val["selection"])
    ):
        raise ValueError("both partitions must cover the same committed design and selected policy")
    model = dev["selection"]["policy"]
    trusted = _trusted_windows(model, history, val_history, audit)
    cases = open_reservation(vault, dev["design"], commitment)
    config = dict(dev, split="test", depth=False)
    # Exclusive creation prevents two concurrent evaluators from scoring the same reservation.
    write(lock, config)
    with publish(vault / "result") as root:
        outputs, calls = study(root, config, cases, None, "record")
        matches = overlap(calls, dev_calls + val_calls + trusted)
        result = _release(outputs["summary"], matches)
        _write_results(root, dict(config=config, overlap=matches, release=result, **outputs))
    return result
