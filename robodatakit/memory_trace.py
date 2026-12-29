"""Reconstruct the physical trajectory and scheduling from recorded policy proposals."""

from __future__ import annotations

import gzip
import json
from math import isfinite
from pathlib import Path
import zlib

from .identity_study import _encode, _matches
from .memory_experiment import CLOCKS, delays_ms
from .memory_replay import rollout

FORMAT = "robodatakit.memory/1"


def _path(run):
    method = run["method"]
    seed = run["seed"]
    if method == "rule":
        if seed is not None:
            raise ValueError("the recovery rule has no training seed")
    elif (
        method not in ("current", "history", "smolvla", "smolvla_masked")
        or type(seed) is not int
        or not 0 <= seed < 2**63
    ):
        raise ValueError("expected a known policy and training seed")
    name = method if seed is None else f"{method}-{seed}"
    stem = f"{name}-{run['clock']}-{run['scene']}-{run['controller']}"
    if "source" in run:
        stem += "-from-" + run["source"].split("-equal-")[1].split(".")[0]
    return f"runs/{stem}.json.gz"


def save(root, run):
    run["path"] = _path(run)
    path = root / run["path"]
    with path.open("xb") as stream:
        stream.write(gzip.compress(_encode(dict(format=FORMAT, **run)), compresslevel=3, mtime=0))
    return dict(
        **{k: run[k] for k in ("method", "seed", "clock", "scene", "controller", "latency_ms", "path")},
        distractor_commands=sum(f["actor"] == 2 and f["action"] == "approach" for f in run["frames"]),
        **run["summary"],
    )


class _Proposals:
    def __init__(self, frames):
        self.frames = frames

    def reset(self):
        self.calls = iter(f["proposal"] for f in self.frames if f["proposal"] is not None)

    def predict(self, *inputs):
        return next(self.calls, None)


def _read(path):
    with gzip.open(path, "rb") as stream:
        raw = stream.read(4_000_001)
    if len(raw) > 4_000_000:
        raise ValueError("oversized memory trace")
    record = json.loads(raw)
    if not isinstance(record, dict) or record.get("format") != FORMAT:
        raise ValueError("expected a memory trace")
    return record


def _compare(record, source):
    if record["path"] != _path(record):
        raise ValueError("trace identity differs from its recorded settings")
    clock = record["clock"]
    frames = record["frames"]
    delay = record["latency_ms"]
    args = (record["scene"], record["controller"])
    if clock == "frozen":
        if (
            source is None
            or source["clock"] != "equal"
            or any(source[k] != record[k] for k in ("seed", "method"))
        ):
            raise ValueError("frozen replay requires its original equal-clock source trace")
        _compare(source, None)
        replay = rollout(*args, None, tape=[f["action"] for f in source["frames"]])
        replay["source"] = source["path"]
    else:
        if source is not None or clock not in CLOCKS:
            raise ValueError("expected one live trace")
        if delay != delays_ms(delay)[clock]:
            raise ValueError("unexpected delay")
        replay = rollout(*args, _Proposals(frames), delay_ms=delay)
    # Wall time is evidence from the recording machine. Check the sum, never compare two timers.
    for row, actual in zip(replay["frames"], frames):
        value = actual["compute_ms"]
        if (
            type(value) is not float
            or not isfinite(value)
            or value < 0
            or (row["proposal"] is None and value)
        ):
            raise ValueError("invalid policy duration")
        row["compute_ms"] = value
    replay["summary"]["compute_ms"] = round(
        sum(f["compute_ms"] for f in replay["frames"] if f["proposal"] is not None), 4
    )
    expected = dict(
        format=FORMAT, **{k: record[k] for k in ("method", "seed", "clock", "path")}, **replay
    )
    if not _matches(json.loads(_encode(expected)), record):
        raise ValueError("memory trace differs from replay")


def verify(trace, *, source=None):
    """Check dynamics, observations, scheduling and scoring without loading learned weights."""
    try:
        record = _read(Path(trace))
        _compare(record, None if source is None else _read(Path(source)))
    except (OSError, EOFError, zlib.error, KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("expected a complete compressed memory trace") from exc
    return dict(verified=True, outcome=record["outcome"], frames=len(record["frames"]))
