"""Replay recorded SmolVLA calls only on the exact simulated observation sequence."""

from __future__ import annotations

from hashlib import sha256
from itertools import product
import json
from math import isfinite
from pathlib import Path

from .identity_study import _encode
from .memory_experiment import CLOCKS, delays_ms
from .memory_replay import CONTROLLERS, SCENES, rollout
from .memory_trace import _Proposals

FORMAT = "robodatakit.memory.calls/1"


def capture(run):
    """Bind each proposal stream to every state and image in its causal history."""
    frames = run["frames"]
    inputs = [[f["view_sha256"], f["state"]] for f in frames]
    calls = [f for f in frames if f["proposal"] is not None]
    return dict(
        clock=run["clock"],
        scene=run["scene"],
        controller=run["controller"],
        inputs_sha256=sha256(_encode(inputs)).hexdigest(),
        proposals=[f["proposal"] for f in calls],
        compute_ms=[f["compute_ms"] for f in calls],
        outcome=run["outcome"],
    )


def _reconstruct(record, method, seed, keys, delay):
    clock, scene, controller = keys
    entries = [dict(proposal=a) for a in record["proposals"]]
    run = rollout(scene, controller, _Proposals(entries), delay_ms=delay)
    run.update(clock=clock, method=method, seed=seed)
    costs = record["compute_ms"]
    if len(costs) != run["summary"]["calls"] or any(
        type(c) is not float or not isfinite(c) or c < 0 for c in costs
    ):
        raise ValueError("invalid recorded prediction times")
    for frame, cost in zip((f for f in run["frames"] if f["proposal"] is not None), costs):
        frame["compute_ms"] = cost
    run["summary"]["compute_ms"] = round(sum(costs), 4)
    if capture(run) != record:
        raise ValueError("recorded calls do not match the replayed inputs, schedule or outcome")
    return run


def recorded_groups(path, corpus):
    """Read a self-contained data file. Only locally defined scene and controller names drive replay."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ValueError("expected a mobile SmolVLA recording")
    info = data["profile"]
    policy = info["policy"]
    seed = policy["seed"]
    if (
        type(seed) is not int
        or not 0 <= seed < 2**63
        or policy["backend"] != "smolvla"
        or policy["mode"] != "history"
        or policy["corpus"] != corpus.digest
        or info["method"] != "smolvla"
    ):
        raise ValueError("expected predictions for this mobile corpus and a matching SmolVLA model")
    samples = info["calibration"]["samples_ms"]
    if (
        len(samples) != 20
        or any(type(t) is not float or not isfinite(t) or t < 0 for t in samples)
        or sorted(samples)[18] != info["calibration"]["p95_ms"]
    ):
        raise ValueError("invalid recorded calibration")
    delays = delays_ms(info["calibration"]["p95_ms"])
    for method, clocks in (("smolvla", CLOCKS), ("smolvla_masked", ("equal",))):
        keys = list(product(clocks, SCENES, CONTROLLERS))
        calls = data[method]
        if len(calls) != len(keys):
            raise ValueError("incomplete SmolVLA recording")
        meta = info if method == "smolvla" else dict(method=method, policy=dict(policy, mode="current"))
        runs = [
            _reconstruct(record, method, seed, key, delays[key[0]]) for key, record in zip(keys, calls)
        ]
        yield dict(meta, recorded=True), runs
