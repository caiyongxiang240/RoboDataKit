"""Run one policy through a predeclared set of scenes, clocks and instruction probes."""

from __future__ import annotations

from math import ceil
from time import perf_counter_ns

import numpy as np

from .memory_replay import CONTROLLERS, SCENES, WINDOW, rollout
from .scenario import SENSOR_HZ
from .vla_scenario import APPROACH, SURVEY

CLOCKS = ("equal", "delayed", "stress", "measured")
COMMON_MS = 600
STRESS_MS = 1250


def probes(corpus):
    """Take ten evenly spaced windows from the held-out approach, without changing the path."""
    ids = corpus.meta["validation_ids"]
    index = next(
        (i for i, name in enumerate(ids) if corpus.meta["instructions"][name] == APPROACH), None
    )
    if index is None or len(corpus.validation[index]["q"]) < 10:
        raise ValueError("expected at least ten held-out approach frames")
    offset = sum(len(e["q"]) for e in corpus.validation[:index])
    states = corpus.validation[index]["q"][:, :4].astype(np.float32)
    for i in np.linspace(0, len(states) - 1, 10, dtype=int):
        j = max(0, i + 1 - WINDOW)
        yield (
            corpus.val_images[offset + j : offset + i + 1, 0],
            states[j : i + 1],
            np.arange(j, i + 1) / SENSOR_HZ,
        )


def profile(policy, corpus):
    """Evaluate two prompts with identical windows and random streams after one warm-up call."""
    views = list(probes(corpus))
    policy.reset()
    policy.predict(*views[0], APPROACH)
    samples = []
    responses = []
    for instruction in (APPROACH, SURVEY):
        policy.reset()
        values = []
        for view in views:
            start = perf_counter_ns()
            values.append(policy.predict(*view, instruction))
            samples.append((perf_counter_ns() - start) / 1e6)
        responses.append(values)
    ordered = sorted(samples)
    return dict(
        samples_ms=samples,
        p50_ms=ordered[ceil(len(samples) * 0.5) - 1],
        p95_ms=ordered[ceil(len(samples) * 0.95) - 1],
        approach=responses[0],
        survey=responses[1],
        changed=sum(a != b for a, b in zip(*responses)),
        pairs=len(views),
    )


def delays_ms(measured):
    """Round each calibration once, before the controller maps milliseconds onto ticks."""
    return dict(equal=0, delayed=COMMON_MS, stress=STRESS_MS, measured=ceil(measured))


def evaluate(policy, method, corpus, *, clocks=CLOCKS, calibration=None):
    """Yield complete live runs. Timing is calibrated before the first simulated trial."""
    if calibration is None:
        calibration = profile(policy, corpus)
    delays = delays_ms(calibration["p95_ms"])
    for clock in clocks:
        for scene in SCENES:
            for controller in CONTROLLERS:
                result = rollout(scene, controller, policy, delay_ms=delays[clock])
                result.update(method=method, clock=clock, seed=policy.report["seed"])
                yield result
