"""Store and reconstruct a scheduled pair without exposing future state to either policy."""

from __future__ import annotations

from base64 import b64decode
from dataclasses import dataclass
import gzip
from math import ceil
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from . import active_analysis, active_engine, active_policy
from .batch_store import _encode, digest
from .bench_engine import unpack
from .memory_replay import WINDOW


@dataclass(frozen=True)
class Trial:
    folder: Path
    index: int
    case: dict
    seed: int
    arm: str | dict
    controller: str
    delay: str
    inference_ms: int
    models: dict
    model: dict | None = None
    timers: dict | None = None
    compare_steering: bool = False

    def build(self):
        return active_policy.build(
            self.arm, self.models, self.seed, model=self.model, timers=self.timers
        )

    def path(self, future):
        return self.folder / f"{self.index:05d}-{future}.json.gz"

    def options(self):
        return dict(controller=self.controller, inference_ms=self.inference_ms)


def windows(run):
    """Reconstruct precisely the public inputs available when a request was accepted."""
    stream = active_engine.inputs(run)
    views = {
        key: np.frombuffer(b64decode(v), dtype=np.uint8).reshape(48, 48, 3)
        for key, v in run["views"].items()
    }
    frames = run["frames"]
    for i, f in enumerate(frames):
        if f["decision"] is not None:
            sl = slice(max(0, i + 1 - WINDOW), i + 1)
            images = np.stack([views[row["view_sha256"]] for row in frames[sl]])
            yield (
                f["decision"],
                (images, *(stream[k][sl] for k in ("states", "times", "odometry", "captures"))),
            )


def check_calls(policy, run):
    policy.reset()
    for expected, inputs in windows(run):
        if _encode(policy.decide(*inputs)) != _encode(expected):
            raise ValueError("decision differs from the available observation history")


def _trace(task, future, mode):
    spec, policy = task.build()
    path = task.path(future)

    def generate():
        return active_engine.simulate(task.case, future, spec, policy, **task.options())

    if mode == "record":
        run = generate()
        path.write_bytes(gzip.compress(_encode(run), compresslevel=2, mtime=0))
        return run
    expected = active_engine.job_for(task.case, future, spec, **task.options())
    run = unpack(path.read_bytes(), digest(expected))
    if mode == "replay":
        if _encode(generate()) != _encode(run):
            raise ValueError("trajectory differs on exact replay")
    else:
        check_calls(policy, run)
    return run


def evaluate(task, mode):
    left, right = (_trace(task, future, mode) for future in ("return", "departure"))
    row = active_analysis.measure(task.case, task.seed, left, right)
    if task.compare_steering:
        row["replay"] = [active_analysis.steering(run) for run in (left, right)]
    return dict(
        row,
        index=task.index,
        arm=task.arm,
        controller=task.controller,
        delay=task.delay,
        inference_ms=task.inference_ms,
    )


def training_runs(tasks):
    for task in tasks:
        if task.arm != "History" or task.case["split"] != "development":
            raise ValueError("fit and profile only on development History trajectories")
        for future in ("return", "departure"):
            job = active_engine.job_for(task.case, future, task.build()[0], **task.options())
            yield unpack(task.path(future).read_bytes(), digest(job))


def examples(tasks):
    for run in training_runs(tasks):
        job = run["job"]
        yield dict(
            active_engine.inputs(run), split=job["split"], session=job["session"], future=job["future"]
        )


def profile(tasks, model, timers):
    """Price only the policy call on the same recorded inputs. Exclude model construction."""
    samples = {name: [] for name in active_policy.ARMS}
    for run in training_runs(tasks):
        inputs = [args for _, args in windows(run)]
        for name in samples:
            _, policy = active_policy.build(
                name, tasks[0].models, run["job"]["policy"]["seed"], model=model, timers=timers
            )
            policy.reset()
            for args in inputs:
                start = perf_counter_ns()
                policy.decide(*args)
                samples[name].append(perf_counter_ns() - start)
    return samples


def delays(samples, expected_calls):
    if not isinstance(samples, dict) or set(samples) != set(active_policy.ARMS):
        raise ValueError("expected timing samples for every arm")
    result = {}
    for name, values in samples.items():
        if (
            not isinstance(values, list)
            or len(values) != expected_calls
            or not expected_calls
            or any(type(v) is not int or v < 0 for v in values)
        ):
            raise ValueError("missing or invalid policy timing sample")
        result[name] = max(1, ceil(sorted(values)[ceil(0.95 * len(values)) - 1] / 1_000_000))
    return result
