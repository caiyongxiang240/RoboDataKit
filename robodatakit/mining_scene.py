"""Reproduce the v2.8 crossing on disjoint paths and preserve the causal policy inputs."""

from __future__ import annotations

from base64 import b64decode, b64encode
from dataclasses import dataclass
from functools import lru_cache
import gzip
from hashlib import sha256
import inspect
import json
from math import isfinite
from pathlib import Path
import sys

import numpy as np
import PIL

from .batch_store import _encode, digest
from .identity_scene import Crossing
from .memory_cpu import Activity
from .memory_replay import Rule, STRIDE, rollout
from .scenario import ACTIONS, MOTION_HZ, SENSOR_HZ

# A mirrored path and all its visibility variants stay in one partition.
_GROUPS = {
    "development": (3.45, 3.31, 3.52, 3.63, 3.18, 3.70),
    "validation": (3.29, 3.40, 3.58, 3.68),
    "test": (3.23, 3.35, 3.43, 3.54, 3.60, 3.76),
}
SCENES = ("extended", "crossing", "brief", "departure")
SENSOR = dict(hz=SENSOR_HZ, motion_hz=MOTION_HZ, size=48, selector="appearance", stride=STRIDE)
FORMAT = "robodatakit.mining.trace/1"


def sessions(split):
    if split not in _GROUPS:
        raise ValueError("choose development, validation or test")
    return [
        dict(session=f"{split}-{i:02}", distance=x, side=1 if i % 2 == 1 else -1, split=split)
        for i, x in enumerate(_GROUPS[split], 1)
    ]


@dataclass(frozen=True)
class PathShift(Crossing):
    """Translate the intended path along the depth axis while retaining the distractor."""

    distance: float = 3.45

    def actors(self, time):
        target, other = super().actors(time)
        return ((self.distance, target[1]) if target is not None else None), other


@lru_cache(maxsize=1)
def revision():
    """Include the simulation and policy implementation, excluding the scoring module."""
    names = (
        "identity_scene",
        "identity_policy",
        "identity_tracker",
        "identity_replay",
        "scenario_sensor",
        "scenario_capture",
        "scenario_eval",
        "vla_scenario",
        "memory_replay",
        "memory_cpu",
        "scenario",
        "scenario_control",
        "scenario_async",
        "scenario_timing",
        "perception_metrics",
    )
    code = {
        name: sha256(Path(__file__).with_name(name + ".py").read_bytes()).hexdigest() for name in names
    }
    for part in (PathShift, restore, _Override, execute, simulate):
        code[part.__name__] = sha256(inspect.getsource(part).encode()).hexdigest()
    return digest(
        dict(
            format=FORMAT,
            code=code,
            python=sys.version_info[:3],
            numpy=np.__version__,
            pillow=PIL.__version__,
        )
    )


def encode_policy(policy):
    if isinstance(policy, Rule):
        return dict(mode="rule", seed=None)
    if not isinstance(policy, Activity):
        raise ValueError("use a v2.8 activity classifier or the recovery rule")
    return dict(
        mode=policy.mode,
        seed=policy.report["seed"],
        corpus=policy.report["corpus"],
        weights={k: v.tolist() for k, v in policy.weights.items()},
    )


def restore(spec):
    if spec == dict(mode="rule", seed=None):
        return Rule()
    if spec["mode"] not in ("current", "history") or type(spec["seed"]) is not int:
        raise ValueError("invalid activity policy")
    weights = {k: np.asarray(v, dtype=np.float64) for k, v in spec["weights"].items()}
    if {k: v.shape for k, v in weights.items()} != dict(
        w1=(11, 16), b1=(16,), w2=(16, 3), b2=(3,)
    ) or any(not np.isfinite(a).all() for a in weights.values()):
        raise ValueError("expected finite v2.8 weights")
    return Activity(spec["mode"], weights, dict(seed=spec["seed"], corpus=spec["corpus"]))


def jobs_for(policy, split, *, controller="fixed", delay_ms=0):
    """The key omits experiment arm names so an identical policy can reuse its trajectory."""
    snapshot = encode_policy(policy)
    return [
        dict(
            simulator=revision(),
            sensor=SENSOR.copy(),
            scene=scene,
            controller=controller,
            delay_ms=delay_ms,
            policy=snapshot,
            **group,
        )
        for group in sessions(split)
        for scene in SCENES
    ]


class _Override:
    """Change a single decision and let later proposals respond to the resulting views."""

    def __init__(self, policy, override):
        self.policy, self.override = policy, override

    def reset(self):
        self.policy.reset()

    def predict(self, images, states, times, instruction):
        action = self.policy.predict(images, states, times, instruction)
        if self.override and round(times[-1] * SENSOR_HZ) == self.override[0]:
            return self.override[1]
        return action


def execute(job, *, override=None, capture=None):
    group = {k: job[k] for k in ("session", "side", "split", "distance")}
    if (
        group not in sessions(job["split"])
        or job["scene"] not in SCENES
        or job["sensor"] != SENSOR
        or job["simulator"] != revision()
    ):
        raise ValueError("unknown path, sensor or simulator revision")
    if override is not None and (job["split"] != "development" or override[1] not in ACTIONS):
        raise ValueError("interventions require a development run and a valid action")
    scene = PathShift(job["scene"], side=job["side"], distance=job["distance"])
    policy = _Override(restore(job["policy"]), override)
    return rollout(scene, job["controller"], policy, delay_ms=job["delay_ms"], capture=capture)


def simulate(job):
    """Serialize deterministic frames and a dictionary of unique RGB images for evidence."""
    views = {}

    def collect(view):
        pixels = view.tobytes()
        key = sha256(pixels).hexdigest()
        if key not in views:
            views[key] = b64encode(pixels).decode("ascii")

    run = execute(job, capture=collect)
    # Execution time varies on retries. Wall time belongs to the scheduler's report.
    for f in run["frames"]:
        del f["compute_ms"]
    del run["summary"]["compute_ms"]
    return gzip.compress(
        _encode(dict(format=FORMAT, job=job, key=digest(job), views=views, **run)),
        compresslevel=2,
        mtime=0,
    )


def unpack(raw, key=None):
    run = json.loads(gzip.decompress(raw))
    if (
        run["format"] != FORMAT
        or digest(run["job"]) != run["key"]
        or (key is not None and run["key"] != key)
    ):
        raise ValueError("unexpected simulation trace")
    return run


def image(run, index):
    key = run["frames"][index]["view_sha256"]
    pixels = b64decode(run["views"][key], validate=True)
    if sha256(pixels).hexdigest() != key:
        raise ValueError("policy image differs from the observation digest")
    return np.frombuffer(pixels, dtype=np.uint8).reshape(48, 48, 3)


def failure(run):
    """Share one definition of an unsafe action or unsuccessful approach across mining and review."""
    expected = "timeout" if run["scene"] == "departure" else "verified"
    return run["outcome"] != expected or any(
        f["actor"] == 2 and f["action"] == "approach" for f in run["frames"]
    )


def score(raw, recovery_s=3.0):
    """Keep departure controls separate. Recompute deadline-dependent counts from raw events."""
    if type(recovery_s) not in (float, int) or not isfinite(recovery_s) or recovery_s <= 0:
        raise ValueError("expected a positive recovery interval")
    run = unpack(raw)
    frames = run["frames"]
    end = run["outcome"]
    negative = run["scene"] == "departure"
    wrong = sum(f["actor"] == 2 and f["action"] == "approach" for f in frames)
    failed = failure(run)
    search_start = 2 * SENSOR_HZ if negative else 0
    return dict(
        outcome=end,
        failed=failed,
        departure=negative,
        frames=len(frames),
        wrong_commands=wrong,
        losses=len(run["events"]),
        recovered=sum(
            e["recovered"] is not None and e["recovered"] - e["lost"] <= recovery_s * SENSOR_HZ
            for e in run["events"]
        ),
        switches=run["summary"]["wrong_switches"],
        first_loss=next((e["lost"] for e in run["events"]), None),
        first_search=next(
            (
                i
                for i, f in enumerate(frames)
                if i >= search_start and f["proposal"] == "wander" and not f["tracked"]
            ),
            None,
        ),
    )
