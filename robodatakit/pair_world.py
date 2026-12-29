"""Run matched crossing scenes with independent motion, visibility and appearance."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from hashlib import sha256
from math import isfinite
from pathlib import Path

import numpy as np

from .batch_store import SHA, digest
from .bench_engine import _execute
from .bench_plan import CONTRACT, SPLITS, revision
from .bench_sensor import Sensor, _Packet
from .identity_scene import render
from .mining_scene import PathShift
from .scenario import SENSOR_HZ

FAMILIES = ("linear", "smooth", "pause", "arc")
HIDE_FRAME = 2 * SENSOR_HZ
_FIELDS = {
    "id",
    "split",
    "session",
    "family",
    "distance",
    "seed",
    "side",
    "shirt",
    "turn",
    "clear_frame",
    "delay_ms",
}


@dataclass(frozen=True)
class _Crossing:
    """Project the same physical paths through a separately timed opaque screen."""

    path: PathShift
    family: str
    clear_frame: int
    side: int
    uniform: bool = False

    @property
    def schedule(self):
        return self.path.schedule

    def screened(self, time):
        return HIDE_FRAME / SENSOR_HZ <= time < self.clear_frame / SENSOR_HZ

    def actors(self, time):
        target, other = self.path.actors(time)
        if target is None or self.family == "linear":
            return target, other
        u = min(1.0, max(0.0, (time - 0.55) / 4.1))
        if self.family == "arc":
            return (target[0] + 0.96 * u * (1 - u), target[1]), other
        if self.family == "smooth":
            progress = u * u * (3 - 2 * u)
        else:
            progress = (min(u, 0.4) + max(0.0, u - 0.6)) / 0.8
        return (target[0], (0.82 - 1.64 * progress) * self.path.side), other


def _transfer(offset):
    # Keep the tracker's three-bit color bins fixed while varying the policy image.
    return bytes((v & 224) + min(31, max(0, (v & 31) + offset)) for v in range(256))


_LIGHT = tuple(_transfer(offset) for offset in range(-4, 5))


class _Rig(Sensor):
    def __init__(self, world, case):
        super().__init__(world, {"selector": "appearance"})
        self.spec = replace(self.spec, turn=case["turn"] * 0.09)
        self.crossing = _Crossing(self.crossing, case["family"], case["clear_frame"], case["side"])
        # The renderer uses side to assign the shirts. Enrollment always uses the physical side.
        self.projection = replace(self.crossing, side=1 if case["shirt"] == "blue" else -1)
        self.light = (case["session"], case["seed"], "lighting")

    def capture(self, index, pose):
        time = self._time(index)
        if (
            not isinstance(pose, (tuple, list))
            or len(pose) != 3
            or any(type(v) not in (float, int) or not isfinite(v) for v in pose)
        ):
            raise ValueError("expected a finite robot pose")
        color, depth, mask = render(self.projection, pose, time)
        # The same exposure receives the same illumination, even after different policy actions.
        table = _LIGHT[int(digest((*self.light, index)), 16) % len(_LIGHT)]
        pixels = np.frombuffer(color.tobytes().translate(table), np.uint8).reshape(color.shape)
        return _Packet(self._source, index, pixels, depth, mask)


def _world(case, future):
    if future not in ("return", "departure"):
        raise ValueError("choose a return or a departure")
    if not isinstance(case, dict) or case.keys() != _FIELDS:
        raise ValueError("expected the complete paired crossing case")
    if (
        not isinstance(case["id"], str)
        or not SHA.fullmatch(case["id"])
        or case["split"] not in SPLITS
        or not isinstance(case["session"], str)
        or not case["session"].strip()
        or case["family"] not in FAMILIES
        or case["shirt"] not in ("blue", "orange")
        or type(case["distance"]) not in (int, float)
        or not 3.15 <= case["distance"] <= 3.85
    ):
        raise ValueError("invalid source or appearance for a paired crossing")
    for field in ("side", "turn"):
        if type(case[field]) is not int or case[field] not in (-1, 1):
            raise ValueError(f"expected a signed direction for {field}")
    for field, low, high in (
        ("seed", 0, 2**32 - 1),
        ("clear_frame", HIDE_FRAME + 1, 150),
        ("delay_ms", 0, 100),
    ):
        if type(case[field]) is not int or not low <= case[field] <= high:
            raise ValueError(f"expected an integer {field} between {low} and {high}")
    return dict(
        kind="crossing",
        schedule="extended" if future == "return" else "departure",
        side=case["side"],
        distance=case["distance"],
    )


def rig(case, future):
    """Create a fresh camera and tracker for one member of a matched pair."""
    return _Rig(_world(case, future), case)


def job_for(case, future, policy, *, custom=None):
    """Bind the physical settings, nuisance controls and policy to a replayable job."""
    world = _world(case, future)
    return dict(
        id=case["id"],
        session=case["session"],
        split=case["split"],
        pair=dict(case),
        future=future,
        contract=CONTRACT,
        simulator=revision(),
        renderer=sha256(Path(__file__).read_bytes()).hexdigest(),
        world=world,
        sensor={"selector": "appearance"},
        controller="fixed",
        arm=policy["mode"] if custom is None else "custom",
        policy=deepcopy(policy),
        timing=dict(rgb_delay_ms=case["delay_ms"], depth_delay_ms=case["delay_ms"]),
    )


def simulate(case, future, policy, *, custom=None):
    """Run a new closed loop. A custom policy must be identified by its supplied policy record."""
    job = job_for(case, future, policy, custom=custom)
    return _execute(job, _Rig(job["world"], case), custom)
