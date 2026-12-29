"""Reproduce the development screen study with an independent rig for each episode."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import median

from .batch_store import digest
from .bench_engine import _execute, execute, policy_for
from .bench_plan import CONTRACT, jobs_for, revision
from .bench_sensor import Sensor
from .mining_scene import PathShift
from .scenario import SENSOR_HZ

# Lock the original scenarios, roles, seeds, checkpoints and observation contract together.
PLAN = "2641b1db99594d5a954fd67aa1ebb5895f99c27e48c3362f2fe4be5f1ed568f3"
DISTANCES = (3.22, 3.36, 3.56, 3.72)
ARMS = ("History", "Corrected", "Wait once")
CONDITIONS = (
    ("return", 4.4),
    ("return", 6.4),
    ("departure", 2.8),
    ("departure", 4.4),
    ("departure", 6.4),
)


@dataclass(frozen=True)
class _Screen(PathShift):
    clear_s: float = 4.4

    def screened(self, time):
        return 2.0 <= time < self.clear_s


class _WaitOnce:
    """Replace the first search after tracking loss. Rearm only on a tracked observation."""

    def __init__(self, policy):
        self.policy = policy

    def reset(self):
        self.policy.reset()
        self.can_wait = False

    def predict(self, images, states, times, instruction):
        proposal = self.policy.predict(images, states, times, instruction)
        if states[-1, 0]:
            self.can_wait = True
        elif self.can_wait and proposal == "wander":
            self.can_wait = False
            return "wait"
        return proposal


def expiry(plan):
    job = next(
        j
        for j in jobs_for(plan, splits=("validation",), arms=("baseline",))
        if j["id"] == "departure-1" and j["policy"]["seed"] == 29
    )
    return execute(
        dict(
            job,
            id="development-expiry-stress",
            split="development",
            parent=digest(job),
            timing=dict(inference_ms=1100, command_ms=20, deadline_ms=1000),
        )
    )


def trials(plan):
    """Keep both sides, all seeds and both hidden futures in one group per distance."""
    if digest(plan) != PLAN:
        raise ValueError("the screen study requires the original mobile benchmark with --all-seeds")
    code = sha256(Path(__file__).read_bytes()).hexdigest()
    models = {a: {m["seed"]: m for m in p["models"]} for a, p in plan["policies"].items()}
    for distance, side, seed, arm in product(DISTANCES, (1, -1), plan["seeds"], ARMS):
        model = models["candidate" if arm == "Corrected" else "baseline"][seed]
        for condition, clear in CONDITIONS:
            schedule = "extended" if condition == "return" else "departure"
            world = dict(kind="crossing", schedule=schedule, side=side, distance=distance, uniform=False)
            job = dict(
                contract=CONTRACT,
                simulator=revision(),
                study=code,
                clear_s=clear,
                arm=arm,
                policy=model,
                split="development",
                id=f"probe-{distance}-{side}-{condition}-{clear}",
                session=f"probe-{distance}",
                controller="fixed",
                world=world,
                sensor={"selector": "appearance"},
            )
            sensor = Sensor(world, job["sensor"])
            sensor.crossing = _Screen(schedule, side=side, distance=distance, clear_s=clear)
            policy = policy_for(model)
            yield _execute(job, sensor, _WaitOnce(policy) if arm == "Wait once" else policy)


def record(run, score):
    """Retain the portable columns from the original pilot, including every proposal."""
    job, frames = run["job"], run["frames"]
    prefix = [[f["view_sha256"], f["state"], f["t"]] for f in frames]
    search = next(
        (f["t"] for f in frames if f["t"] >= 2 and f["action"] == "wander" and not f["tracked"]), None
    )
    return dict(
        distance=job["world"]["distance"],
        side=job["world"]["side"],
        seed=job["policy"]["seed"],
        arm=job["arm"],
        condition="departure" if score["departure"] else "return",
        clear_s=job["clear_s"],
        outcome=score["outcome"],
        wrong_ticks=score["wrong_commands"],
        applied_search_s=search,
        proposal_at_4s=frames[60]["proposal"],
        prefix_to_4s=digest(prefix[:61]),
        input_at_4s=digest(prefix[30:61]),
        prefix_before_clear=digest(prefix[: round(job["clear_s"] * SENSOR_HZ)]),
        calls=" ".join(f["proposal"] for f in frames if f["proposal"] is not None),
    )


def summarize(rows):
    """Require the same observable prefix for a matched pair with different futures."""
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in ("distance", "side", "seed", "arm"))
        condition = row["condition"], row["clear_s"]
        group = groups.setdefault(key, {})
        if condition in group:
            raise ValueError("duplicate screen trial")
        group[condition] = row
    matched = distinguishable = 0
    for group in groups.values():
        if group.keys() != set(CONDITIONS):
            raise ValueError("incomplete screen trial")
        for clear in (4.4, 6.4):
            a, b = group["return", clear], group["departure", clear]
            if any(a[k] != b[k] for k in ("prefix_before_clear", "proposal_at_4s")):
                raise ValueError("hidden futures diverged before the screen cleared")
            matched += 1
        distinguishable += (
            group["departure", 2.8]["input_at_4s"] != group["departure", 4.4]["input_at_4s"]
        )
    results = []
    for arm, (condition, clear) in product(ARMS, CONDITIONS):
        selected = [
            r for r in rows if (r["arm"], r["condition"], r["clear_s"]) == (arm, condition, clear)
        ]
        searches = [r["applied_search_s"] for r in selected if r["applied_search_s"] is not None]
        results.append(
            dict(
                arm=arm,
                condition=condition,
                clear_s=clear,
                trials=len(selected),
                verified=sum(r["outcome"] == "verified" for r in selected),
                timeouts=sum(r["outcome"] == "timeout" for r in selected),
                wrong_ticks=sum(r["wrong_ticks"] for r in selected),
                requested_search_at_4s=sum(r["proposal_at_4s"] == "wander" for r in selected),
                searched=len(searches),
                searched_by_5s=sum(t <= 5 for t in searches),
                median_first_search_s=float(median(searches)) if searches else None,
            )
        )
    return dict(
        episodes=len(rows),
        records=digest(rows),
        matched_pairs=matched,
        different_4s_inputs_with_short_screen=distinguishable,
        results=results,
    )
