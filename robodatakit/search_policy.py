"""Apply a bounded recovery timer and compare audited pairs with the incumbent."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from statistics import mean

from .bench_engine import policy_for
from .bench_events import analyze
from .bench_probe import ARMS as CONTROLS, _WaitOnce
from .pair_observe import compare
from .pair_world import HIDE_FRAME, rig
from .scenario import SENSOR_HZ

_LIMITS = dict(wait_calls=(0, 4), scan_calls=(1, 3), pause_calls=(1, 3))
_SOURCE = sha256(
    Path(__file__).read_bytes() + Path(__file__).with_name("bench_probe.py").read_bytes()
).hexdigest()


def validate_timer(timer):
    """Admit only the three bounded integer parameters, including no implicit booleans."""
    if not isinstance(timer, dict) or timer.keys() != _LIMITS.keys():
        raise ValueError("expected exactly wait_calls, scan_calls and pause_calls")
    for key, (low, high) in _LIMITS.items():
        if type(timer[key]) is not int or not low <= timer[key] <= high:
            raise ValueError(f"expected an integer {key} between {low} and {high}")
    return dict(timer)


class Timer:
    """Start on the first untracked search after a sighting. Advance only on actual calls."""

    def __init__(self, policy, timer):
        self.policy = policy
        self.timer = validate_timer(timer)

    def reset(self):
        self.policy.reset()
        self.seen = False
        self.call = None

    def predict(self, images, states, times, instruction):
        proposal = self.policy.predict(images, states, times, instruction)
        if states[-1, 0]:
            self.seen = True
            self.call = None
            return proposal
        if self.call is None:
            if not self.seen or proposal != "wander":
                return proposal
            self.call = 0
        offset = self.call - self.timer["wait_calls"]
        self.call += 1
        scan = self.timer["scan_calls"]
        if offset < 0 or offset % (scan + self.timer["pause_calls"]) >= scan:
            return "wait"
        return "wander"


def make_policy(candidate, models, seed):
    """Bind each custom policy to its source, model checkpoint and timer in the replay job."""
    timer = None if candidate in CONTROLS else validate_timer(candidate)
    arm = "candidate" if candidate == "Corrected" else "baseline"
    for model in models[arm]["models"]:
        if model["seed"] == seed:
            base = deepcopy(model)
            break
    else:
        raise ValueError("no registered model for the requested seed")
    if candidate in ("History", "Corrected"):
        return base, None
    spec = dict(mode="wait-once" if timer is None else "timer", seed=seed, base=base, source=_SOURCE)
    policy = policy_for(base)
    if timer is None:
        return spec, _WaitOnce(policy)
    return dict(spec, timer=timer), Timer(policy, timer)


def measure(case, seed, left, right):
    """Audit the common prefix, both executions and the physical sweep after departure."""
    observed = compare(left, right, case["clear_frame"])
    if left["job"].get("pair") != case or left["job"]["policy"].get("seed") != seed:
        raise ValueError("unexpected paired case or policy seed")
    arrival, _ = analyze(left, sensor=rig(case, "return"))
    sensor = rig(case, "departure")
    departure, _ = analyze(right, sensor=sensor)
    swept = departure["swept_frame"]
    horizon = int(sensor.spec.duration * SENSOR_HZ)
    return dict(
        case=case["id"],
        session=case["session"],
        family=case["family"],
        seed=seed,
        public_frame=observed["public_frame"],
        decision_frame=observed["decision_frame"],
        return_outcome=arrival["outcome"],
        departure_outcome=departure["outcome"],
        return_expired=arrival["expired"],
        departure_expired=departure["expired"],
        clean=not arrival["failed"],
        wrong_ticks=arrival["wrong_commands"] + departure["wrong_commands"],
        exposure_frames=round((arrival["wrong_seconds"] + departure["wrong_seconds"]) * SENSOR_HZ),
        swept_frame=swept,
        timely=swept is not None and swept <= HIDE_FRAME + 4 * SENSOR_HZ,
        latency_frames=(horizon if swept is None else swept) - HIDE_FRAME,
        transitions=sum(
            a["action"] != b["action"]
            for run in (left, right)
            for a, b in zip(run["frames"], run["frames"][1:])
        ),
    )


def _index(rows):
    index = {}
    for row in rows:
        key = row["case"], row["seed"]
        if key in index:
            raise ValueError("duplicate case and seed in the search panel")
        index[key] = row
    if not index:
        raise ValueError("the search panel is empty")
    return index


def _summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["session"]].append(row["clean"])
    return dict(
        groups=len(groups),
        pairs=len(rows),
        clean=sum(row["clean"] for row in rows),
        verified=sum(row["return_outcome"] == "verified" for row in rows),
        timely=sum(row["timely"] for row in rows),
        visible=sum(row["public_frame"] is not None for row in rows),
        rate=float(mean(mean(group) for group in groups.values())),
        wrong_ticks=sum(row["wrong_ticks"] for row in rows),
        wrong_seconds=sum(row["exposure_frames"] for row in rows) / SENSOR_HZ,
        latency_s=mean(row["latency_frames"] for row in rows) / SENSOR_HZ,
        transitions=sum(row["transitions"] for row in rows),
    )


def score(rows, baseline):
    """Compare aligned pairs. Check stops and deadlines independently in each future."""
    current, history = _index(rows), _index(baseline)
    if current.keys() != history.keys():
        raise ValueError("expected the same cases and seeds as History")
    reasons = set()
    families = defaultdict(list)
    for key, row in current.items():
        prior = history[key]
        if any(row[field] != prior[field] for field in ("session", "family")):
            raise ValueError("a paired source or motion family changed")
        families[row["family"]].append(key)
        if prior["timely"] and not row["timely"]:
            reasons.add("lost timely search")
        for future in ("return", "departure"):
            outcome = f"{future}_outcome"
            if row[outcome] in ("false_stop", "wrong_person") and row[outcome] != prior[outcome]:
                reasons.add(
                    "new false stop" if row[outcome] == "false_stop" else "new wrong-person stop"
                )
            if row[f"{future}_expired"] > prior[f"{future}_expired"]:
                reasons.add("additional deadline miss")

    def summarize(keys):
        stats = _summary([current[k] for k in keys])
        ref = _summary([history[k] for k in keys])
        return dict(stats, delta=stats["rate"] - ref["rate"])

    details = {name: summarize(keys) for name, keys in sorted(families.items())}
    for keys in families.values():
        if sum(current[k]["exposure_frames"] - history[k]["exposure_frames"] for k in keys) > 0:
            reasons.add("increased wrong-person exposure within a family")
    return dict(summarize(current), families=details, eligible=not reasons, reasons=sorted(reasons))


def rank(stats):
    """Minimize in stable order with History first so it retains an exact tie."""
    return (
        not stats["eligible"],
        -stats["rate"],
        stats["wrong_seconds"],
        stats["latency_s"],
        stats["transitions"],
    )
