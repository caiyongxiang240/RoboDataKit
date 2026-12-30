"""Compare sensor changes on matched physical worlds, retaining the session as the grouping unit."""

from __future__ import annotations

from collections import defaultdict
from statistics import mean

from . import reid_analysis
from .batch_store import digest
from .fidelity_plan import ARMS, FORMAT, PANELS, SENSORS
from .reid_plan import CLEAR


def recovery(run):
    """Count successive stages after the screen clears, retaining intervals with motion."""
    frames = run["frames"][CLEAR:]
    streak = longest = intervals = 0
    # A terminal observation cannot generate another interval of motion.
    for f in frames[:-1]:
        if f["correct"] and f["action"] == "approach":
            intervals += 1
            streak += 1
            longest = max(longest, streak)
        else:
            streak = 0
    return dict(
        target_frames=sum(1 in f["labels"] for f in frames),
        declined_frames=sum(1 in f["labels"] and f["chosen"] is None for f in frames),
        matched_frames=sum(f["correct"] for f in frames),
        approach_intervals=intervals,
        longest_approach=longest,
    )


def measure(run, index, panel):
    row = reid_analysis.measure(run)
    del row["reliability"]
    sensors = [frame["sensor"] for frame in run["frames"]]
    for name in ("inputs", "missed", "extra", "invalid", "outside"):
        row["sensor_" + name] = sum(s[name] for s in sensors)
    return dict(row, index=index, panel=panel, recovery=recovery(run))


def _key(row):
    return digest([row["case"], row["future"]])


def _effects(groups):
    """Pool paired contrasts within each session, never matching across random draws."""
    effects = []
    repeats = {r["repeat"] for r in groups["Observe"]}
    if not repeats or repeats != {r["repeat"] for r in groups["Abstain"]}:
        raise ValueError("expected the same noise repeats")
    for repeat in sorted(repeats):
        a, b = [[r for r in groups[arm] if r["repeat"] == repeat] for arm in ("Observe", "Abstain")]
        if {_key(r): r["seed"] for r in a} != {_key(r): r["seed"] for r in b}:
            raise ValueError("expected the same noise realization")
        effects.extend(reid_analysis.paired(a, b))
    return [
        dict(
            session=session,
            **{
                key: sum(r[key] for r in effects if r["session"] == session)
                for key in ("gains", "losses", "episodes", "wrong_intervals")
            },
        )
        for session in sorted({x["session"] for x in effects})
    ]


def _contrast(rows, anchor):
    """Compare every perturbed episode with its one deterministic rigid control."""
    baseline = {_key(r): r for r in anchor}
    pairs = [(_key(r), r["repeat"]) for r in rows]
    if (
        len(baseline) != len(anchor)
        or not rows
        or len(set(pairs)) != len(rows)
        or set(pairs) != {(key, i) for key in baseline for i in {r["repeat"] for r in rows}}
    ):
        raise ValueError("incomplete matching to the rigid camera")
    indices = defaultdict(list)
    for row in rows:
        indices[row["case"]["session"]].append(row)
    effects = []
    for session, subset in sorted(indices.items()):
        changes = [int(r["clean"]) - int(baseline[_key(r)]["clean"]) for r in subset]
        n = sum(r["future"] == "return" for r in subset)
        effects.append(
            dict(
                session=session,
                gains=changes.count(1),
                losses=changes.count(-1),
                returns=n,
                delta=round(sum(changes) / n, 6),
            )
        )
    deltas = [s["delta"] for s in effects]
    return dict(
        sessions=effects,
        mean_delta=round(mean(deltas), 6),
        leave_one_out=[round(mean(deltas[:i] + deltas[i + 1 :]), 6) for i in range(len(deltas))],
    )


def _draws(group):
    return {(_key(r), r["repeat"]): r["seed"] for r in group}


def panel(rows, name, floor):
    groups = {
        s: {a: [r for r in rows if r["sensor"] == s and r["arm"] == a] for a in ARMS} for s in SENSORS
    }
    if sum(len(group) for arms in groups.values() for group in arms.values()) != len(rows):
        raise ValueError("unknown sensor or identity rule")
    scores, changes, effects = {}, {}, {}
    for sensor, arms in groups.items():
        scores[sensor] = {}
        changes[sensor] = {}
        for arm, subset in arms.items():
            expected = {0} if sensor == "Rigid" else {0, 1}
            if {r["repeat"] for r in subset} != expected:
                raise ValueError("incomplete sensor repeats")
            if _draws(subset) != _draws(arms["Observe"]):
                raise ValueError("expected the same noise realization across identity rules")
            score = reid_analysis.score(subset, floor)
            returns = [r["recovery"] for r in subset if r["future"] == "return"]
            score["seen"] = sum(r["target_frames"] > 0 for r in returns)
            score["approached"] = sum(r["approach_intervals"] > 0 for r in returns)
            score["outside"] = sum(r["sensor_outside"] for r in subset)
            scores[sensor][arm] = score
            changes[sensor][arm] = _contrast(subset, groups["Rigid"][arm])
        effects[sensor] = _effects(arms)
    return dict(name=name, scores=scores, effects=effects, versus_rigid=changes)


def aggregate(plan, rows):
    floor = plan["identity"]["design"]["coverage_floor"]
    return [panel([r for r in rows if r["panel"] == p], p, floor) for p in PANELS]


def summary(plan, rows, checks, panels):
    fields = (
        "episodes",
        "returns",
        "clean",
        "wrong_stops",
        "wrong_s",
        "coverage",
        "precision",
        "seen",
        "recovered",
        "approached",
        "recovery_s",
        "identity_switches",
        "outside",
    )
    return dict(
        format=FORMAT,
        protocol=digest(plan),
        episodes=len(rows),
        comparisons=len(checks),
        swaps=sum(x["symmetric"] for x in checks),
        paired_histories=digest(checks),
        outcomes=digest([{k: v for k, v in r.items() if k != "angular_travel"} for r in rows]),
        results={
            p["name"]: {
                s: {a: {k: score[k] for k in fields} for a, score in group.items()}
                for s, group in p["scores"].items()
            }
            for p in panels
        },
    )
