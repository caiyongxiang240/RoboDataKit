"""Score tracking, decisions and physical outcomes after the policy has finished."""

from __future__ import annotations

from collections import Counter
from itertools import groupby
from statistics import mean

from .active_analysis import calibration
from .reid_plan import APPEARANCES, CLEAR, GEOMETRIES, HIDE, METHODS, POLICIES
from .scenario import SENSOR_HZ
from .reid_scene import OFFSETS


def diagnostic(frame):
    """Explain the observed failure stage without treating a hidden target as a detector miss."""
    if frame["actor"] == 2:
        if frame["action"] == "approach":
            return "The robot approaches the other person."
        return "The selector identifies the other person as the target."
    if not frame["visible"]:
        return "The enrolled person is outside the visible image."
    if 1 not in frame["labels"]:
        return "The target is visible but has no matching detection."
    if frame["chosen"] is None:
        return "The selector declines a visible target."
    if not frame["correct"]:
        return "The selected box has no clear owner."
    if frame["action"] != "approach":
        return "The target is identified while the robot waits or scans."
    return "The robot approaches the enrolled person."


def measure(run):
    frames = run["frames"]
    case = run["case"]
    returning = run["future"] == "return"
    after = frames[HIDE:]
    opportunities = [f for f in after if f["candidates"]]
    accepted = [f for f in opportunities if f["chosen"] is not None]
    bound = [f["actor"] for f in frames if f["actor"] in (1, 2)]
    switches = sum(x != y for x, y in zip(bound, bound[1:]))
    wrong = [f["actor"] == 2 and f["action"] == "approach" for f in frames]
    recovery = next((i for i, f in enumerate(frames[CLEAR:]) if f["correct"]), None)
    first = next((f["actor"] for f in frames[CLEAR:] if f["chosen"] is not None), None)
    outcome = run["outcome"]
    # Preserve a compact reliability histogram. The confidence is for the best person,
    # even when the unmatched alternative or the confirmation rule prevents acceptance.
    reliability = Counter()
    for f in opportunities:
        best = f["best"]
        reliability[round(f["candidates"][best]["confidence"], 6), int(f["labels"][best] == 1)] += 1
    return dict(
        case=case,
        future=run["future"],
        **run["setting"],
        frames=len(frames),
        outcome=outcome,
        clean=returning and outcome == "verified" and not any(wrong),
        wrong_ticks=sum(wrong),
        wrong_intervals=sum(wrong[:-1]),
        accepted=len(accepted),
        opportunities=len(opportunities),
        correct=sum(f["correct"] for f in accepted),
        rejected_correct=sum(1 in f["labels"] and f["chosen"] is None for f in after),
        detected=sum(1 in f["labels"] for f in after),
        visible=sum(f["visible"] for f in after),
        missed_detections=sum(f["visible"] and 1 not in f["labels"] for f in after),
        identity_switches=switches,
        first_wrong=first == 2,
        recovery_frames=recovery,
        early_turn=any(f["action"] == "wander" and f["chosen"] is None for f in frames[HIDE:CLEAR]),
        angular_travel=round(
            sum(
                abs(a["pose"][2] - b["pose"][2])
                for a, b in zip(after, after[1:])
                if a["action"] == "wander"
            ),
            6,
        ),
        reliability=[[p, y, n] for (p, y), n in sorted(reliability.items())],
    )


def score(rows, floor):
    """Pool frame counts within a panel. Retain episode denominators for all outcomes."""
    if not rows:
        raise ValueError("empty identity panel")

    def total(key):
        return sum(r[key] for r in rows)

    returns = sum(r["future"] == "return" for r in rows)
    accepted, opportunities = total("accepted"), total("opportunities")
    coverage = accepted / opportunities if opportunities else 0.0
    arrivals = sum(r["future"] == "return" and r["outcome"] == "verified" for r in rows)
    recovery = [r["recovery_frames"] for r in rows if r["recovery_frames"] is not None]
    return dict(
        episodes=len(rows),
        returns=returns,
        arrivals=arrivals,
        clean=total("clean"),
        missed=returns - arrivals,
        wrong_stops=sum(r["outcome"] == "wrong_person" for r in rows),
        false_stops=sum(r["outcome"] == "false_stop" for r in rows),
        wrong_s=round(total("wrong_intervals") / SENSOR_HZ, 6),
        wrong_ticks=total("wrong_ticks"),
        accepted=accepted,
        opportunities=opportunities,
        correct=total("correct"),
        coverage=round(coverage, 6),
        eligible=coverage >= floor,
        precision=round(total("correct") / accepted, 6) if accepted else None,
        rejected_correct=total("rejected_correct"),
        detected=total("detected"),
        visible=total("visible"),
        missed_detections=total("missed_detections"),
        recovered=len(recovery),
        recovery_s=round(mean(recovery) / SENSOR_HZ, 6) if recovery else None,
        first_wrong=total("first_wrong"),
        identity_switches=total("identity_switches"),
        early_turns=total("early_turn"),
        rotation_rad=round(total("angular_travel") / len(rows), 6),
    )


def _aligned(rows):
    index = {}
    for row in rows:
        c = row["case"]
        key = (
            c["session"],
            c["geometry"],
            c["appearance"],
            c["assignment"],
            c.get("offset_m"),
            row["future"],
        )
        if key in index:
            raise ValueError("duplicate identity episode")
        index[key] = row
    return index


def paired(treatment, control):
    a, b = _aligned(treatment), _aligned(control)
    if not a or a.keys() != b.keys() or any(a[k]["case"] != b[k]["case"] for k in a):
        raise ValueError("the two selectors must face the same identity challenges")
    effects = []
    for session, ids in groupby(sorted(a), key=lambda k: k[0]):
        keys = list(ids)
        effects.append(
            dict(
                session=session,
                episodes=len(keys),
                gains=sum(a[k]["clean"] and not b[k]["clean"] for k in keys),
                losses=sum(b[k]["clean"] and not a[k]["clean"] for k in keys),
                wrong_intervals=sum(a[k]["wrong_intervals"] - b[k]["wrong_intervals"] for k in keys),
            )
        )
    return effects


def _panel(rows, design, geometries):
    level, floor = design["threshold"], design["coverage_floor"]
    primary = [r for r in rows if r["threshold"] == level]

    def scores(panel):
        return {
            policy: {
                arm: score([r for r in panel if r["policy"] == policy and r["arm"] == arm], floor)
                for arm in METHODS
            }
            for policy in POLICIES
        }

    curves, effects, reliability = {}, {}, {}
    for policy in POLICIES:
        group = [r for r in rows if r["policy"] == policy]

        def arm_rows(arm, threshold=level):
            return [r for r in group if r["arm"] == arm and r["threshold"] == threshold]

        curves[policy] = [
            dict(threshold=t, **score(arm_rows("Observe", t), floor)) for t in design["thresholds"]
        ]
        observed = arm_rows("Observe")
        effects[policy] = {arm: paired(observed, arm_rows(arm)) for arm in METHODS}
        samples = [(p, y) for r in observed for p, y, n in r["reliability"] for _ in range(n)]
        bins, brier = calibration(samples)
        reliability[policy] = dict(bins=bins, brier=brier, count=len(samples))
    return dict(
        fps=SENSOR_HZ,
        hide=HIDE,
        clear=CLEAR,
        threshold=level,
        coverage_floor=floor,
        policies=POLICIES,
        arms=list(METHODS),
        scores=scores(primary),
        curves=curves,
        effects=effects,
        reliability=reliability,
        by_geometry={g: scores([r for r in primary if r["case"]["geometry"] == g]) for g in geometries},
        by_appearance={
            a: scores(
                [
                    r
                    for r in primary
                    if r["case"]["geometry"] != "symmetric" and r["case"]["appearance"] == a
                ]
            )
            for a in APPEARANCES
        },
        by_offset={str(x): scores([r for r in primary if r["case"]["offset_m"] == x]) for x in OFFSETS}
        if "decoy" in geometries
        else {},
        by_future={f: scores([r for r in primary if r["future"] == f]) for f in ("return", "departure")},
    )


def aggregate(rows, design):
    primary = [r for r in rows if r["case"]["geometry"] != "decoy"]
    stress = [r for r in rows if r["case"]["geometry"] == "decoy"]
    return dict(_panel(primary, design, GEOMETRIES), stress=_panel(stress, design, ("decoy",)))
