"""Compare paired outcomes, forecast quality and the motion spent acquiring evidence."""

from __future__ import annotations

from collections import Counter
from math import atan2, hypot, pi, remainder
from statistics import mean

from . import active_engine, search_policy
from .bench_events import searches
from .pair_world import HIDE_FRAME, rig
from .scenario import SENSOR_HZ


def _travel(frames):
    angles = [
        abs(b["pose"][2] - a["pose"][2])
        for a, b in zip(frames, frames[1:])
        if not a["tracked"] and a["action"] == "wander"
    ]
    return len(angles), sum(angles)


def _forecasts(run):
    """Use only forecasts in the first uninterrupted loss. Labels enter after inference."""
    missing = False
    for i, frame in enumerate(run["frames"]):
        if frame["tracked"] and missing:
            break
        decision = frame["decision"]
        memory = decision and decision["memory"]
        if memory and not memory["visible"]:
            missing = True
            yield i, memory


def _direction(left, case):
    for i, m in _forecasts(left):
        if m["age_s"] < 1.0 or abs(m["velocity_m_s"]) < 1e-6:
            continue
        f = left["frames"][i]
        target = f["target"]
        later = rig(case, "return").crossing.actors(f["t"] + 1)[0]
        dy = later[1] - target[1]
        if abs(dy) < 1e-6:
            continue
        # The estimate is expressed relative to the latest delivered camera pose.
        x, y, yaw = left["frames"][f["source"]["rgb"]["index"]]["pose"]
        actual = atan2(target[1] - y, target[0] - x) - yaw
        return bool(dy * m["velocity_m_s"] > 0), abs(remainder(actual - m["bearing_rad"], 2 * pi))
    return None, None


def measure(case, seed, left, right):
    observed = active_engine.compare(left, right)
    a, b = active_engine.audit(left), active_engine.audit(right)
    if left["job"]["pair"] != case or left["job"]["policy"]["seed"] != seed:
        raise ValueError("unexpected active pair or checkpoint")
    public = observed["public_frame"]
    swept = b["swept_frame"]
    horizon = int(rig(case, "departure").spec.duration * SENSOR_HZ)
    predictions = [
        (m["return_probability"], label)
        for run, label in ((left, 1), (right, 0))
        for _, m in _forecasts(run)
    ]
    direction, error = _direction(left, case)
    travel = [_travel(run["frames"]) for run in (left, right)]
    return dict(
        case=case["id"],
        session=case["session"],
        family=case["family"],
        seed=seed,
        side=case["side"],
        clear_frame=case["clear_frame"],
        delay_ms=case["delay_ms"],
        public_frame=public,
        decision_frame=observed["decision_frame"],
        return_outcome=a["outcome"],
        departure_outcome=b["outcome"],
        return_expired=a["expired"],
        departure_expired=b["expired"],
        clean=not a["failed"],
        wrong_ticks=a["wrong_commands"] + b["wrong_commands"],
        exposure_frames=round((a["wrong_seconds"] + b["wrong_seconds"]) * SENSOR_HZ),
        swept_frame=swept,
        timely=swept is not None and swept <= HIDE_FRAME + 4 * SENSOR_HZ,
        latency_frames=(horizon if swept is None else swept) - HIDE_FRAME,
        requested_frame=b["requested_frame"],
        applied_frame=b["applied_frame"],
        transitions=sum(
            u["action"] != v["action"]
            for run in (left, right)
            for u, v in zip(run["frames"], run["frames"][1:])
        ),
        early=any(
            HIDE_FRAME <= r["search_start"] < (public if public is not None else horizon)
            for r in searches(left)
        ),
        search_frames=sum(t for t, _ in travel),
        rotation_rad=round(sum(d for _, d in travel), 8),
        direction=direction,
        error_rad=None if error is None else round(error, 7),
        forecasts=predictions,
    )


def calibration(predictions):
    """Keep empty bins out of the report. Each forecast belongs to exactly one bin."""
    table = []
    for i in range(5):
        group = [(p, t) for p, t in predictions if min(int(p * 5), 4) == i]
        if group:
            table.append(
                dict(
                    low=i / 5,
                    high=(i + 1) / 5,
                    count=len(group),
                    probability=round(mean(p for p, _ in group), 6),
                    observed=round(mean(t for _, t in group), 6),
                )
            )
    brier = round(mean((p - t) ** 2 for p, t in predictions), 6) if predictions else None
    return table, brier


def _matched(rows, controls):
    current, baseline = search_policy._index(rows), search_policy._index(controls)
    if current.keys() != baseline.keys() or any(
        current[key]["session"] != baseline[key]["session"] for key in current
    ):
        raise ValueError("expected matched controls from the same sessions")
    return baseline


def score(rows, history, hold=None):
    s = search_policy.score(rows, history)
    if hold is not None:
        lookup = _matched(rows, hold)
        avoidable = sum(r["early"] and lookup[r["case"], r["seed"]]["clean"] for r in rows)
    else:
        avoidable = None
    bins, brier = calibration([item for r in rows for item in r["forecasts"]])
    forecasts = [r for r in rows if r["direction"] is not None]
    return dict(
        s,
        informed=sum(r["decision_frame"] is not None for r in rows),
        early=sum(r["early"] for r in rows),
        avoidable=avoidable,
        rotation_rad=round(mean(r["rotation_rad"] for r in rows) / 2, 6),
        search_s=round(mean(r["search_frames"] for r in rows) / (2 * SENSOR_HZ), 6),
        direction_hits=sum(r["direction"] for r in forecasts),
        direction_predictions=len(forecasts),
        bearing_mae_rad=round(mean(r["error_rad"] for r in forecasts), 6) if forecasts else None,
        requested=sum(r["requested_frame"] is not None for r in rows),
        applied=sum(r["applied_frame"] is not None for r in rows),
        swept=sum(r["swept_frame"] is not None for r in rows),
        sweep_by_second=[
            sum(r["swept_frame"] is not None and r["latency_frames"] <= n * SENSOR_HZ for r in rows)
            for n in range(1, 6)
        ],
        calibration=bins,
        brier=brier,
    )


def rank(s):
    *prior, changes = search_policy.rank(s)
    return (*prior, -s["informed"], changes)


def select(history, grid):
    """Compare two predeclared rankings over the same grid before opening validation."""
    candidates = [
        dict(timer=[t["wait_calls"], t["scan_calls"], t["pause_calls"]], score=score(rows, history))
        for t, rows in grid
    ]
    valid = [item for item in candidates if item["score"]["eligible"]]
    if not valid:
        raise ValueError("no feasible development timer")
    return dict(
        legacy=min(valid, key=lambda r: search_policy.rank(r["score"])),
        revised=min(valid, key=lambda r: rank(r["score"])),
        grid=candidates,
    )


def paired_effect(rows, reference):
    """Report the sign and size of the paired change within each independent session."""
    baseline = _matched(rows, reference)
    counts = Counter()
    gains = Counter()
    losses = Counter()
    for r in rows:
        ref = baseline[r["case"], r["seed"]]
        counts[r["session"]] += 1
        gains[r["session"]] += int(r["clean"] and not ref["clean"])
        losses[r["session"]] += int(ref["clean"] and not r["clean"])
    return [
        dict(
            session=key,
            pairs=n,
            gains=gains[key],
            losses=losses[key],
            delta=(gains[key] - losses[key]) / n,
        )
        for key, n in sorted(counts.items())
    ]


def steering(run):
    """Replay the same activities with pursuit. Compare only the shared physical horizon."""
    counter = active_engine.replay(run, "pursuit")
    active_engine.audit(counter, source=run)
    n = min(len(run["frames"]), len(counter["frames"]))
    u, v = run["frames"][n - 1]["pose"], counter["frames"][n - 1]["pose"]
    return dict(
        frames=n,
        calls=sum(f["decision"] is not None for f in run["frames"][:n]),
        displacement_m=round(hypot(u[0] - v[0], u[1] - v[1]), 6),
        heading_rad=round(abs(u[2] - v[2]), 6),
    )
