"""Build paired contrasts without counting a shared baseline as a new replicate."""

from __future__ import annotations

from statistics import mean, median

from .memory_replay import CONTROLLERS, SCENES, rollout


def aggregate(rows):
    """Score approach opportunities and permanent departures separately."""
    present = [r for r in rows if r["scene"] != "departure"]
    absent = [r for r in rows if r["scene"] == "departure"]
    ages = [r["age_ms"] for r in present if r["age_ms"] is not None]
    return dict(
        trials=len(present),
        verified=sum(r["verified"] for r in present),
        timeouts=sum(r["outcome"] == "timeout" for r in present),
        wrong_person=sum(r["outcome"] == "wrong_person" for r in present),
        false_stop=sum(r["outcome"] == "false_stop" for r in present),
        errors=sum(r["wrong_switches"] > 0 for r in present),
        age_ms=round(mean(ages), 3) if ages else None,
        **{
            key: sum(r[key] for r in present)
            for key in (
                "calls",
                "skipped",
                "switches",
                "wrong_switches",
                "disagree_frames",
                "frames",
                "losses",
                "recovered",
                "unresolved",
            )
        },
        departures=len(absent),
        departure_stops=sum(r["outcome"] != "timeout" for r in absent),
        departure_distractor_commands=sum(r["distractor_commands"] for r in absent),
    )


def results(rows, profiles):
    """Pool distinct runs across seeds. Show a median of the individual calibration percentiles."""
    totals = []
    for method in dict.fromkeys(r["method"] for r in rows):
        if method == "smolvla_masked":
            continue
        group = [r for r in rows if r["method"] == method and r["clock"] == "equal"]
        times = [p["calibration"]["p95_ms"] for p in profiles if p["method"] == method]
        totals.append(dict(method=method, p95_ms=median(times), **aggregate(group)))
    return totals


def contrast(left, right):
    """Compare the common observation horizon and retain both final outcomes."""
    a, b = left["frames"], right["frames"]
    stop = min(len(a), len(b)) - 1

    def first(keys):
        return next((i for i, (x, y) in enumerate(zip(a, b)) if any(x[k] != y[k] for k in keys)), None)

    return dict(
        before=left["path"],
        after=right["path"],
        outcomes=[left["outcome"], right["outcome"]],
        last_shared_frame=stop,
        gaps_m=[a[stop]["gap_m"], b[stop]["gap_m"]],
        first_observation=first(["view_sha256", "state"]),
        first_proposal=first(["proposal"]),
        first_action=first(["action"]),
        first_motion=next(
            (
                i
                for i, (x, y) in enumerate(zip(a, b))
                if any(abs(u - v) > 1e-9 for u, v in zip(x["pose"], y["pose"]))
            ),
            None,
        ),
    )


def interventions(equal):
    """Cross controllers in both directions. Include an unperturbed replay as a control."""
    for scene in SCENES:
        for source, dest in (CONTROLLERS, CONTROLLERS[::-1]):
            yield "controller", equal[scene, source], equal[scene, dest]
    for src, dst in (
        ("clear", "clear"),
        ("clear", "outage"),
        ("crossing", "brief"),
        ("crossing", "extended"),
    ):
        for control in CONTROLLERS:
            yield "visibility", equal[src, control], equal[dst, control]


def freeze(source, destination):
    """Replay only applied labels. The new controller always observes its own world."""
    tape = [f["action"] for f in source["frames"]]
    frozen = rollout(destination["scene"], destination["controller"], None, tape=tape)
    frozen.update(method=source["method"], seed=source["seed"], clock="frozen", source=source["path"])
    return frozen
