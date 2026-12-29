"""Keep paired comparisons, machine timings and portable results on distinct denominators."""

from __future__ import annotations

from pathlib import Path
from statistics import mean

from . import active_analysis, active_plan
from .active_policy import ARMS
from .batch_store import digest
from .bench_engine import unpack
from .pair_report import Viewer
from .reports import write_standalone
from .scenario import SENSOR_HZ


def _group(rows):
    return {name: [r for r in rows if r["arm"] == name] for name in ARMS}


def _scores(rows):
    group = _group(rows)
    return {
        name: active_analysis.score(values, group["History"], group["Hold"])
        for name, values in group.items()
    }


def _replays(rows):
    records = [entry for row in rows for entry in row.get("replay", [])]
    return dict(
        episodes=len(records),
        calls=sum(r["calls"] for r in records),
        displacement_m=round(mean(r["displacement_m"] for r in records), 6),
        heading_rad=round(mean(r["heading_rad"] for r in records), 6),
    )


def aggregate(frozen, rows):
    primary = [r for r in rows if r["controller"] == "fixed" and r["delay"] == "zero"]
    grouped = _group(primary)
    conditions = []
    for controller, delay in active_plan.CONDITIONS:
        subset = [
            r
            for r in rows
            if r["controller"] == controller
            and r["delay"] == delay
            and (delay != "zero" or controller != "fixed" or "replay" in r)
        ]
        conditions.append(dict(controller=controller, delay=delay, scores=_scores(subset)))
    effects = {
        base: {
            arm: active_analysis.paired_effect(items, grouped[base]) for arm, items in grouped.items()
        }
        for base in ("Legacy timer", "Selected timer", "Active")
    }
    return dict(
        protocol=frozen["protocol"],
        arms=ARMS,
        fps=SENSOR_HZ,
        profile=frozen["profile"],
        selection=frozen["selection"],
        scores=_scores(primary),
        effects=effects,
        by_clear=[
            dict(frame=t, scores=_scores([r for r in primary if r["clear_frame"] == t]))
            for t in sorted({r["clear_frame"] for r in primary})
        ],
        by_side=[dict(side=s, scores=_scores([r for r in primary if r["side"] == s])) for s in (-1, 1)],
        replays={name: _replays(values) for name, values in grouped.items()},
        conditions=conditions,
    )


def portable(report, development, rows):
    """Compare fixed-delay outcomes across machines. Profiled delays follow the local processor."""

    def top(rule):
        item = report["selection"][rule]
        return dict(
            timer=item["timer"],
            informed=item["score"]["informed"],
            transitions=item["score"]["transitions"],
        )

    fields = (
        "pairs",
        "clean",
        "timely",
        "informed",
        "eligible",
        "wrong_ticks",
        "early",
        "avoidable",
        "direction_hits",
        "direction_predictions",
        "bearing_mae_rad",
        "brier",
        "rotation_rad",
    )
    stable = [r for r in rows if r["delay"] != "profile"]
    return dict(
        format=active_plan.FORMAT,
        protocol=report["protocol"],
        episodes=2 * (development + len(rows)),
        development_pairs=development,
        validation_pairs=len(rows),
        replays=sum(t["episodes"] for t in report["replays"].values()),
        legacy=top("legacy"),
        revised=top("revised"),
        scores={name: {k: stats[k] for k in fields} for name, stats in report["scores"].items()},
        fixed_delay_pairs=len(stable),
        outcomes=digest(stable),
    )


def _frames(viewer, task, future):
    run = unpack(task.path(future).read_bytes())
    frames = run["frames"]
    return [
        dict(
            image=item["view"],
            heading=f["pose"][2],
            action=f["action"],
            tracked=f["tracked"],
            turn=f["turn"],
            decision=f["decision"],
        )
        for f, item in zip(frames, viewer._frames(run, len(frames)))
    ]


def render(report, tasks, rows, output):
    """Illustrate both starting sides of the first scheduled diagnostic session."""
    viewer = Viewer()
    clips = {}
    fields = ("session", "side", "clear_frame", "delay_ms", "shirt", "turn")
    for task, row in zip(tasks, rows):
        if not task.compare_steering:
            continue
        case = task.case
        if clips and case["session"] != next(iter(clips.values()))["session"]:
            continue
        clip = clips.setdefault(
            case["side"], dict({k: case[k] for k in fields}, seed=task.seed, policies={})
        )
        policy = {
            k: row[k] for k in ("public_frame", "decision_frame", "swept_frame", "clean", "timely")
        }
        for future in ("return", "departure"):
            policy[future] = _frames(viewer, task, future)
        clip["policies"][task.arm] = policy
    payload = dict(report, clips=[clips[s] for s in (-1, 1)], views=viewer.views)
    write_standalone(payload, Path(__file__).parent, None, output, "active.html", "___ACTIVE_JSON___")
