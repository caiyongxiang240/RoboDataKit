"""Compare steering controllers and instruction-conditioned policies on identical worlds."""

from __future__ import annotations

from dataclasses import asdict
from functools import partial
import json
from math import hypot
from pathlib import Path
from statistics import mean
import tempfile

from .scenario import GOAL, Scenario, recover, run_scenario
from .scenario_control import PursuitConfig
from .scenario_sensor import Camera, motion_id

TOLERANCE_M = 0.10
CONTROLLERS = ("fixed", "pursuit")


def _distance(row):
    x, y, _ = row["robot"]
    a, b, _ = row["person"]
    return hypot(x - a, y - b)


def score_trace(trace):
    """Use world geometry only after execution. Leave unresolved losses in the denominator."""
    rows = trace["frames"]
    if not rows:
        raise ValueError("cannot score an empty trajectory")
    events = []
    prev = None
    for row in rows:
        track = row["track_id"]
        if prev is not None and track is None:
            events.append(dict(lost_s=row["time"], track=prev, recovered_s=None, delay_s=None))
        elif prev is None and track is not None and events:
            event = events[-1]
            event.update(recovered_s=row["time"], delay_s=row["time"] - event["lost_s"], new_track=track)
        prev = track
    delays = [e["delay_s"] for e in events if e["delay_s"] is not None]
    distances = [_distance(r) for r in rows]
    arrived = trace["summary"]["success"]
    verified = (
        arrived and len(rows) >= 6 and all(abs(d - GOAL) <= TOLERANCE_M + 1e-9 for d in distances[-6:])
    )
    segment_lengths = [
        hypot(b["robot"][0] - a["robot"][0], b["robot"][1] - a["robot"][1])
        for a, b in zip(rows, rows[1:])
    ]
    return dict(
        sensor_arrival=arrived,
        verified_arrival=verified,
        end_s=rows[-1]["time"],
        final_distance_m=distances[-1],
        minimum_distance_m=min(distances),
        path_m=sum(segment_lengths),
        measurements=len(rows),
        policy_calls=sum("scores" not in r or r["scores"] is not None for r in rows),
        rgb_fraction=mean(int(r["rgb"]) for r in rows),
        depth_fraction=mean(int(r["depth"] is not None) for r in rows),
        tracked_fraction=mean(int(r["track_id"] is not None) for r in rows),
        losses=len(events),
        recoveries=len(delays),
        events=events,
        recovery_rate=len(delays) / len(events) if events else None,
        mean_recovery_s=mean(delays) if delays else None,
        first_action=rows[0]["action"],
        wander_fraction=mean(int(r["action"] == "wander") for r in rows),
    )


def _comparison(scenes, actor):
    pairs = {"both": 0, "fixed_only": 0, "pursuit_only": 0, "neither": 0}
    times = []
    totals = {}
    for ctrl in CONTROLLERS:
        scores = [case["runs"][actor + "-" + ctrl] for case in scenes]
        losses = sum(s["losses"] for s in scores)
        recovered = sum(s["recoveries"] for s in scores)
        verified = sum(s["verified_arrival"] for s in scores)
        totals[ctrl] = dict(
            trials=len(scores),
            verified=verified,
            verified_rate=verified / len(scores),
            unverified_stops=sum(s["sensor_arrival"] for s in scores) - verified,
            losses=losses,
            recoveries=recovered,
            recovery_rate=recovered / losses if losses else None,
        )
    for scene in scenes:
        a, b = (scene["runs"][actor + "-" + c] for c in CONTROLLERS)
        if a["verified_arrival"] and b["verified_arrival"]:
            pairs["both"] += 1
            times.append(b["end_s"] - a["end_s"])
        elif a["verified_arrival"]:
            pairs["fixed_only"] += 1
        elif b["verified_arrival"]:
            pairs["pursuit_only"] += 1
        else:
            pairs["neither"] += 1
    return dict(
        controllers=totals,
        paired_arrivals=pairs,
        mean_pursuit_minus_fixed_s=mean(times) if times else None,
    )


def _parse(plan):
    if (
        not isinstance(plan, dict)
        or set(plan) - {"scenes", "pursuit"}
        or not isinstance(plan.get("scenes"), list)
        or not plan["scenes"]
    ):
        raise ValueError("provide a nonempty scenes list and optional pursuit settings")
    if not isinstance(plan.get("pursuit", {}), dict):
        raise ValueError("expected pursuit settings as an object")
    tuning = PursuitConfig(**plan.get("pursuit", {}))
    cases = {}
    for item in plan["scenes"]:
        if not isinstance(item, dict) or "name" not in item or "case" not in item:
            raise ValueError("each scenario requires a name and case")
        options = dict(item)
        name = options.pop("name")
        if not isinstance(name, str) or not name.strip() or name.strip() in cases:
            raise ValueError("scenario names must be distinct and nonempty")
        cases[name.strip()] = Scenario(**options)
    return cases, tuning


def evaluate(plan, output, *, motion=None, camera=None, policy=None, decision_stride=1):
    """Publish aligned per-scene traces, a viewer and paired results as one new directory."""
    from .scenario_report import write_trace_report

    cases, tuning = _parse(plan)
    if (
        type(decision_stride) is not int
        or decision_stride < 1
        or (policy is None and decision_stride != 1)
    ):
        raise ValueError("decision stride must be positive and applies only to an activity adapter")
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError("choose a new scenario evaluation directory")
    camera = camera or Camera()
    report = dict(
        format="robodatakit.scenario-eval/1",
        goal_m=GOAL,
        tolerance_m=TOLERANCE_M,
        camera=asdict(camera),
        pursuit=asdict(tuning),
        motion_sha256=None if motion is None else motion_id(motion),
        scenes=[],
    )
    if policy is not None:
        from .vla_scenario import APPROACH, SURVEY, run_mobile

        report["policy"] = dict(
            backend=policy.report["backend"],
            version=policy.report["version"],
            seed=policy.report["seed"],
            decision_stride=decision_stride,
            approach=APPROACH,
            survey=SURVEY,
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "stage"
        stage.mkdir()
        for index, (name, spec) in enumerate(cases.items(), start=1):
            prefix = f"scene-{index:02d}"
            viewer = {}
            case = dict(name=name, scenario=asdict(spec), viewer=prefix + ".html", runs={})

            def record(key, label, trace):
                trace["scene_name"] = name
                filename = f"{prefix}-{key}.json"
                (stage / filename).write_text(
                    json.dumps(trace, allow_nan=False) + "\n", encoding="utf-8"
                )
                case["runs"][key] = dict(file=filename, **score_trace(trace))
                viewer[label] = trace

            for ctrl in CONTROLLERS:
                options = dict(
                    controller=ctrl,
                    motion=motion,
                    camera=camera,
                    tuning=tuning if ctrl == "pursuit" else None,
                )
                trace = run_scenario(spec, partial(recover, hold=spec.hold), **options)
                record("rule-" + ctrl, "Rule / " + ctrl, trace)
            if policy is not None:
                for task, instruction in (("approach", APPROACH), ("survey", SURVEY)):
                    for ctrl in CONTROLLERS:
                        trace = run_mobile(
                            policy,
                            instruction,
                            spec,
                            decision_stride=decision_stride,
                            controller=ctrl,
                            motion=motion,
                            camera=camera,
                            tuning=tuning if ctrl == "pursuit" else None,
                        )
                        record(task + "-" + ctrl, f"VLA {task} / {ctrl}", trace)
            write_trace_report(viewer, stage / case["viewer"])
            report["scenes"].append(case)
        report["rule"] = _comparison(report["scenes"], "rule")
        if policy is not None:
            report["approach"] = _comparison(report["scenes"], "approach")
            report["instruction_control"] = {}
            for ctrl in CONTROLLERS:
                pairs = [
                    (c["runs"]["approach-" + ctrl], c["runs"]["survey-" + ctrl])
                    for c in report["scenes"]
                ]
                report["instruction_control"][ctrl] = dict(
                    pairs=len(pairs),
                    changed_first_action=sum(a["first_action"] != b["first_action"] for a, b in pairs),
                    mean_survey_wander_fraction=mean(b["wander_fraction"] for _, b in pairs),
                )
        (stage / "report.json").write_text(
            json.dumps(report, allow_nan=False, indent=2) + "\n", encoding="utf-8"
        )
        stage.rename(output)
    return report
