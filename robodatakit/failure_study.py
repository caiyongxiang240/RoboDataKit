"""Test explanations for failed arrivals with matched, deterministic mobile trials."""

from __future__ import annotations

import csv
from itertools import product
import json
from math import isfinite
from pathlib import Path
import tempfile

from .failure_report import write_failure_report
from .scenario import SENSOR_HZ, Scenario, recover, run_scenario
from .scenario_diagnostics import first_differences, verify_trace
from .scenario_eval import CONTROLLERS, score_trace
from .scenario_faults import inject_outages
from .scenario_report import write_trace_report

PATTERNS = {"burst": (-1, 0, 1), "spaced": (-3, 0, 3)}


def _parse(plan):
    axes = ("distances_m", "lateral_m", "center_frames")
    if not isinstance(plan, dict) or set(plan) - {*axes, "sensor", "focus"}:
        raise ValueError("expected a failure study plan with known fields")
    for key in axes:
        values = plan.get(key)
        if (
            not isinstance(values, list)
            or not values
            or any(type(v) not in (int, float) or not isfinite(v) for v in values)
            or len(set(values)) != len(values)
        ):
            raise ValueError(f"{key} must be a nonempty list of distinct, finite numbers")
    if min(plan["distances_m"]) <= 0:
        raise ValueError("distances must be positive")
    last = int(Scenario().duration * SENSOR_HZ)
    if any(type(c) is not int or not 3 <= c <= last - 3 for c in plan["center_frames"]):
        raise ValueError(f"center frames must be integers between 3 and {last - 3}")
    sensor = plan.get("sensor", "both")
    if sensor not in ("rgb", "depth", "both"):
        raise ValueError("choose rgb, depth or both")
    focus = plan.get("focus", [plan[key][0] for key in axes])
    if (
        not isinstance(focus, list)
        or len(focus) != 3
        or type(focus[2]) is not int
        or any(type(v) not in (int, float) or v not in plan[k] for v, k in zip(focus, axes))
    ):
        raise ValueError(
            "focus must select a distance, lateral displacement and center frame in the plan"
        )
    return sensor, tuple(focus)


def _clamp(source, through, hold):
    """Copy decisions through one frame, then use the new world's observation history."""
    if through >= len(source["frames"]):
        raise ValueError("the source stopped before the final intervention frame")
    tape = tuple(row["action"] for row in source["frames"][: through + 1])

    def decide(observation, history):
        if len(history) < len(tape):
            return tape[len(history)]
        return recover(observation, history, hold=hold)

    return decide


def _check_masks(trace, indices, sensor):
    for channel in ("rgb", "depth"):
        actual = [i for i, row in enumerate(trace["frames"]) if row[channel + "_masked"]]
        expected = indices if sensor in (channel, "both") else []
        if actual != expected:
            raise ValueError(
                f"expected {channel} outages at {expected}, observed {actual}. Check stop time."
            )


def _outcome(trace, center, pattern):
    spec = trace["scenario"]
    score = score_trace(trace)
    return dict(
        distance_m=spec["distance"],
        lateral_m=spec["lateral"],
        controller=trace["controller"],
        center_s=None if center is None else center / SENSOR_HZ,
        pattern=pattern,
        frames_masked=sum(r["rgb_masked"] or r["depth_masked"] for r in trace["frames"]),
        losses=score["losses"],
        recoveries=score["recoveries"],
        unverified_stops=int(score["sensor_arrival"] and not score["verified_arrival"]),
        verified=int(score["verified_arrival"]),
        final_gap_m=round(score["final_distance_m"], 6),
        time_s=round(score["end_s"], 4),
        first_loss_s=round(score["events"][0]["lost_s"], 4) if score["events"] else None,
    )


def _totals(rows):
    return dict(
        trials=len(rows),
        verified=sum(r["verified"] for r in rows),
        any_loss=sum(r["losses"] > 0 for r in rows),
        unverified_stops=sum(r["unverified_stops"] for r in rows),
    )


def _summary(baseline, runs, pairs):
    groups = {}
    for controller, pattern in product(CONTROLLERS, ("clean", *PATTERNS)):
        group = [r for r in baseline if r["controller"] == controller and r["pattern"] == pattern]
        groups[f"{controller}/{pattern}"] = _totals(group)
    index = {row["id"]: row for row in runs}
    counts, changes = {}, {}
    for pair in pairs:
        a, b = index[pair["left"]], index[pair["right"]]
        key = pair["kind"]
        if key == "pattern":
            key += "/" + a["controller"]
        group = counts.setdefault(key, dict(both=0, left_only=0, right_only=0, neither=0))
        stages = changes.setdefault(key, dict.fromkeys(pair["differences"], 0))
        for stage, event in pair["differences"].items():
            stages[stage] += int(event is not None)
        if a["verified"] == b["verified"]:
            category = "both" if a["verified"] else "neither"
        else:
            category = "left_only" if a["verified"] else "right_only"
        group[category] += 1
    return dict(
        baseline_runs=len(baseline),
        intervention_runs=len(runs) - len(baseline),
        replay_checks=len(runs),
        baseline=groups,
        paired_arrivals=counts,
        changed_pairs_by_stage=changes,
    )


def _write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _collect(plan, stage, save_traces):
    sensor, focus = _parse(plan)
    baseline, runs, pairs, viewer = [], [], [], {}
    (stage / "traces").mkdir()

    def record(
        key, spec, controller, center=None, pattern="clean", *, limit=3, refresh=True, source=None
    ):
        indices = [] if center is None else [center + k for k in PATTERNS[pattern]]
        scene = inject_outages(spec, indices, sensor)
        policy = None if source is None else _clamp(source[1], indices[-1], spec.hold)
        trace = run_scenario(
            scene, policy, controller=controller, miss_limit=limit, refresh_heading=refresh
        )
        _check_masks(trace, indices, sensor)
        verify_trace(trace, policy="recover" if source is None else None)
        outcome = _outcome(trace, center, pattern)
        if refresh and limit == 3 and source is None:
            baseline.append(outcome)
        row = dict(
            outcome,
            id=key,
            sensor=sensor,
            center_frame=center,
            mask_frames=indices,
            miss_limit=limit,
            refresh_heading=refresh,
            mode="live" if source is None else "frozen",
        )
        if source is not None:
            row.update(source=source[0], frozen_through=indices[-1])
        featured = (spec.distance, spec.lateral) == focus[:2] and center in (None, focus[2])
        if featured:
            viewer[key] = trace
        if save_traces or featured:
            row["trace"] = f"traces/{key}.json"
            _write(stage / row["trace"], trace)
        runs.append(row)
        return key, trace

    def compare(kind, a, b):
        pair = dict(kind=kind, left=a[0], right=b[0], differences=first_differences(a[1], b[1]))
        if a[0] in viewer and b[0] in viewer:
            pair["replay"] = "replay.html"
        pairs.append(pair)

    for index, (distance, lateral) in enumerate(product(plan["distances_m"], plan["lateral_m"]), 1):
        scene = Scenario("approach_side", distance=distance, lateral=lateral)
        prefix = f"s{index:02d}"
        trials = {}
        for controller in CONTROLLERS:
            trials[controller, None, "clean"] = record(f"{prefix}-{controller}-clean", scene, controller)
            for center, pattern in product(plan["center_frames"], PATTERNS):
                key = f"{prefix}-f{center}-{controller}-{pattern}"
                trials[controller, center, pattern] = record(key, scene, controller, center, pattern)
        for center in plan["center_frames"]:
            for controller in CONTROLLERS:
                compare(
                    "pattern", trials[controller, center, "burst"], trials[controller, center, "spaced"]
                )
            burst = trials["fixed", center, "burst"]
            spaced = trials["fixed", center, "spaced"]
            for kind, change in (
                ("heading", {"refresh": False}),
                ("threshold", {"limit": 4}),
                ("actions", {"source": spaced}),
            ):
                variant = record(f"{burst[0]}-{kind}", scene, "fixed", center, "burst", **change)
                compare(kind, burst, variant)
        for (controller, center, pattern), trial in trials.items():
            if controller == "fixed":
                compare("controller", trial, trials["pursuit", center, pattern])

    pairs.sort(key=lambda p: "replay" not in p)
    summary = _summary(baseline, runs, pairs)
    report = dict(
        format="robodatakit.failure-study/1", plan=plan, summary=summary, runs=runs, comparisons=pairs
    )
    with (stage / "outage-results.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=baseline[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(baseline)
    _write(stage / "summary.json", summary)
    _write(stage / "report.json", report)
    write_trace_report(viewer, stage / "replay.html")
    write_failure_report(report, stage / "report.html")
    return report


def failure_study(plan, output, *, save_traces=False):
    """Publish a complete matched study only after every trial passes replay and mask checks."""
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"choose a new study directory ({output})")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        stage = Path(directory) / "study"
        stage.mkdir()
        report = _collect(plan, stage, save_traces)
        stage.rename(output)
    return report
