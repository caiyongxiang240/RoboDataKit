"""Measure response times and verified arrivals on the v2.3 outage grid."""

from __future__ import annotations

from collections import defaultdict
import csv
from dataclasses import asdict
from itertools import product
import json
from math import ceil
from pathlib import Path
import tempfile

from .failure_study import PATTERNS, _parse
from .latency_report import write_latency_report
from .scenario import SENSOR_HZ, Scenario
from .scenario_async import run_latency
from .scenario_capture import load_motion
from .scenario_eval import CONTROLLERS
from .scenario_faults import inject_outages
from .scenario_sensor import Camera
from .scenario_timing import Timing


def _ms(ticks, hz):
    return None if ticks is None else round(1000 * ticks / hz, 3)


def _p95(values):
    """Use the nearest rank across all applied commands, without averaging trial percentiles."""
    return sorted(values)[ceil(0.95 * len(values)) - 1] if values else None


def _selected(trace, decision):
    return {c: trace["packets"][c][decision[c]] for c in ("rgb", "depth") if decision[c] is not None}


def _measure(trace, focus):
    hz = trace["hz"]
    latency, ages, timeline = [], [], []
    late = 0
    for d in trace["decisions"]:
        inputs = _selected(trace, d)
        elapsed = age = None
        if d["apply"] is not None:
            elapsed = d["apply"] - d["start"]
            age = d["apply"] - min(v["capture"] for v in inputs.values())
            latency.append(_ms(elapsed, hz))
            ages.append(_ms(age, hz))
        overdue = elapsed is not None and elapsed * 1000 > trace["timing"]["deadline_ms"] * hz
        late += int(overdue)
        if focus:
            row = {key: d[key] for key in ("action", "status", "track_id", "range_m")}
            row.update({k + "_ms": _ms(d[k], hz) for k in ("start", "complete", "due", "apply")})
            row.update(age_ms=_ms(age, hz), late=overdue, rgb=None, depth=None)
            for name, packet in inputs.items():
                row[name] = dict(
                    capture_ms=_ms(packet["capture"], hz),
                    available_ms=_ms(packet["available"], hz),
                    status=packet["status"],
                )
            timeline.append(row)
    summary = trace["summary"]
    counts = dict(
        verified=int(summary["verified"]),
        unverified_stops=int(summary["sensor_arrival"] and not summary["verified"]),
        losses=summary["losses"],
        applied_commands=len(latency),
        late_commands=late,
        expired_commands=sum(r["status"] == "expired" for r in trace["decisions"]),
        pending_commands=sum(r["status"] == "pending" for r in trace["decisions"]),
        skipped_decisions=len(trace["skipped"]),
        busy_skips=sum(s["reason"] == "busy" for s in trace["skipped"]),
        out_of_order=sum(
            p["accepted"] is False for packets in trace["packets"].values() for p in packets
        ),
    )
    return counts, latency, ages, timeline


def _baseline(trace, controller, distance, lateral, center, pattern, indices, sensor):
    """Keep the original CSV column order and rounding for a direct comparison."""
    for channel, packets in trace["packets"].items():
        expected = indices if sensor in (channel, "both") else []
        if [i for i, p in enumerate(packets) if p["masked"]] != expected:
            raise ValueError("a baseline run ended before the requested outage")
    summary = trace["summary"]
    rows = trace["decisions"]
    lost = next(
        (
            b["start"]
            for a, b in zip(rows, rows[1:])
            if a["track_id"] is not None and b["track_id"] is None
        ),
        None,
    )
    return dict(
        distance_m=distance,
        lateral_m=lateral,
        controller=controller,
        center_s=center,
        pattern=pattern,
        frames_masked=len(indices),
        losses=summary["losses"],
        recoveries=summary["recoveries"],
        unverified_stops=int(summary["sensor_arrival"] and not summary["verified"]),
        verified=int(summary["verified"]),
        final_gap_m=round(summary["final_gap_m"], 6),
        time_s=round(summary["end"] / trace["hz"], 4),
        first_loss_s=round(lost / trace["hz"], 4) if lost is not None else None,
    )


def _profiles(settings):
    if not isinstance(settings, dict):
        raise ValueError("expected a JSON object of named timing profiles")
    profiles = {"Baseline": Timing()}
    for name, params in settings.items():
        if (
            not isinstance(name, str)
            or not name.strip()
            or name in profiles
            or not isinstance(params, dict)
        ):
            raise ValueError("choose a distinct profile name. Baseline is reserved.")
        try:
            profiles[name] = Timing(**params)
        except TypeError as exc:
            raise ValueError(f"invalid timing profile {name}: {exc}") from exc
    return profiles


def _save(path, value):
    path.write_text(json.dumps(value, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")


def _collect(plan, profiles, camera, motion, stage, save_traces):
    sensor, focus = _parse(plan)
    summaries, runs, featured, baseline = {}, [], [], []
    delays, ages = defaultdict(list), defaultdict(list)
    (stage / "traces").mkdir()
    schedules = [(None, "clean"), *product(plan["center_frames"], PATTERNS)]
    for i, (distance, lateral) in enumerate(product(plan["distances_m"], plan["lateral_m"]), 1):
        spec = Scenario("approach_side", distance=distance, lateral=lateral)
        for controller, (frame, pattern) in product(CONTROLLERS, schedules):
            center = None if frame is None else frame / SENSOR_HZ
            indices = [] if frame is None else [frame + offset for offset in PATTERNS[pattern]]
            scene = inject_outages(spec, indices, sensor)
            example = (distance, lateral) == focus[:2] and frame in (None, focus[2])
            case = f"s{i:02d}" + ("" if frame is None else f"-f{frame}") + f"-{controller}-{pattern}"
            for n, (name, timing) in enumerate(profiles.items()):
                trace = run_latency(scene, timing, controller=controller, camera=camera, motion=motion)
                counts, elapsed, age, timeline = _measure(trace, example)
                if name == "Baseline":
                    baseline.append(
                        _baseline(trace, controller, distance, lateral, center, pattern, indices, sensor)
                    )
                    reference = counts["verified"]
                counts["verified_gain"] = int(counts["verified"] > reference)
                counts["verified_loss"] = int(counts["verified"] < reference)
                key = name, controller
                group = summaries.setdefault(key, dict(profile=name, controller=controller, trials=0))
                group["trials"] += 1
                for field, value in counts.items():
                    group[field] = group.get(field, 0) + value
                delays[key].extend(elapsed)
                ages[key].extend(age)
                row = dict(
                    case=case,
                    profile=name,
                    controller=controller,
                    pattern=pattern,
                    distance_m=distance,
                    lateral_m=lateral,
                    center_s=center,
                    final_gap_m=round(trace["summary"]["final_gap_m"], 6),
                    end_ms=_ms(trace["summary"]["end"], trace["hz"]),
                    p95_age_ms=_p95(age),
                    p95_latency_ms=_p95(elapsed),
                    **counts,
                )
                if example or save_traces:
                    row["trace"] = f"traces/p{n:02d}-{case}.json"
                    _save(stage / row["trace"], trace)
                if example:
                    featured.append(dict(row, decisions=timeline))
                runs.append(row)
    for key, group in summaries.items():
        group.update(p95_latency_ms=_p95(delays[key]), p95_age_ms=_p95(ages[key]))
    with (stage / "baseline.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=baseline[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(baseline)
    return list(summaries.values()), runs, featured


def latency_study(plan, settings, output, *, camera=None, motion_path=None, save_traces=False):
    """Publish matched outcomes and the focused decision timelines as a single directory."""
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"choose a new study directory ({output})")
    profiles = _profiles(settings)
    camera = Camera() if camera is None else camera
    motion, raw, metadata = load_motion(motion_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        stage = Path(directory) / "study"
        stage.mkdir()
        if raw is not None:
            (stage / "motion.csv").write_bytes(raw)
        summary, runs, focus = _collect(plan, profiles, camera, motion, stage, save_traces)
        report = dict(
            format="robodatakit.latency-study/1",
            plan=plan,
            camera=asdict(camera),
            motion=metadata,
            profiles={name: asdict(t) for name, t in profiles.items()},
            summary=summary,
            runs=runs,
            focus=focus,
        )
        _save(stage / "report.json", report)
        (stage / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        write_latency_report(report, stage / "report.html")
        stage.rename(output)
    return report
