"""Per-episode motion evidence. Counts refer to valid time windows, never axes."""

import numpy as np

from .trajectory import TrajectoryMonitor, _limits, _number


_RULES = {"joint_speed": "speed", "joint_acceleration": "acceleration", "action_jump": "action"}
_EXAMPLES = 8


def _peak_ratio(peak, limits):
    """Zero thresholds still flag violations, but a ratio is undefined there."""
    if peak is None or limits is None or (limits == 0).any():
        return None
    with np.errstate(over="ignore"):
        ratio = np.max(peak / limits)  # masked channels have limit +inf
    return float(ratio) if np.isfinite(ratio) else None


def inspect_motion(rows, info, config, tolerance=0.2):
    """Measure one dense list of rows. Missing or rejected slots must be None.

    Each hit counts one window, however many channels exceed their own limit.
    Example frame IDs refer to the right frame for speed/action and the middle
    frame for acceleration. Jerk uses the right of the two inner frame IDs.
    Idle examples are inclusive [first, last] pairs, with durations in seconds.
    """
    if not _number(tolerance) or not 0 <= tolerance <= 1:
        raise ValueError("tolerance must be between 0 and 1")
    if not isinstance(config, dict):
        raise ValueError("motion thresholds must be a JSON object")
    trajectory = dict(config)
    jerk_limits = _limits(
        trajectory.pop("max_jerk", None), info["features"]["observation.state"]["shape"][0], "max_jerk"
    )
    result = {k: dict(bad=0, total=0, examples=[]) for k in (*_RULES.values(), "jerk")}
    idle = result["idle"] = dict(total=0.0, bad=0.0, segments=0, examples=[])
    idle.update(eligible_seconds=0.0, eligible_windows=0)
    last_speed_slot, run_duration, run_length = None, 0.0, 0
    previous_a = None
    jerk_peak = None

    def hit(name, frame):
        stat = result[name]
        stat["bad"] += 1
        if len(stat["examples"]) < _EXAMPLES:
            stat["examples"].append(frame)

    def flag(rule, detail, **event):
        if rule == "stationary_segment":
            idle["segments"] += 1
            if len(idle["examples"]) < _EXAMPLES:
                idle["examples"].append([event["frame"], event["end_frame"]])
        else:
            hit(_RULES[rule], event["frame"])

    def measure(rule, sample, value):
        nonlocal previous_a, jerk_peak, last_speed_slot, run_duration, run_length
        k = sample.loc["slot"]
        if rule == "joint_speed":
            # Only an actually measured interval contributes to observed duration.
            dt = sample.t - rows[k - 1]["timestamp"]
            idle["total"] += dt
            if last_speed_slot != k - 1:
                run_duration, run_length = 0.0, 0
            minimum = trajectory.get("idle_seconds") or 0.0
            qualified = run_duration + 1e-6 >= minimum
            run_duration += dt
            run_length += 1
            if run_duration + 1e-6 >= minimum:
                idle["eligible_seconds"] += dt if qualified else run_duration
                idle["eligible_windows"] += 1 if qualified else run_length
            last_speed_slot = k
        if rule != "joint_acceleration":
            return
        # Acceleration centered at slot k used slots k-1, k and k+1. Consecutive
        # centers guarantee a connected, validated four-sample stencil.
        if previous_a is not None and previous_a[0] == k - 1:
            span = rows[k + 1]["timestamp"] - rows[k - 2]["timestamp"]
            jerk = 3.0 * (value - previous_a[1]) / span
            if not np.isfinite(jerk).all():
                raise ValueError("arithmetic overflow computing jerk")
            absolute = np.abs(jerk)
            jerk_peak = absolute if jerk_peak is None else np.maximum(jerk_peak, absolute)
            result["jerk"]["total"] += 1
            if jerk_limits is not None and np.any(absolute > jerk_limits):
                hit("jerk", sample.loc["frame"])
        previous_a = (k, value)

    monitor = TrajectoryMonitor(trajectory, info, tolerance, flag, on_measure=measure)
    for slot, row in enumerate(rows):
        if row is None:
            monitor.reset()
            previous_a = None
            continue
        monitor.push(
            row,
            dict(
                slot=slot,
                frame=row.get("frame_index", slot),
                episode=row.get("episode_index", 0),
                file="",
            ),
        )
    monitor.reset()  # Finalize an idle run ending at the last frame.

    for rule, name in _RULES.items():
        result[name]["total"] = monitor.counts[rule]
    for rule, name in [*_RULES.items(), ("jerk", "jerk")]:
        peak = jerk_peak if name == "jerk" else monitor.peaks[rule]
        limits = jerk_limits if name == "jerk" else monitor.limits[rule]
        result[name].update(
            enabled=limits is not None,
            peak_ratio=_peak_ratio(peak, limits),
            peak_abs=None if peak is None else peak.tolist(),
        )
    idle["enabled"] = monitor.idle is not None
    if idle["enabled"]:
        idle["bad"] = min(idle["total"], monitor.idle.total)
    return result
