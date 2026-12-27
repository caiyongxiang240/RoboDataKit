"""Reproduce a recorded mobile run and locate the first observable change at each stage."""

from math import isclose, isfinite

from .scenario import ACTIONS, MOTION_HZ, SENSOR_HZ, TRACE_FORMAT, Scenario, World, recover, survey
from .scenario_control import PursuitConfig
from .scenario_sensor import Camera

# Compare physical commands before the resulting pose. Steering labels can differ at rest.
_STAGES = {
    "sensor": ("rgb_masked", "depth_masked"),
    "perception": ("rgb", "depth", "depth_hits", "depth_coverage"),
    "track": ("track_id", "range_m", "bearing", "bearing_valid"),
    "policy": ("action", "scores"),
    "control": ("control.speed_m_s", "control.yaw_rate_rad_s"),
    "pose": ("robot",),
}


def _same(a, b):
    """Allow roundoff and JSON arrays. Keep flags distinct from numerical measurements."""
    if isinstance(a, (list, tuple)):
        return (
            isinstance(b, (list, tuple)) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
        )
    if type(a) in (int, float) and type(b) in (int, float):
        if type(a) is type(b) is int:
            return a == b
        return isfinite(a) and isfinite(b) and isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
    return type(a) is type(b) and a == b


def _check(expected, actual, path, optional=()):
    """Require every generated field, allowing independent annotations in the recording."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        for key, value in expected.items():
            if key not in actual:
                if key in optional:
                    continue
                raise ValueError(f"missing {path}.{key}")
            _check(value, actual[key], f"{path}.{key}", optional)
    elif not _same(expected, actual):
        raise ValueError(f"{path} mismatch (expected {expected!r}, recorded {actual!r})")


def _frames(trace):
    rows = trace.get("frames") if isinstance(trace, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected a nonempty trace with recorded frames")
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"expected a record at frame {i}")
        if not _same(i / SENSOR_HZ, row.get("time")):
            raise ValueError(f"invalid sensor time at frame {i}")
        if type(row.get("tick")) is not int or row["tick"] != i * MOTION_HZ // SENSOR_HZ:
            raise ValueError(f"invalid motion tick at frame {i}")
    return rows


def verify_trace(trace, *, motion=None, policy=None):
    """Replay actions by default, or regenerate decisions with the recover or survey rule.

    A measured gait requires the original residuals. Replay checks the physical episode
    conditional on its configuration and actions. It does not run a learned model.
    """
    if policy not in (None, "recover", "survey"):
        raise ValueError("choose recorded actions, recover or survey")
    rows = _frames(trace)
    tagged = any(key in trace for key in ("format", "miss_limit", "refresh_heading"))
    if tagged and trace.get("format") != TRACE_FORMAT:
        raise ValueError("missing or unknown scenario trace format")
    try:
        spec = Scenario(**trace["scenario"])
        tuning = trace.get("tuning")
        world = World(
            spec,
            motion=motion,
            camera=Camera(**trace["camera"]),
            controller=trace.get("controller", "fixed"),
            tuning=None if tuning is None else PursuitConfig(**tuning),
            miss_limit=trace.get("miss_limit", 3),
            refresh_heading=trace.get("refresh_heading", True),
        )
    except (KeyError, TypeError) as exc:
        raise ValueError(f"invalid trace configuration ({exc})") from exc
    if trace.get("motion_sha256") != world.motion_digest:
        raise ValueError("motion_sha256 mismatch. Supply the motion used to record this trace.")

    # Untagged v2.2 runs predate bearing validity and the recorded heading target.
    optional = set()
    if not tagged:
        optional.update(("bearing_valid", "heading_target_rad"))
        if "controller" not in trace:
            # Earlier fixed-heading runs stored the nearest depth only.
            optional.update(("control", "depth_hits", "depth_coverage", "rgb_masked", "depth_masked"))

    history = []
    for i, row in enumerate(rows):
        if world.done:
            raise ValueError(f"unexpected frame {i} after termination")
        obs = world.observation
        if policy == "recover":
            action = recover(obs, history, hold=spec.hold)
        elif policy == "survey":
            action = survey(obs, history)
        else:
            action = row.get("action")
        if action not in ACTIONS:
            raise ValueError(f"invalid action at frame {i}")
        world.step(action)
        _check(world.frames[-1], row, f"frame {i}", optional)
        if policy == "recover":
            history.append((obs, action))

    if not world.done:
        raise ValueError(f"trace ends before termination after {len(rows)} frames")
    replay = world.trace()
    _check(replay["summary"], trace.get("summary"), "summary")
    if tagged:
        metadata = {key: value for key, value in replay.items() if key not in ("frames", "summary")}
        _check(metadata, trace, "trace")
    return dict(verified=True, method=policy or "recorded_actions", frames=len(rows))


def _difference(index, field, left, right):
    def as_json(value):
        if isinstance(value, (tuple, list)):
            return [as_json(v) for v in value]
        if type(value) is float and not isfinite(value):
            raise ValueError(f"nonfinite {field} at frame {index}")
        return value

    return dict(
        frame=index, time_s=index / SENSOR_HZ, field=field, left=as_json(left), right=as_json(right)
    )


def first_differences(left, right):
    """Compare the shared clock, treating values within 1e-9 absolute or relative error as equal.

    Each stage reports its own first change. The first unpaired frame marks unequal
    termination. No pose or command is extrapolated beyond the last observation.
    """
    a, b = _frames(left), _frames(right)
    result = dict.fromkeys((*_STAGES, "termination"))
    for i, (first, second) in enumerate(zip(a, b)):
        for stage, fields in _STAGES.items():
            if result[stage] is not None:
                continue
            for field in fields:
                parent, _, key = field.rpartition(".")
                x = first.get(parent) if parent else first
                y = second.get(parent) if parent else second
                # Skip unavailable channels. A recorded null is a real observation of absence.
                if x is None or y is None or key not in x or key not in y:
                    continue
                if not _same(x[key], y[key]):
                    result[stage] = _difference(i, field, x[key], y[key])
                    break
    if len(a) != len(b):
        index = min(len(a), len(b))
        result["termination"] = _difference(index, "frame_present", index < len(a), index < len(b))
    else:
        x, y = left.get("summary", {}).get("success"), right.get("summary", {}).get("success")
        if type(x) is not bool or type(y) is not bool:
            raise ValueError("expected a Boolean summary.success for each run")
        if x != y:
            result["termination"] = _difference(len(a) - 1, "summary.success", x, y)
    return result
