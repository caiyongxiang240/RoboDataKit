"""Map all trajectory flags to stable, frame-addressed replay events."""

from copy import deepcopy
from hashlib import sha256
import json

from .audit import finite, natural


# Bump when rule semantics or the interpretation of saved reviews changes.
RULE_VERSION = "robodatakit-trajectory-review-v1"
RULES = {"joint_speed", "joint_acceleration", "action_jump", "stationary_segment"}


def _run_id(data, config):
    # An allowlist keeps display settings, JPEG bytes and filesystem paths out.
    fields = (
        "episode",
        "fps",
        "tolerance",
        "global_start",
        "missing_rows",
        "frames",
        "times",
        "axes",
        "action_axes",
        "q",
        "v",
        "a",
        "u",
        "du",
    )
    traces = {name: data[name] for name in fields if name in data}
    cameras = []
    for camera in data.get("cameras", []):
        if not camera.get("source_id"):
            raise ValueError("review requires the source_id of each video shard")
        view = {k: camera[k] for k in ("key", "source_id", "start", "stop", "pts")}
        view["limit_ms"] = camera.get("limit_ms")
        cameras.append(view)
    cameras.sort(key=lambda c: c["key"])
    identity = dict(version=RULE_VERSION, traces=traces, config=config, cameras=cameras)
    payload = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(payload.encode("utf-8")).hexdigest()


def _slots(data):
    frames, times = data["frames"], data["times"]
    if len(frames) != len(times):
        raise ValueError("frames and times must have the same length")
    slots = {}
    for i, (frame, t) in enumerate(zip(frames, times)):
        if not natural(frame) or (i and frame <= frames[i - 1]):
            raise ValueError("frame indices must be strictly increasing nonnegative integers")
        if not finite(t) or t < 0 or (i and t <= times[i - 1]):
            raise ValueError("timestamps must be finite, nonnegative and strictly increasing")
        slots[frame] = i
    return slots


def _location(flag, episode, slots):
    rule, frame = flag["rule"], flag["frame"]
    if rule not in RULES or not natural(flag.get("episode")) or flag["episode"] != episode:
        raise ValueError("unexpected rule or episode in trajectory flag")
    end = flag.get("end_frame") if rule == "stationary_segment" else frame
    if not natural(frame) or not natural(end) or frame not in slots or end not in slots:
        raise ValueError("event endpoint missing from replay")
    left, right = slots[frame], slots[end]
    start_slot, end_slot = flag.get("slot"), flag.get("end_slot", right)
    if not natural(start_slot) or not natural(end_slot) or (start_slot, end_slot) != (left, right):
        raise ValueError("event slot disagrees with frame index")
    if right < left or end - frame != right - left:
        raise ValueError("event interval is reversed or crosses a missing frame")
    return left, right, rule


def _measurements(flag, config, names):
    axes = flag["axes"]
    if not axes or any(not natural(i) or i >= len(names) for i in axes):
        raise ValueError("invalid trajectory event axis")
    if flag["rule"] == "stationary_segment":
        values = flag["span"]
        spec = config["idle_range"]
        limits = [spec[i] if isinstance(spec, list) else spec for i in axes]
    else:
        values, limits = flag["values"], flag["limits"]
    if len(axes) != len(values) or len(axes) != len(limits):
        raise ValueError("event axes, values and limits must have the same length")
    for axis, value, limit in zip(axes, values, limits):
        if not finite(value) or not finite(limit) or limit < 0:
            raise ValueError("expected finite event value and active nonnegative limit")
        yield axis, (value, limit, names[axis])


def prepare_review(data, config, flags):
    """Build a JSON-ready review from the full monitor stream for one episode.

    Slots are dense row positions. Frame IDs can have gaps. A point occupies
    one slot and a stationary segment includes both its first and last slot.
    """
    slots = _slots(data)
    episode, times = data["episode"], data["times"]
    run_id = _run_id(data, config)
    groups = {}
    for flag in flags:
        key = _location(flag, episode, slots)
        names = data["action_axes" if flag["rule"] == "action_jump" else "axes"]
        _, channels = groups.setdefault(key, (flag, {}))
        for axis, measurement in _measurements(flag, config, names):
            if channels.setdefault(axis, measurement) != measurement:
                raise ValueError("conflicting measurements for the same event axis")

    events = []
    for (left, right, rule), (flag, channels) in sorted(groups.items()):
        frame, end = data["frames"][left], data["frames"][right]
        axes = sorted(channels)
        values, limits, labels = zip(*(channels[i] for i in axes))
        event = dict(
            flag,
            id=f"{run_id}:{episode}:{frame}:{end}:{rule}",
            slot=left,
            end_slot=right,
            frame=frame,
            end_frame=end,
            start_s=times[left],
            end_s=times[right],
            axes=axes,
            values=list(values),
            limits=list(limits),
            axis_names=list(labels),
        )
        if rule == "stationary_segment":
            event.update(span=list(values), duration_s=times[right] - times[left])
        events.append(event)
    return {"run_id": run_id, "config": deepcopy(config), "events": events}
