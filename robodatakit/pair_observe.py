"""Locate the first information that distinguishes two hidden futures."""

from __future__ import annotations

from base64 import b64decode

import numpy as np

from .batch_store import _encode, digest
from .bench_engine import TRACE
from .bench_events import _decisions, _observation, _packets
from .bench_overlap import Index
from .bench_plan import CONTRACT, timing_for
from .scenario import SENSOR_HZ


def _matched(left, right, clear):
    """The paired protocol permits one intervention, changing the target's future."""
    a, b = left["job"], right["job"]
    if any(a[k] != b[k] for k in ("controller", "policy", "simulator")):
        raise ValueError("a pair requires the same policy, controller and simulator")
    clock = timing_for(a)
    if clock != timing_for(b):
        raise ValueError("a pair requires the same sensor and decision clocks")
    for run in (left, right):
        job = run["job"]
        if (
            run["format"] != TRACE
            or job["contract"] != CONTRACT
            or run["key"] != digest(job)
            or run["controller"] != job["controller"]
            or run["clock_hz"] != clock.hz
        ):
            raise ValueError("inconsistent trace header or job identity")
    if "pair" in a or "pair" in b:
        expected = dict(a, future="departure", world=dict(a["world"], schedule="departure"))
        if (
            a["future"] != "return"
            or a["world"]["schedule"] != "extended"
            or a["pair"]["clear_frame"] != clear
            or digest(expected) != digest(b)
        ):
            raise ValueError("only the hidden target future may vary in a matched pair")
    return clock


def _calls(run, clock):
    """Check the media and reconstruct actual calls, including busy and expired slots."""
    frames = run["frames"]
    windows = {r["frame"]: r["window"] for r in Index().add_run(run, "pair")}
    _decisions(frames, clock)
    packets = _packets(clock, len(frames) / SENSOR_HZ)
    crossing = run["job"]["world"]["kind"] == "crossing"
    for i in range(len(frames)):
        _observation(frames, i, *next(packets), crossing)
    return windows


def _eligible(frames, period, clear):
    """Only a selected capture from the open screen can carry the first new observation."""
    first = capture = rgb = None
    for i, row in enumerate(frames):
        sources = row["source"]
        times = [p["capture"] for p in sources.values() if p and p["capture"] >= clear * period]
        if times and first is None:
            first, capture = i, min(times) // period
        if sources["rgb"] and sources["rgb"]["capture"] >= clear * period:
            rgb = i
            break
    return first, capture, rgb


class EarlyDifference(ValueError):
    """Identify the exact violation expected in a negative control."""

    def __init__(self, field, frame, source, earliest):
        self.field, self.frame, self.earliest = field, frame, earliest
        boundary = "missing" if earliest is None else f"at frame {earliest}"
        super().__init__(f"premature {field} difference at frame {frame} ({source} {boundary})")


def _guard(event, frame, source, earliest):
    if frame is not None and (earliest is None or frame < earliest):
        raise EarlyDifference(event, frame, source, earliest)


def _pixels(run, i):
    key = run["frames"][i]["view_sha256"]
    return np.frombuffer(b64decode(run["views"][key]), dtype=np.uint8).reshape(-1, 3)


def _compare(left, right, clear):
    clock = _matched(left, right, clear)
    a, b = left["frames"], right["frames"]
    n = min(len(a), len(b))
    x, y = _calls(left, clock), _calls(right, clock)
    calls = [i for i in x if i < n]
    eligible, capture, rgb = _eligible(a[:n], clock.hz // SENSOR_HZ, clear)

    def difference(field):
        # Canonical encoding also compares a live pose tuple with its on-disk JSON array.
        return next((i for i in range(n) if _encode(a[i][field]) != _encode(b[i][field])), None)

    private = difference("target")
    if "pair" in left["job"] and (
        private != 2 * SENSOR_HZ
        or any(f["target"] is None for f in a)
        or any((f["target"] is None) != (i >= 2 * SENSOR_HZ) for i, f in enumerate(b))
    ):
        raise ValueError("the paired target must first depart at two seconds")
    image = difference("view_sha256")
    state = difference("state")
    public = min((f for f in (image, state) if f is not None), default=None)
    decision = next((i for i in calls if x[i] != y[i]), None)
    proposal = difference("proposal")
    action = difference("action")
    control = difference("control")
    pose = difference("pose")

    _guard("image", image, "eligible color capture", rgb)
    _guard("state", state, "eligible capture", eligible)
    _guard("policy input", decision, "public observation", public)
    _guard("proposal", proposal, "different policy input", decision)
    _guard("action", action, "different proposal", proposal)
    _guard("control", control, "public observation", public)
    # Current observations can affect the current control, but never the current pose.
    _guard("pose", pose, "first possible motion", None if control is None else control + 1)
    if len(a) != len(b) and public is None:
        raise ValueError(f"unequal termination at frame {n} without an earlier public difference")

    prefix = n if public is None else public
    pixels = 0
    if image is not None:
        pixels = int(np.any(_pixels(left, image) != _pixels(right, image), axis=1).sum())
    changed = []
    if state is not None:
        names = ("tracked", "measured", "range_m", "bearing_rad")
        changed = [
            k for k, u, v in zip(names, a[state]["state"], b[state]["state"]) if _encode(u) != _encode(v)
        ]
    return dict(
        common_frames=n,
        length_mismatch=len(a) != len(b),
        clear_frame=clear,
        eligible_capture_frame=capture,
        eligible_frame=eligible,
        private_frame=private,
        image_frame=image,
        changed_pixels=pixels,
        state_frame=state,
        state_delta=",".join(changed),
        public_frame=public,
        decision_frame=decision,
        decision_lag_frames=decision - public if decision is not None else None,
        left_window=x.get(decision),
        right_window=y.get(decision),
        proposal_frame=proposal,
        action_frame=action,
        control_frame=control,
        pose_frame=pose,
        prefix_frames=prefix,
        prefix_digest=digest([[f["view_sha256"], f["state"], f["t"]] for f in a[:prefix]]),
        prefix_calls=calls.index(decision) if decision is not None else len(calls),
        censored=public is None,
    )


def compare(left, right, clear_frame):
    """Return zero-based first differences on the common observed horizon.

    The left episode contains the returning person. Clear frame is the first
    unoccluded exposure time on the observation clock. The actual selected packet
    may arrive later. Prefix calls count equal decision windows before the first
    different call. A missing event stays null even when another event occurs.
    """
    if type(clear_frame) is not int or clear_frame < 0:
        raise ValueError("expected a nonnegative integer clearing frame")
    try:
        return _compare(left, right, clear_frame)
    except (KeyError, TypeError, AttributeError, IndexError, StopIteration) as exc:
        raise ValueError("malformed paired execution evidence") from exc
