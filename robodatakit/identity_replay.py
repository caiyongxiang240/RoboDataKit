"""Evaluate target selection against identities held out of the policy and controller."""

from __future__ import annotations

from hashlib import sha256
from math import hypot

import numpy as np

from .identity_policy import Follower
from .identity_scene import detect_people, render
from .scenario import GOAL, SENSOR_HZ
from .scenario_async import _Drive
from .scenario_eval import TOLERANCE_M
from .scenario_timing import Timing


def _actor(mask, box):
    left, top, right, bottom = box
    pixels = mask[top:bottom, left:right]
    counts = np.bincount(pixels.ravel(), minlength=3)
    # Score the visible majority independently of predicted tracks and color features.
    return int(counts.argmax()) if counts.max() > pixels.size / 2 else 0


def _near(gap):
    return gap is not None and abs(gap - GOAL) <= TOLERANCE_M + 1e-9


def outcome(confirmations):
    """Check each of six applications independently. A correct range alone is insufficient."""
    if len(confirmations) != 6:
        return "timeout"
    if any(row["actor"] == 2 for row in confirmations):
        return "wrong_person"
    if all(row["correct"] and _near(row["gap_m"]) for row in confirmations):
        return "verified"
    return "false_stop"


def score(frames):
    """Score person changes and target losses, including unresolved events at termination."""
    last_actor = None
    previous = False
    switches, events = [], []
    band_s = 0.0
    wrong = 0
    for i, row in enumerate(frames):
        now = row["applied_s"]
        actor = row["actor"]
        if actor:
            if last_actor is not None and actor != last_actor:
                switches.append(dict(frame=i, before=last_actor, after=actor))
            last_actor = actor
        current = row["correct"] is True
        if current and _near(row["gap_m"]) and i + 1 < len(frames):
            band_s += frames[i + 1]["applied_s"] - now
        if actor == 2 and row["action"] == "approach":
            wrong += 1
        if previous and not current:
            events.append(dict(lost=i, recovered=None, within_three_s=False))
        if current and not previous and events:
            event = events[-1]
            elapsed = now - frames[event["lost"]]["applied_s"]
            event.update(recovered=i, within_three_s=elapsed <= 3.0 + 1e-9)
        previous = current
    return (
        dict(
            switches=len(switches),
            losses=len(events),
            recovered=sum(e["within_three_s"] for e in events),
            recovery_rate=sum(e["within_three_s"] for e in events) / len(events) if events else None,
            unresolved=sum(e["recovered"] is None for e in events),
            false_approach=bool(wrong),
            wrong_commands=wrong,
            band_s=round(band_s, 6),
        ),
        switches,
        events,
    )


def approach(scene, method, *, delay_ms=32, preview=False):
    """Simulate the next camera exposure using only earlier commands applied to the robot."""
    if type(delay_ms) is not int or delay_ms < 0 or delay_ms * SENSOR_HZ >= 1000:
        raise ValueError("inference must finish within a single 15 Hz camera interval")
    clock = Timing(inference_ms=delay_ms)
    spec = scene.control()
    drive = _Drive(spec, clock, "pursuit", None)
    policy = Follower(method)
    frames, confirmations = [], []
    ref = None
    for index in range(int(spec.duration * SENSOR_HZ)):
        start = index * (clock.hz // SENSOR_HZ)
        applied = start + clock.ticks(delay_ms)
        time = start / clock.hz
        drive.advance(start)
        capture_pose = drive.pose
        rgb, depth, mask = render(scene, capture_pose, time)
        detections = detect_people(rgb, depth)
        if index == 0:
            # The instruction specifies the left or right person in the enrollment image.
            if len(detections) != 2:
                raise ValueError("enrollment requires two visible people")
            ref = detections[0 if scene.side == 1 else -1]["box"]
        decision, boxes = policy.step(time, detections, reference_box=ref if index == 0 else None)
        obs = decision.observation
        command = dict(start=start, complete=applied, due=applied, action=decision.action, rgb=index)
        drive.advance(applied)
        drive.apply(applied, command, obs)
        # The scoring mask is consulted only after selection and actuation.
        choice = next((d for d in boxes if d["track"] == obs.track_id), None)
        actor = _actor(mask, choice["box"]) if choice else None
        pos = scene.actors(applied / clock.hz)
        gaps = [None if p is None else hypot(p[0] - drive.pose[0], p[1] - drive.pose[1]) for p in pos]
        row = dict(
            t=time,
            applied_s=applied / clock.hz,
            pose=capture_pose,
            applied_pose=drive.pose,
            sha256=sha256(rgb.tobytes() + depth.astype("<u2").tobytes()).hexdigest(),
            boxes=boxes,
            selected=obs.track_id,
            actor=actor,
            correct=None if actor is None else actor == 1 and pos[0] is not None,
            visible=bool((mask == 1).any()),
            state=decision.state,
            action=decision.action,
            control=drive.command,
            range_m=obs.range_m,
            bearing_rad=obs.bearing,
            gap_m=gaps[0],
            other_gap_m=gaps[1],
        )
        if preview:
            from .perception_study import _encode

            row["image"] = _encode(rgb)
        frames.append(row)
        if confirmations and confirmations[-1]["selected"] != obs.track_id:
            confirmations.clear()
        if obs.range_m is not None and obs.range_m <= GOAL and decision.action == "approach":
            confirmations.append(row)
        else:
            confirmations.clear()
        if len(confirmations) == 6:
            break
    frames[-1]["state"] = "stop" if len(confirmations) == 6 else "timeout"
    summary, switches, losses = score(frames)
    result = outcome(confirmations)
    return dict(
        method=method,
        delay_ms=delay_ms,
        reference_box=ref,
        outcome=result,
        frames=frames,
        switches=switches,
        losses=losses,
        summary=dict(summary, outcome=result),
    )
