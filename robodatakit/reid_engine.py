"""Run a fresh identity selector and a frozen activity policy on the moving camera."""

from __future__ import annotations

from collections import deque
from functools import lru_cache
from hashlib import sha256
from math import hypot

import numpy as np

from .active_engine import _Steering
from .batch_store import digest
from .bench_engine import _outcome
from .identity_replay import _actor
from .identity_scene import detect_people
from .memory_replay import STRIDE, WINDOW, Window, _resize
from .reid_plan import CLEAR
from .reid_scene import Scene
from .reid_selector import Selector
from .scenario import Observation, SENSOR_HZ
from .scenario_timing import Timing


class Observer:
    """Only a policy call can request a new view. A scan never translates the robot."""

    def __init__(self, enabled):
        self.enabled = enabled
        self.turns = 0

    def decide(self, proposal, match):
        if match["state"] == "known":
            self.turns = 0
        if match["state"] != "unknown":
            return proposal["action"], proposal["turn"], proposal["reason"]
        if self.enabled is None:
            return proposal["action"], proposal["turn"], proposal["reason"]
        if not self.enabled:
            return "wait", 0, "Hold while the candidate is uncertain."
        if match["age_s"] < 0.8:
            return "wait", 0, "Allow time for fresh confirmation."
        if self.turns >= 4:
            return "wait", 0, "The four observation turns have been used."
        bearing = match["bearing_rad"]
        if abs(bearing) < 0.12:
            return "wait", 0, "The predicted position is already near the image center."
        self.turns += 1
        return "wander", 1 if bearing > 0 else -1, "Turn toward the predicted position."


class Camera:
    """Reuse only identical exposures within one physical world. Each selector has private state."""

    def __init__(self, case, future):
        self.scene = Scene(case, future)
        self.world = (dict(case), future)
        self.capture = lru_cache(maxsize=768)(self._capture)

    def _capture(self, index, pose):
        rgb, depth, owner = self.scene.render(pose, index / SENSOR_HZ)
        detections = detect_people(rgb, depth)
        key = sha256(rgb.tobytes() + depth.astype("<u2", copy=False).tobytes()).hexdigest()
        labels = [_actor(owner, d["box"]) for d in detections]
        return key, _resize(rgb), detections, labels, bool(np.any(owner == 1))


def _observation(t, match):
    index = match["chosen"]
    if index is None:
        return Observation(t, False, None, None, None, None, ())
    obj = match["candidates"][index]
    return Observation(t, True, obj["range_m"], obj["track"], obj["range_m"], obj["bearing_rad"], ())


def simulate(case, future, setting, policy, *, camera=None):
    """Capture, associate, decide and apply. The private mask enters only the scoring record."""
    camera = camera or Camera(case, future)
    if camera.world != (case, future):
        raise ValueError("camera belongs to a different identity challenge")
    selector = Selector(setting["method"], setting["threshold"], setting["confirmations"])
    observer = Observer(None if setting["arm"] == "Policy search" else setting["observe"])
    spec = camera.scene.path.control()
    clock = Timing()
    drive = _Steering(spec, clock, "fixed")
    drive.settings[0] = drive.settings[case["turn"]]
    policy.reset()
    window, poses = Window(), deque(maxlen=WINDOW)
    frames = []
    for i in range(int(spec.duration * SENSOR_HZ)):
        tick, t = i * (clock.hz // SENSOR_HZ), i / SENSOR_HZ
        drive.advance(tick)
        pose = drive.pose
        image, view, detections, labels, visible = camera.capture(i, pose)
        reference = None
        if not i:
            if len(detections) != 2:
                raise ValueError("enrollment requires exactly two people")
            reference = detections[0 if case["side"] == 1 else -1]["box"]
        match = selector.step(t, detections, pose, reference_box=reference)
        obs = _observation(t, match)
        window.add(obs, view)
        poses.append(pose)
        proposal = None
        if i % STRIDE == 0:
            images, states, times = window.inputs()
            proposal = policy.decide(images, states, times, np.asarray(poses), times)
            requested, turn, intent = observer.decide(proposal, match)
        # Clear forward motion immediately on a missing binding, even between two calls.
        blocked = requested == "approach" and obs.track_id is None
        action = "wait" if blocked else requested
        source = dict(rgb=dict(index=i), depth=dict(index=i))
        control = drive.apply_activity(tick, source, obs, action, turn)

        actor = labels[match["chosen"]] if match["chosen"] is not None else None
        target = camera.scene.actors(t)[0]
        gap = None if target is None else hypot(pose[0] - target[0], pose[1] - target[1])
        candidates = [dict(c, box=d["box"]) for c, d in zip(match["candidates"], detections)]
        frames.append(
            dict(
                match,
                candidates=candidates,
                t=t,
                pose=pose,
                image=image,
                proposal=proposal,
                requested=requested,
                action=action,
                turn=turn,
                control=control,
                intent="Pause until a person is identified." if blocked else intent,
                track=obs.track_id,
                range_m=obs.range_m,
                held_from=None,
                labels=labels,
                actor=actor,
                visible=visible,
                correct=actor == 1 and target is not None,
                gap_m=gap,
            )
        )
        outcome = _outcome(frames)
        if outcome != "timeout":
            break
    return dict(case=case, future=future, setting=setting, outcome=outcome, frames=frames)


def public(frame):
    """Exclude every score-only field from the counterfactual equality check."""
    return {
        k: v for k, v in frame.items() if k not in {"labels", "actor", "visible", "correct", "gap_m"}
    }


def compare(left, right):
    """Require equal sensor inputs, evidence, actions and motion during the concealed intervention."""
    case = left["case"]
    twin = case["geometry"] == "symmetric"
    if (
        case["assignment"] != 1
        or case["clear_frame"] != CLEAR
        or left["setting"] != right["setting"]
        or left["future"] != "return"
        or right["future"] != ("return" if twin else "departure")
        or right["case"] != (dict(case, assignment=-1) if twin else case)
    ):
        raise ValueError("mismatched identity challenge")
    a, b = left["frames"], right["frames"]
    if min(len(a), len(b)) < CLEAR or (twin and len(a) != len(b)):
        raise ValueError("identity pair ended before the comparison horizon")
    count = len(a) if twin else CLEAR
    if digest([public(r) for r in a[:count]]) != digest([public(r) for r in b[:count]]):
        raise ValueError("identity decisions differ before the hidden change is observable")
    first = next((i for i, (u, v) in enumerate(zip(a, b)) if u["image"] != v["image"]), None)
    return dict(equal_frames=count, first_input=first, symmetric=twin)
