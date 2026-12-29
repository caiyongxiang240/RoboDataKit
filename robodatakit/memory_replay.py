"""Separate activity proposals, their arrival times and the steering commands they drive."""

from __future__ import annotations

from collections import deque
from functools import lru_cache
from hashlib import sha256
from math import hypot
from time import perf_counter_ns

import numpy as np
from PIL import Image, ImageOps

from .identity_policy import Follower
from .identity_replay import _actor, outcome
from .identity_scene import Crossing, detect_people, render
from .scenario import ACTIONS, GOAL, SENSOR_HZ, Scenario, SensorSample, Tracker, detect
from .scenario_async import _Drive
from .scenario_capture import CaptureRig
from .scenario_sensor import Camera, draw_view
from .scenario_timing import Timing
from .vla_scenario import APPROACH, SURVEY

SCENES = ("outage", "clear", "crossing", "brief", "extended", "departure")
CONTROLLERS = ("fixed", "pursuit")
STRIDE = SENSOR_HZ
WINDOW = 2 * SENSOR_HZ + 1


class Rule:
    """The two-second recovery rule, expressed entirely in the common input schema."""

    report = dict(mode="rule", trainable=0, steps=0, seed=None)

    def reset(self):
        pass

    def predict(self, images, states, times, instruction):
        if instruction == SURVEY:
            return "wander"
        if instruction != APPROACH:
            raise ValueError("unknown mobile instruction")
        if states[-1, 0]:
            return "approach"
        return "wait" if states[:-1, 0].any() else "wander"


def _resize(rgb):
    return np.asarray(ImageOps.pad(Image.fromarray(rgb), (48, 48)))


@lru_cache(maxsize=512)
def _landmarks(points):
    """Cache the rendering of a projection only. Each pose still generates fresh measurements."""
    return _resize(draw_view(points))


class Sensor:
    """Keep identification and the low-level observation interface fixed across policies."""

    def __init__(self, name):
        if not isinstance(name, Crossing) and name not in SCENES:
            raise ValueError("unknown memory scene")
        self.scene = None
        if name in ("clear", "outage"):
            outages = ((2.0, 3.0, "both"),) if name == "outage" else ()
            self.spec = Scenario("approach_center", distance=3.2, duration=12.0, outages=outages)
            self.rig = CaptureRig(self.spec, Camera())
            self.tracker = Tracker()
        else:
            self.scene = name if isinstance(name, Crossing) else Crossing(name)
            self.spec = self.scene.control()
            self.follower = Follower("appearance")

    def capture(self, index, drive):
        t = index / SENSOR_HZ
        if self.scene is None:
            color = self.rig.capture("rgb", t, drive.tick, drive.pose)
            depth = self.rig.capture("depth", t, drive.tick, drive.pose)["depth"]
            sample = SensorSample(t, color["pixels"], color["pan"], depth)
            rgb, distance, bearing = detect(self.rig.camera, sample)
            obs = self.tracker.observe(t, sample.pixels, rgb, depth, distance, bearing)
            view = _landmarks(tuple(tuple(p) if p is not None else None for p in sample.pixels))
            return obs, view, 1 if obs.track_id is not None else None, self.spec.person(t)[:2]
        rgb, depth, mask = render(self.scene, drive.pose, t)
        boxes = detect_people(rgb, depth)
        ref = boxes[0 if self.scene.side == 1 else -1]["box"] if index == 0 else None
        decision, objects = self.follower.step(t, boxes, reference_box=ref)
        obs = decision.observation
        chosen = next((d for d in objects if d["track"] == obs.track_id), None)
        actor = _actor(mask, chosen["box"]) if chosen else None
        return obs, _resize(rgb), actor, self.scene.actors(t)[0]


class Window:
    """Supply only observations already available at the decision instant."""

    def __init__(self):
        self.rows = deque(maxlen=WINDOW)

    def add(self, obs, image):
        self.rows.append((image, obs.state(), obs.time))

    def inputs(self):
        images, states, times = zip(*self.rows)
        return np.stack(images), np.stack(states), np.array(times)


def _measure(frames, result):
    """Evaluate transitions at actuation. A lost track and an incorrect action are separate events."""
    events = []
    previous = False
    switches = errors = wrong = 0
    ages = []
    calls = []
    for index, row in enumerate(frames):
        if row["age_ms"] is not None:
            ages.append(row["age_ms"])
        if row["proposal"] is not None:
            calls.append(row["compute_ms"])
        if index and row["action"] != frames[index - 1]["action"]:
            switches += 1
            errors += int(row["action"] != row["teacher"])
        wrong += int(row["action"] != row["teacher"])
        current = row["correct"]
        if previous and not current:
            events.append(dict(lost=index, recovered=None, within_three_s=False))
        if current and not previous and events:
            last = events[-1]
            last.update(recovered=index, within_three_s=index - last["lost"] <= 3 * SENSOR_HZ)
        previous = current
    return dict(
        outcome=result,
        verified=result == "verified",
        frames=len(frames),
        calls=len(calls),
        skipped=sum(f["busy"] for f in frames),
        pending=sum(f["due_frame"] is not None and f["due_frame"] >= len(frames) for f in frames),
        switches=switches,
        wrong_switches=errors,
        disagree_frames=wrong,
        losses=len(events),
        recovered=sum(e["within_three_s"] for e in events),
        unresolved=sum(e["recovered"] is None for e in events),
        age_ms=round(sum(ages) / len(ages), 3) if ages else None,
        compute_ms=round(sum(calls), 4),
        final_gap_m=frames[-1]["gap_m"],
    ), events


def rollout(scene, controller, policy, *, delay_ms=0, tape=None, capture=None):
    """Sample one policy each second. A pending decision never changes earlier controls.

    A tape replays applied activities only, through the source horizon. Steering,
    images, tracker history and the physical evaluation are always recomputed.
    An optional callback receives a copy of each policy view before inference.
    """
    if type(delay_ms) is not int or delay_ms < 0:
        raise ValueError("expected a nonnegative integer delay")
    if tape is not None:
        if policy is not None or delay_ms or not tape or any(a not in ACTIONS for a in tape):
            raise ValueError("replay requires an applied activity tape alone")
    else:
        policy.reset()
    sensor = Sensor(scene)
    drive = _Drive(sensor.spec, Timing(), controller, None)
    clock = drive.timing
    limit = int(sensor.spec.duration * SENSOR_HZ)
    window = Window()
    active = "wait"
    since = None
    pending = None
    frames = []
    near = []
    rule = Rule()
    for index in range(limit):
        if tape is not None and index >= len(tape):
            break
        now = index * (clock.hz // SENSOR_HZ)
        drive.advance(now)
        obs, view, actor, target = sensor.capture(index, drive)
        if capture is not None:
            capture(view.copy())
        window.add(obs, view)
        # A completion between control ticks becomes usable at the next tick.
        if pending and pending[0] <= index:
            _, active, since = pending
            pending = None
        proposal = due = None
        compute = 0.0
        busy = False
        if tape is not None:
            active = tape[index]
        elif index % STRIDE == 0:
            if pending:
                busy = True
            else:
                inputs = window.inputs()
                start = perf_counter_ns()
                proposal = policy.predict(*inputs, APPROACH)
                compute = (perf_counter_ns() - start) / 1e6
                if proposal not in ACTIONS:
                    raise ValueError("invalid activity proposal")
                due = index + (delay_ms * SENSOR_HZ + 999) // 1000
                if due == index:
                    active, since = proposal, index
                else:
                    pending = (due, proposal, index)
        entry = dict(start=now, complete=now, due=now, action=active, rgb=index)
        drive.apply(now, entry, obs)
        gap = None if target is None else hypot(target[0] - drive.pose[0], target[1] - drive.pose[1])
        tracked = obs.track_id is not None
        teacher = rule.predict(None, np.array([r[1] for r in window.rows]), None, APPROACH)
        row = dict(
            t=index / SENSOR_HZ,
            action=active,
            proposal=proposal,
            teacher=teacher,
            tracked=tracked,
            correct=actor == 1 and target is not None,
            actor=actor,
            track=obs.track_id,
            busy=busy,
            due_frame=due,
            age_ms=None if since is None else round((index - since) * 1000 / SENSOR_HZ, 3),
            compute_ms=compute,
            pose=drive.pose,
            control=drive.command,
            gap_m=gap,
            view_sha256=sha256(view.tobytes()).hexdigest(),
            state=obs.state().tolist(),
        )
        frames.append(row)
        if near and near[-1]["track"] != obs.track_id:
            near.clear()
        if active == "approach" and obs.range_m is not None and obs.range_m <= GOAL:
            near.append(row)
        else:
            near.clear()
        if len(near) == 6:
            break
    result = outcome(near)
    if tape is not None and len(frames) < limit and len(near) < 6:
        result = "censored"
    summary, events = _measure(frames, result)
    return dict(
        scene=scene.schedule if isinstance(scene, Crossing) else scene,
        controller=controller,
        latency_ms=delay_ms,
        outcome=result,
        frames=frames,
        summary=summary,
        events=events,
    )
