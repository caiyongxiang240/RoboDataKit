"""A deterministic mobile robot, an observation model and a replaceable decision policy."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import atan2, cos, hypot, pi, remainder, sin
from functools import partial

import numpy as np

from .scenario_sensor import Camera, camera_pose, depth_rays, draw_view, estimate, measure_depth, project

MOTION_HZ = 50
SENSOR_HZ = 15
GOAL = 1.1
CASES = {
    "wander_center": {"heading": -1.1, "turn": 0.09},
    "wander_edge": {"heading": 0.37, "turn": 0.15},
    "wander_sway": {"heading": 0.52, "turn": -0.035, "distance": 4.0},
    "approach_center": {},
    "approach_side": {"lateral": 2.0},
    "approach_close": {"closing": 1.04, "move_after": 5.0, "move_for": 0.5},
}
ACTIONS = ("wander", "approach", "wait")


@dataclass(frozen=True)
class Scenario:
    """World configuration in meters, seconds and radians."""

    case: str = "approach_side"
    distance: float | None = None
    height: float = 1.7
    heading: float | None = None
    speed: float = 0.15
    turn: float | None = None
    lateral: float | None = None
    closing: float | None = None
    move_after: float | None = None
    move_for: float | None = None
    hold: float = 2.0
    duration: float = 20.0
    sway: float | None = None
    approach_speed: float = 0.30

    def __post_init__(self):
        if self.case not in CASES:
            raise ValueError(f"unknown scenario {self.case!r}")
        defaults = dict(
            distance=3.0,
            heading=0.0,
            turn=0.40,
            lateral=0.0,
            closing=0.0,
            move_after=5.0,
            move_for=1.0,
            sway=1.0,
        )
        defaults.update(CASES[self.case])
        for key, default in defaults.items():
            if getattr(self, key) is None:
                object.__setattr__(self, key, default)
        for key, value in vars(self).items():
            if key != "case" and (type(value) not in (int, float) or not np.isfinite(value)):
                raise ValueError(f"{key} must be a finite number")
        if min(self.height, self.distance, self.duration, self.move_for) <= 0:
            raise ValueError("height, distance, duration and move_for must be positive")
        if min(self.speed, self.sway, self.hold, self.approach_speed, self.move_after) < 0:
            raise ValueError("speeds, sway, hold and move_after must be nonnegative")

    def person(self, time):
        fraction = min(1, max(0, (time - self.move_after) / self.move_for))
        return self.distance - self.closing * fraction, self.lateral * fraction, self.height


@dataclass(frozen=True)
class Observation:
    """Only projected and measured values cross the policy boundary."""

    time: float
    rgb: bool
    depth: float | None
    track_id: int | None
    range_m: float | None
    bearing: float | None
    pixels: tuple = field(repr=False)

    def image(self):
        return draw_view(self.pixels)

    def state(self):
        return np.array(
            [self.track_id is not None, self.range_m is not None, self.range_m or 0, self.bearing or 0],
            dtype=np.float32,
        )


class Tracker:
    """Only a color detection can start a track. A range reading can sustain one."""

    def __init__(self):
        self.tracks = self.misses = self.losses = 0
        self.active = None

    def observe(self, time, pixels, rgb, depth, distance, bearing):
        if rgb and self.active is None:
            self.tracks += 1
            self.active = self.tracks
        if self.active is None:
            distance = None
        elif distance is not None:
            self.misses = 0
        else:
            self.misses += 1
            if self.misses >= 3:
                self.losses += 1
                self.active = None
        return Observation(time, rgb, depth, self.active, distance, bearing, pixels)


def recover(observation, history, hold=2.0):
    """Pause on a lost track, then search until a new detection starts an approach."""
    if observation.track_id is not None:
        return "approach"
    for previous, _ in reversed(history):
        if observation.time - previous.time > hold + 1e-9:
            break
        if previous.track_id is not None:
            return "wait"
    return "wander"


def survey(observation, history):
    """Follow the same search path regardless of detection quality."""
    return "wander"


def _motion(spec, tick, motion):
    if motion is not None:
        return motion[tick % len(motion)] * spec.sway
    phase = 2 * pi * 0.9 * tick / MOTION_HZ
    amplitude = 8 if spec.case == "wander_sway" else 1
    return (
        spec.sway
        * amplitude
        * np.array(
            [0.012 * sin(phase), 0.009 * sin(2 * phase), 0.035 * sin(phase), 0.01 * cos(phase), 0]
        )
    )


def _advance(spec, robot, action, target, moving, steps):
    x, y, heading = robot
    for _ in range(steps):
        speed, turn = 0.0, 0.0
        if action == "wander":
            speed, turn = spec.speed, spec.turn
        if action == "approach" and moving and target is not None:
            turn = max(-1.2, min(1.2, (target - heading) * MOTION_HZ))
            if abs(target - heading) < 0.04:
                speed = spec.approach_speed
        x += speed * cos(heading) / MOTION_HZ
        y += speed * sin(heading) / MOTION_HZ
        heading += turn / MOTION_HZ
    return x, y, heading


def run_scenario(spec, policy=None, *, motion=None, camera=None):
    """Run until six confirmed arrivals or timeout. Store poses for independent rendering."""
    if motion is not None:
        motion = np.asarray(motion, dtype=float)
        if motion.ndim != 2 or motion.shape[1] != 5 or not len(motion) or not np.isfinite(motion).all():
            raise ValueError("expected finite [ticks, 5] motion")
    if policy is None:
        policy = survey if spec.case.startswith("wander_") else partial(recover, hold=spec.hold)
    camera = camera or Camera()
    rays = depth_rays(camera)
    tracker = Tracker()
    robot = (0.0, 0.0, spec.heading)
    frames, history = [], []
    target = None
    confirmations = 0
    for i in range(int(spec.duration * SENSOR_HZ) + 1):
        tick = i * MOTION_HZ // SENSOR_HZ
        time = i / SENSOR_HZ
        person = spec.person(time)
        angles = _motion(spec, tick, motion)
        center, axes = camera_pose(camera, robot, angles)
        pixels = project(camera, center, axes, person)
        depth = measure_depth(camera, rays, center, axes, person)
        pan = remainder(atan2(axes[1, 0], axes[0, 0]) - robot[2], 2 * pi)
        rgb, distance, bearing = estimate(camera, pixels, pan, depth)
        obs = tracker.observe(time, pixels, rgb, depth, distance, bearing)
        action = policy(obs, tuple(history))
        if not isinstance(action, str) or action not in ACTIONS:
            raise ValueError(f"expected a decision from {ACTIONS}, got {action!r}")
        if action != "approach" or obs.track_id is None:
            target = None
        elif target is None and obs.bearing is not None:
            target = robot[2] + obs.bearing
        near = obs.range_m is not None and obs.range_m <= GOAL
        confirmations = confirmations + 1 if action == "approach" and near else 0
        history.append((obs, action))
        frames.append(
            dict(
                time=time,
                tick=tick,
                robot=robot,
                person=person,
                camera=dict(center=center.tolist(), axes=axes.tolist()),
                rgb=rgb,
                depth=depth,
                track_id=obs.track_id,
                range_m=obs.range_m,
                bearing=obs.bearing,
                action=action,
            )
        )
        if confirmations >= 6 or i == int(spec.duration * SENSOR_HZ):
            break
        steps = (i + 1) * MOTION_HZ // SENSOR_HZ - tick
        robot = _advance(spec, robot, action, target, obs.range_m is not None and not near, steps)
    last = frames[-1]
    summary = dict(
        success=confirmations >= 6,
        losses=tracker.losses,
        recoveries=max(0, tracker.tracks - 1),
        frames=len(frames),
        elapsed_s=last["time"],
        distance_m=hypot(person[0] - last["robot"][0], person[1] - last["robot"][1]),
    )
    return dict(scenario=asdict(spec), camera=asdict(camera), summary=summary, frames=frames)
