"""A deterministic mobile robot, an observation model and a replaceable decision policy."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import atan2, cos, hypot, pi, remainder, sin
from functools import partial

import numpy as np

from .scenario_control import Pursuit
from .scenario_sensor import (
    Camera,
    camera_pose,
    depth_rays,
    draw_view,
    estimate,
    depth_map,
    depth_summary,
    motion_id,
    project,
)

MOTION_HZ = 50
SENSOR_HZ = 15
TRACE_FORMAT = "robodatakit.scenario/2"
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
    waypoints: tuple = ()
    outages: tuple = ()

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
        for name in ("waypoints", "outages"):
            rows = getattr(self, name)
            if not isinstance(rows, (list, tuple)) or any(
                not isinstance(r, (tuple, list)) or len(r) != 3 for r in rows
            ):
                raise ValueError(f"expected triples in {name}")
            object.__setattr__(self, name, tuple(tuple(r) for r in rows))
        previous = 0.0
        for time, x, y in self.waypoints:
            if (
                any(type(v) not in (float, int) or not np.isfinite(v) for v in (time, x, y))
                or time <= previous
            ):
                raise ValueError("use finite [seconds, x, y] waypoints with increasing positive times")
            previous = time
        for start, stop, sensor in self.outages:
            if (
                any(type(v) not in (float, int) or not np.isfinite(v) for v in (start, stop))
                or not 0 <= start < stop
                or sensor not in ("rgb", "depth", "both")
            ):
                raise ValueError("use [start, stop, rgb|depth|both] sensor outages")
        for key, value in vars(self).items():
            if key in ("waypoints", "outages"):
                continue
            if key != "case" and (type(value) not in (int, float) or not np.isfinite(value)):
                raise ValueError(f"{key} must be a finite number")
        if min(self.height, self.distance, self.duration, self.move_for) <= 0:
            raise ValueError("height, distance, duration and move_for must be positive")
        if min(self.speed, self.sway, self.hold, self.approach_speed, self.move_after) < 0:
            raise ValueError("speeds, sway, hold and move_after must be nonnegative")

    def person(self, time):
        if self.waypoints:
            t0, x0, y0 = 0.0, self.distance, 0.0
            for t1, x1, y1 in self.waypoints:
                if time <= t1:
                    w = (time - t0) / (t1 - t0)
                    return x0 + w * (x1 - x0), y0 + w * (y1 - y0), self.height
                t0, x0, y0 = t1, x1, y1
            return x0, y0, self.height
        fraction = min(1, max(0, (time - self.move_after) / self.move_for))
        return self.distance - self.closing * fraction, self.lateral * fraction, self.height


@dataclass(frozen=True)
class SensorSample:
    """Projected image landmarks, camera pan and nearest valid depth at one sensor tick."""

    time: float
    pixels: tuple = field(repr=False)
    pan: float
    depth: float | None


def detect(camera, sample):
    """Estimate visibility, range and bearing using only calibration and current sensor readings."""
    return estimate(camera, sample.pixels, sample.pan, sample.depth)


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

    def __init__(self, miss_limit=3):
        if type(miss_limit) is not int or miss_limit < 1:
            raise ValueError("miss_limit must be a positive integer")
        self.miss_limit = miss_limit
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
            if self.misses >= self.miss_limit:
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


def fixed_heading(obs, action, heading, target, refresh_heading=True):
    """Return the stored heading and the heading currently available for steering."""
    approaching = action == "approach" and obs.track_id is not None
    if approaching:
        if target is None and obs.bearing is not None:
            target = heading + obs.bearing
    elif refresh_heading or obs.track_id is not None:
        target = None
    return target, target if approaching else None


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


class World:
    """Advance exactly one sensor interval per decision. Keep world truth out of Observation."""

    def __init__(
        self,
        spec,
        *,
        motion=None,
        camera=None,
        controller="fixed",
        tuning=None,
        miss_limit=3,
        refresh_heading=True,
    ):
        if controller not in ("fixed", "pursuit") or (controller == "fixed" and tuning is not None):
            raise ValueError("choose fixed or pursuit and tune only the pursuit controller")
        if type(refresh_heading) is not bool or (not refresh_heading and controller != "fixed"):
            raise ValueError(
                "refresh_heading must be a boolean and can be false only for fixed steering"
            )
        self.spec = spec
        self.camera = camera or Camera()
        self.controller = controller
        self.refresh_heading = refresh_heading
        self.pursuit = Pursuit(tuning) if controller == "pursuit" else None
        self.motion = None if motion is None else np.array(motion, dtype=float, copy=True)
        self.motion_digest = None if motion is None else motion_id(self.motion)
        self.rays = depth_rays(self.camera)
        self.robot = (0.0, 0.0, spec.heading)
        self.tracker = Tracker(miss_limit)
        self.target = None
        self.confirmations = 0
        self.frames = []
        self.done = False
        self.observation = self._sense()

    def _capture(self):
        """Separate sensor readings from the world geometry retained for replay and scoring."""
        index = len(self.frames)
        tick = index * MOTION_HZ // SENSOR_HZ
        time = index / SENSOR_HZ
        person = self.spec.person(time)
        angles = _motion(self.spec, tick, self.motion)
        center, axes = camera_pose(self.camera, self.robot, angles)
        missing = {sensor for start, stop, sensor in self.spec.outages if start <= time < stop}
        rgb_masked = bool(missing & {"rgb", "both"})
        depth_masked = bool(missing & {"depth", "both"})
        pixels = project(self.camera, center, axes, person)
        if rgb_masked:
            pixels = (None,) * len(pixels)
        grid = (
            np.full((30, 40), np.nan)
            if depth_masked
            else depth_map(self.camera, self.rays, center, axes, person)
        )
        depth = depth_summary(grid)
        pan = remainder(atan2(axes[1, 0], axes[0, 0]) - self.robot[2], 2 * pi)
        sample = SensorSample(time, pixels, pan, depth["depth"])
        diagnostics = dict(
            time=time,
            tick=tick,
            robot=self.robot,
            person=person,
            camera=dict(center=center.tolist(), axes=axes.tolist()),
            rgb_masked=rgb_masked,
            depth_masked=depth_masked,
            **depth,
        )
        return sample, diagnostics

    def _sense(self):
        sample, self._row = self._capture()
        rgb, distance, bearing = detect(self.camera, sample)
        obs = self.tracker.observe(sample.time, sample.pixels, rgb, sample.depth, distance, bearing)
        self._row.update(
            rgb=rgb,
            track_id=obs.track_id,
            range_m=obs.range_m,
            bearing=obs.bearing,
            bearing_valid=obs.bearing is not None,
        )
        return obs

    def _fixed(self, obs, action, steps, near):
        self.target, target = fixed_heading(
            obs, action, self.robot[2], self.target, self.refresh_heading
        )
        moving = obs.range_m is not None and not near
        robot = _advance(self.spec, self.robot, action, target, moving, steps)
        dx, dy = robot[0] - self.robot[0], robot[1] - self.robot[1]
        scale = MOTION_HZ / steps if steps else 0.0
        speed = self.spec.speed if action == "wander" and steps else hypot(dx, dy) * scale
        return robot, dict(
            steering="fixed" if target is not None else action,
            heading_target_rad=target,
            speed_m_s=speed,
            yaw_rate_rad_s=(robot[2] - self.robot[2]) * scale,
            bearing_error_rad=None if target is None else target - self.robot[2],
            estimate_age_s=None,
        )

    def step(self, action):
        """Consume the current observation once. Return the next observation or None at termination."""
        if self.done:
            raise RuntimeError("episode complete")
        if not isinstance(action, str) or action not in ACTIONS:
            raise ValueError(f"expected a decision from {ACTIONS}, got {action!r}")
        obs = self.observation
        near = obs.range_m is not None and obs.range_m <= GOAL
        self.confirmations = self.confirmations + 1 if action == "approach" and near else 0
        index = len(self.frames)
        self.done = self.confirmations >= 6 or index >= int(self.spec.duration * SENSOR_HZ)
        steps = 0 if self.done else (index + 1) * MOTION_HZ // SENSOR_HZ - self._row["tick"]
        if self.pursuit:
            self.robot, control = self.pursuit.step(obs, action, self.robot, self.spec, steps)
        else:
            self.robot, control = self._fixed(obs, action, steps, near)
        self.frames.append(dict(self._row, action=action, control=control))
        self.observation = None if self.done else self._sense()
        return self.observation

    def trace(self):
        """Return the final world trace for scoring and reconstruction."""
        if not self.done:
            raise RuntimeError("finish the episode before scoring")
        last = self.frames[-1]
        summary = dict(
            success=self.confirmations >= 6,
            losses=self.tracker.losses,
            recoveries=max(0, self.tracker.tracks - 1),
            frames=len(self.frames),
            elapsed_s=last["time"],
            distance_m=hypot(last["person"][0] - last["robot"][0], last["person"][1] - last["robot"][1]),
        )
        return dict(
            format=TRACE_FORMAT,
            scenario=asdict(self.spec),
            camera=asdict(self.camera),
            controller=self.controller,
            miss_limit=self.tracker.miss_limit,
            refresh_heading=self.refresh_heading,
            tuning=asdict(self.pursuit.config) if self.pursuit else None,
            motion_sha256=self.motion_digest,
            summary=summary,
            frames=self.frames,
        )


def run_scenario(
    spec,
    policy=None,
    *,
    motion=None,
    camera=None,
    controller="fixed",
    tuning=None,
    miss_limit=3,
    refresh_heading=True,
):
    """Collect the same trace as stepping World manually with a replaceable policy."""
    if policy is None:
        policy = survey if spec.case.startswith("wander_") else partial(recover, hold=spec.hold)
    world = World(
        spec,
        motion=motion,
        camera=camera,
        controller=controller,
        tuning=tuning,
        miss_limit=miss_limit,
        refresh_heading=refresh_heading,
    )
    history = []
    while not world.done:
        obs = world.observation
        action = policy(obs, tuple(history))
        world.step(action)
        history.append((obs, action))
    return world.trace()
