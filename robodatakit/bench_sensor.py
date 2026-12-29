"""Capture the world at exposure time and track only the samples delivered to the robot."""

from __future__ import annotations

from dataclasses import dataclass, fields
from math import isfinite

import numpy as np

from .identity_policy import Follower
from .identity_replay import _actor
from .identity_scene import detect_people, render
from .memory_replay import _landmarks, _resize
from .mining_scene import PathShift
from .scenario import MOTION_HZ, SENSOR_HZ, Observation, Scenario, SensorSample, Tracker, detect
from .scenario_capture import CaptureRig
from .scenario_sensor import LANDMARKS, Camera, motion_csv

_EMPTY = (None,) * len(LANDMARKS)


def _options(config, allowed):
    if not isinstance(config, dict) or set(config) - set(allowed):
        raise ValueError("expected an object with only supported scene or sensor options")


def _path(spec):
    """Represent a single actor's path independently of masks, mirroring and camera settings."""
    points = spec.waypoints
    if not points and (spec.closing or spec.lateral):
        points = ((spec.move_after + spec.move_for, spec.distance - spec.closing, spec.lateral),)
        if spec.move_after:
            points = ((spec.move_after, spec.distance, 0.0), *points)
    sign = next((-1 if y < 0 else 1 for _, _, y in points if y), 1)
    return dict(
        kind="single",
        distance=float(spec.distance),
        waypoints=[[float(t), float(x), float(sign * y) or 0.0] for t, x, y in points],
    )


@dataclass(frozen=True)
class _Packet:
    """Keep the identity mask private until after the selector has chosen a track."""

    source: object
    index: int
    color: dict | np.ndarray
    depth: dict | np.ndarray
    mask: np.ndarray | None = None


class Sensor:
    """One tracking session. The driver may enqueue captures without advancing the tracker.

    The world attribute groups variants of a physical path for split validation.
    The original configuration remains part of the simulation key.
    """

    def __init__(self, world, sensor):
        self._source = object()
        self._last = -1
        self.motion_id = None
        self.crossing = None
        if not isinstance(world, dict) or world.get("kind") not in ("single", "crossing"):
            raise ValueError("expected a single person or a crossing")
        if world["kind"] == "single":
            _options(world, ("kind", "scene"))
            scene = world.get("scene")
            _options(scene, [f.name for f in fields(Scenario) if f.name != "hold"])
            if "case" in scene and not isinstance(scene["case"], str):
                raise ValueError("expected a scene name")
            _options(
                sensor,
                (
                    "camera",
                    "gait_csv",
                    "miss_limit",
                    "gait_phase_ticks",
                    "depth_bias_m",
                    "mount_pitch_rad",
                ),
            )
            self.spec = Scenario(**scene)
            self.world = _path(self.spec)
            self.tracker = Tracker(sensor.get("miss_limit", 3))
            camera = sensor.get("camera", {})
            _options(camera, [f.name for f in fields(Camera)])
            motion = None
            if "gait_csv" in sensor:
                if not isinstance(sensor["gait_csv"], str):
                    raise ValueError("gait_csv must contain the UTF-8 recording")
                motion = motion_csv(sensor["gait_csv"].encode("utf-8"))
            self.rig = CaptureRig(
                self.spec,
                Camera(**camera),
                motion,
                mount_pitch_rad=sensor.get("mount_pitch_rad", 0.0),
                gait_phase_ticks=sensor.get("gait_phase_ticks", 0),
                depth_bias_m=sensor.get("depth_bias_m", 0.0),
            )
            self.motion_id = self.rig.motion_sha256
        else:
            _options(world, ("kind", "schedule", "side", "distance", "uniform"))
            _options(sensor, ("selector",))
            distance = world.get("distance", 3.45)
            if type(distance) not in (float, int) or not isfinite(distance) or not 0 < distance < 65:
                raise ValueError("crossing distance must fit the millimeter range image")
            if not isinstance(world.get("schedule"), str):
                raise ValueError("expected a crossing schedule")
            self.crossing = PathShift(
                world["schedule"],
                side=world.get("side", 1),
                uniform=world.get("uniform", False),
                distance=distance,
            )
            self.spec = self.crossing.control()
            self.world = dict(
                kind="crossing",
                distance=float(distance),
                stationary=world["schedule"] in ("parallel", "partition"),
            )
            self.follower = Follower(sensor.get("selector", "appearance"))

    def _time(self, index):
        if type(index) is not int or not 0 <= index / SENSOR_HZ <= self.spec.duration:
            raise ValueError("frame index outside the scenario")
        return index / SENSOR_HZ

    def capture(self, index, pose):
        """Sample both streams at a pose on the last completed motion tick."""
        time = self._time(index)
        if self.crossing is not None:
            if (
                not isinstance(pose, (tuple, list))
                or len(pose) != 3
                or any(type(v) not in (float, int) or not isfinite(v) for v in pose)
            ):
                raise ValueError("expected a finite robot pose")
            return _Packet(self._source, index, *render(self.crossing, pose, time))
        tick = index * MOTION_HZ // SENSOR_HZ
        color = self.rig.capture("rgb", time, tick, pose)
        depth = self.rig.capture("depth", time, tick, pose)
        return _Packet(self._source, index, color, depth)

    def observe(self, index, color, depth):
        """Return a public observation and view, then scoring identity, current target and diagnostics."""
        time = self._time(index)
        if index <= self._last:
            raise ValueError("observations must advance in time")
        for packet in (color, depth):
            if packet is not None and (
                not isinstance(packet, _Packet)
                or packet.source is not self._source
                or packet.index > index
            ):
                raise ValueError("expected a causal capture from this session")
        if self.crossing is not None:
            if color is not depth:
                raise ValueError("crossing detection requires an aligned color and depth capture")
            result = self._people(time, color)
        else:
            result = self._single(time, color, depth)
        self._last = index
        return result

    def _single(self, time, color, depth):
        rgb = color.color if color else {}
        ranges = depth.depth if depth else {}
        sample = SensorSample(time, rgb.get("pixels", _EMPTY), rgb.get("pan", 0.0), ranges.get("depth"))
        visible, distance, bearing = detect(self.rig.camera, sample)
        obs = self.tracker.observe(time, sample.pixels, visible, sample.depth, distance, bearing)
        meta = dict(
            rgb_visible=visible,
            rgb_status=rgb.get("status", "missing"),
            depth_valid=sample.depth is not None,
            depth_status=ranges.get("status", "missing"),
            depth_m=sample.depth,
            detections=int(visible),
        )
        actor = 1 if obs.track_id is not None else None
        return obs, _landmarks(sample.pixels), actor, self.spec.person(time)[:2], meta

    def _people(self, time, packet):
        target = self.crossing.actors(time)[0]
        if packet is None:
            if self.follower.lock is None:
                obs = Observation(time, False, None, None, None, None, ())
            else:
                selection, _ = self.follower.step(time, [])
                obs = selection.observation
            meta = dict(
                rgb_visible=False,
                rgb_status="missing",
                depth_valid=False,
                depth_status="missing",
                depth_m=None,
                detections=0,
            )
            return obs, np.zeros((48, 48, 3), dtype=np.uint8), None, target, meta

        boxes = detect_people(packet.color, packet.depth)
        reference = None
        if self.follower.lock is None:
            if packet.index != 0 or len(boxes) != 2:
                raise ValueError("enrollment requires two visible people at capture zero")
            reference = boxes[0 if self.crossing.side == 1 else -1]["box"]
        selection, objects = self.follower.step(time, boxes, reference_box=reference)
        obs = selection.observation
        chosen = next((d for d in objects if d["track"] == obs.track_id), None)
        actor = _actor(packet.mask, chosen["box"]) if chosen else None
        ranges = packet.depth[packet.depth > 0]
        meta = dict(
            rgb_visible=bool(boxes),
            rgb_status="valid" if boxes else "no_detection",
            depth_valid=bool(ranges.size),
            depth_status="valid" if ranges.size else "no_hit",
            depth_m=float(ranges.min()) / 1000 if ranges.size else None,
            detections=len(boxes),
        )
        return obs, _resize(packet.color), actor, target, meta
