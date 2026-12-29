"""Run asynchronous mobile decisions against a robot that continues moving during inference."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, replace
from math import hypot

from .scenario import (
    ACTIONS,
    GOAL,
    MOTION_HZ,
    SENSOR_HZ,
    Scenario,
    SensorSample,
    Tracker,
    _advance,
    detect,
    fixed_heading,
    recover,
    survey,
)
from .scenario_capture import CaptureRig
from .scenario_control import Pursuit, PursuitConfig
from .scenario_diagnostics import _check
from .scenario_eval import TOLERANCE_M
from .scenario_sensor import LANDMARKS, Camera, motion_id
from .scenario_timing import Inbox, Timing

FORMAT = "robodatakit.latency/1"
_EMPTY = (None,) * len(LANDMARKS)


class _Drive:
    """Latch an activity at delivery and advance the previous setpoint until that instant."""

    def __init__(self, spec, timing, controller, tuning):
        if controller not in ("fixed", "pursuit") or (controller == "fixed" and tuning is not None):
            raise ValueError("choose fixed or pursuit and tune only pursuit")
        self.spec = spec
        self.timing = timing
        self.pursuit = Pursuit(tuning) if controller == "pursuit" else None
        self.pose = (0.0, 0.0, spec.heading)
        self.tick = 0
        self.until = -1
        self.command = self.heading = None
        self.near = []
        self.confirmed = set()
        self.last_image = None

    def advance(self, now):
        """An application at t affects only motion ticks ending strictly after t."""
        end = now * MOTION_HZ // self.timing.hz
        if end <= self.tick:
            return
        cutoff = self.until * MOTION_HZ // self.timing.hz
        count = max(0, min(cutoff, end) - self.tick)
        if count:
            if self.pursuit:
                self.pose, _ = self.pursuit.advance(self.pose, self.command, count)
            else:
                self.pose = _advance(self.spec, self.pose, **self.command, steps=count)
        if self.tick + count < end:
            if self.pursuit:
                self.pose, _ = self.pursuit.advance(self.pose, None, end - self.tick - count)
            self.near.clear()
            self.confirmed.clear()
        self.tick = end

    def apply(self, now, entry, obs):
        """Use the supplied observation and current odometry. Keep the true gap for scoring."""
        t = self.timing
        if now < entry["complete"] or now != entry["due"]:
            raise ValueError("cannot apply an unfinished command or change its delivery time")
        action = entry["action"]
        near = obs.range_m is not None and obs.range_m <= GOAL
        self.until = entry["start"] + t.ticks(t.ttl_ms)
        if self.pursuit:
            # Use the nominal period, independent of future delivery or workload events.
            steps = (now + t.hz // t.decision_hz) * MOTION_HZ // t.hz - self.tick
            # An aligned image can inform another activity without supplying a second bearing.
            steering_obs = obs
            if obs.rgb:
                if entry["rgb"] == self.last_image:
                    steering_obs = replace(obs, rgb=False)
                self.last_image = entry["rgb"]
            self.command = self.pursuit.command(
                steering_obs, action, self.pose, self.spec, max(1, steps)
            )
        else:
            self.heading, target = fixed_heading(obs, action, self.pose[2], self.heading)
            self.command = dict(
                action=action, target=target, moving=obs.range_m is not None and not near
            )
        person = self.spec.person(now / t.hz)
        entry.update(status="applied", apply=now, robot=self.pose, person=person, control=self.command)
        if action == "approach" and near:
            channel = "rgb" if obs.rgb else "depth"
            source = (channel, entry[channel])
            if source not in self.confirmed:
                self.near.append(hypot(self.pose[0] - person[0], self.pose[1] - person[1]))
                self.confirmed.add(source)
        else:
            self.near.clear()
            self.confirmed.clear()


class _Episode:
    def __init__(self, spec, timing, camera, motion, controller, tuning, policy):
        self.timing = timing
        self.spec = spec
        self.camera = camera
        self.drive = _Drive(spec, timing, controller, tuning)
        self.rig = CaptureRig(
            spec,
            camera,
            motion,
            mount_pitch_rad=timing.mount_pitch_rad,
            gait_phase_ticks=timing.gait_phase_ticks,
            depth_bias_m=timing.depth_bias_m,
        )
        self.inbox = Inbox(timing)
        self.tracker = Tracker()
        self.policy = policy
        self.packets = {"rgb": [], "depth": []}
        self.history = []
        self.decisions = []
        self.skipped = []
        self.pending = deque()
        self.free = 0
        self.used = {"rgb": -1, "depth": -1}

    def capture(self, now, channel, index):
        data = self.rig.capture(channel, now / self.timing.hz, self.drive.tick, self.drive.pose)
        self.packets[channel].append(
            dict(capture=now, available=now + self.timing.delay(channel, index), accepted=None, **data)
        )

    def deliver(self, now, channel, index):
        packet = self.packets[channel][index]
        packet["accepted"] = self.inbox.deliver(channel, index, packet["capture"], now)

    def observe(self, now, selected, color, depth):
        """Measure a delivered sample. Subclasses can replace the sensing model."""
        sample = SensorSample(
            now / self.timing.hz, color.get("pixels", _EMPTY), color.get("pan", 0.0), depth.get("depth")
        )
        rgb, distance, bearing = detect(self.camera, sample)
        return self.tracker.observe(sample.time, sample.pixels, rgb, sample.depth, distance, bearing)

    def decide(self, now):
        if now < self.free:
            self.skipped.append(dict(time=now, reason="busy"))
            return
        selected = self.inbox.select(now)
        fresh = {k: i for k, i in selected.items() if i is not None and i > self.used[k]}
        if not fresh:
            self.skipped.append(dict(time=now, reason="no_new_input"))
            return
        self.used.update(fresh)
        color = {} if selected["rgb"] is None else self.packets["rgb"][selected["rgb"]]
        depth = {} if selected["depth"] is None else self.packets["depth"][selected["depth"]]
        obs = self.observe(now, selected, color, depth)
        rgb = obs.rgb
        if self.policy == "recover":
            action = recover(obs, self.history, hold=self.spec.hold)
        elif self.policy == "survey":
            action = survey(obs, self.history)
        else:
            action = self.policy(obs, tuple(self.history))
        if action not in ACTIONS:
            raise ValueError(f"expected an activity from {ACTIONS}")
        self.history.append((obs, action))
        t = self.timing
        self.free = now + t.ticks(t.inference_ms)
        entry = dict(
            start=now,
            complete=self.free,
            due=self.free + t.ticks(t.command_ms),
            apply=None,
            status="pending",
            **selected,
            track_id=obs.track_id,
            range_m=obs.range_m,
            bearing=obs.bearing,
            detected=rgb,
            action=action,
        )
        self.decisions.append(entry)
        self.pending.append((entry, obs))

    def flush(self, through):
        # Fixed inference and transport times preserve command order. The sensor queue
        # may reorder arrivals independently while these commands are in flight.
        while self.pending and self.pending[0][0]["due"] <= through:
            entry, obs = self.pending.popleft()
            now = entry["due"]
            self.drive.advance(now)
            if now - entry["start"] > self.timing.ticks(self.timing.ttl_ms):
                entry["status"] = "expired"
                continue
            self.drive.apply(now, entry, obs)
            if len(self.drive.near) == 6:
                return now
        self.drive.advance(through)
        return None

    def run(self):
        t = self.timing
        horizon = t.horizon(self.spec.duration)
        if t == Timing():
            # The synchronous reference ends on its last decision, even for a fractional horizon.
            horizon = int(self.spec.duration * SENSOR_HZ) * (t.hz // SENSOR_HZ)
        for now, kind, index in t.events(self.spec.duration):
            if now > horizon:
                break
            stop = self.flush(now)
            if stop is not None:
                return stop
            if kind == "decision":
                self.decide(now)
            elif kind.endswith("_ready"):
                self.deliver(now, kind[:-6], index)
            else:
                self.capture(now, kind, index)
        stop = self.flush(horizon)
        return horizon if stop is None else stop


def run_latency(
    spec, timing=None, *, camera=None, motion=None, controller="fixed", tuning=None, policy=None
):
    """Simulate a single policy worker. User policies receive observations and past activities only."""
    if not isinstance(spec, Scenario):
        raise ValueError("expected a Scenario")
    timing = Timing() if timing is None else timing
    if not isinstance(timing, Timing):
        raise ValueError("expected a Timing configuration")
    if policy is None:
        policy = "survey" if spec.case.startswith("wander_") else "recover"
    if not callable(policy) and policy not in ("recover", "survey"):
        raise ValueError("choose recover, survey or a callable policy")
    camera = Camera() if camera is None else camera
    episode = _Episode(spec, timing, camera, motion, controller, tuning, policy)
    end = episode.run()
    return dict(
        format=FORMAT,
        hz=timing.hz,
        timing=asdict(timing),
        scenario=asdict(spec),
        camera=asdict(camera),
        motion_sha256=episode.rig.motion_sha256,
        controller=controller,
        tuning=asdict(episode.drive.pursuit.config) if episode.drive.pursuit else None,
        policy="recorded" if callable(policy) else policy,
        packets=episode.packets,
        decisions=episode.decisions,
        skipped=episode.skipped,
        summary=_outcome(episode, end),
    )


def _outcome(episode, end):
    """Score the physical stop independently of the sensing model."""
    drive, spec, timing = episode.drive, episode.spec, episode.timing
    x, y, _ = drive.pose
    px, py, _ = spec.person(end / timing.hz)
    arrived = len(drive.near) == 6
    verified = arrived and all(abs(d - GOAL) <= TOLERANCE_M + 1e-9 for d in drive.near)
    return dict(
        end=end,
        robot=drive.pose,
        final_gap_m=hypot(x - px, y - py),
        sensor_arrival=arrived,
        verified=verified,
        losses=episode.tracker.losses,
        recoveries=max(0, episode.tracker.tracks - 1),
    )


def verify_latency(trace, *, motion=None):
    """Check causality, then independently rebuild the entire packet and command sequence."""
    if not isinstance(trace, dict) or trace.get("format") != FORMAT:
        raise ValueError("expected a latency trace")
    try:
        if trace["motion_sha256"] != (None if motion is None else motion_id(motion)):
            raise ValueError("motion_sha256 mismatch. Supply the original motion signal.")
        _integer_fields(trace, ("hz",))
        _integer_fields(trace["summary"], ("end",))
        for row in trace["skipped"]:
            _integer_fields(row, ("time",))
        for channel in ("rgb", "depth"):
            for packet in trace["packets"][channel]:
                _integer_fields(packet, ("capture", "available"))
        for i, row in enumerate(trace["decisions"]):
            _integer_fields(row, ("start", "complete", "due"))
            _integer_fields(row, ("apply", "rgb", "depth", "track_id"), nullable=True)
            for channel in ("rgb", "depth"):
                idx = row[channel]
                if idx is None:
                    continue
                packet = trace["packets"][channel][idx]
                if (
                    not packet["accepted"]
                    or not packet["capture"] <= packet["available"] <= row["start"]
                ):
                    raise ValueError(f"decision {i} uses an unavailable {channel} packet")
            if (
                row["apply"] is not None
                and not row["start"] <= row["complete"] <= row["due"] == row["apply"]
            ):
                raise ValueError(f"decision {i} applies a command before completion or outside delivery")
        policy = trace["policy"]
        if policy == "recorded":

            def policy(obs, history):
                return trace["decisions"][len(history)]["action"]

        rebuilt = run_latency(
            Scenario(**trace["scenario"]),
            Timing(**trace["timing"]),
            motion=motion,
            camera=Camera(**trace["camera"]),
            controller=trace["controller"],
            tuning=PursuitConfig(**trace["tuning"]) if trace["tuning"] is not None else None,
            policy=policy,
        )
        for key in ("decisions", "skipped"):
            _compare_rows(rebuilt.pop(key), trace[key], key)
        for channel, packets in rebuilt.pop("packets").items():
            _compare_rows(packets, trace["packets"][channel], channel)
        _check(rebuilt, trace, "trace")
    except (IndexError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"invalid latency trace ({exc})") from exc
    return dict(verified=True, policy=trace["policy"], decisions=len(trace["decisions"]))


def _integer_fields(row, names, nullable=False):
    for name in names:
        value = row[name]
        if nullable and value is None:
            continue
        if type(value) is not int or value < 0:
            raise ValueError(f"expected a nonnegative integer for {name}")


def _compare_rows(expected, actual, field):
    if len(expected) != len(actual):
        raise ValueError(f"wrong number of records in {field}")
    for i, row in enumerate(expected):
        _check(row, actual[i], f"{field}[{i}]")
