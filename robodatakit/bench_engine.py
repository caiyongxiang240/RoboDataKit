"""Advance the mobile world, observe delivered packets and apply one policy's decisions."""

from __future__ import annotations

from base64 import b64encode
from collections import deque
from dataclasses import replace
import gzip
from hashlib import sha256
import json
from math import hypot
from typing import Protocol

import numpy as np

from .batch_store import _encode, digest
from .bench_plan import CONTRACT, revision, timing_for
from .bench_score import evaluate
from .bench_sensor import Sensor
from .identity_replay import outcome
from .memory_replay import Rule, Window, STRIDE
from .mining_scene import restore
from .scenario import ACTIONS, GOAL, SENSOR_HZ
from .scenario_timing import Inbox
from .vla_scenario import APPROACH

TRACE = "robodatakit.benchmark.trace/1"


class Policy(Protocol):
    """One reset per run. Inputs contain at most two seconds of past observations."""

    def reset(self) -> None: ...

    def predict(
        self, images: np.ndarray, states: np.ndarray, times: np.ndarray, instruction: str
    ) -> str: ...


class Idle:
    """Negative control for the benchmark regression gate."""

    def reset(self):
        pass

    def predict(self, images, states, times, instruction):
        return "wait"


def policy_for(spec):
    if spec["mode"] == "rule":
        return Rule()
    if spec["mode"] == "idle":
        return Idle()
    return restore(spec)


def _samples(sensor, clock, drive):
    """Deliver in event order. Each exposure can contribute at most one observation."""
    inbox = Inbox(clock)
    streams = ("rgb", "depth")
    rates = dict(rgb=clock.rgb_hz, depth=clock.depth_hz)
    packets = {c: {} for c in streams}
    used = {c: -1 for c in streams}
    current = previous = None
    interval = SENSOR_HZ // max(rates.values())
    horizon = int(sensor.spec.duration * SENSOR_HZ)
    for tick, kind, seq in clock.events(sensor.spec.duration):
        if tick >= horizon * (clock.hz // SENSOR_HZ):
            break
        if kind in streams:
            frame = seq * SENSOR_HZ // rates[kind]
            if current is None or current.index != frame:
                drive.advance(tick)
                current = sensor.capture(frame, drive.pose)
            packets[kind][seq] = current
        elif kind.endswith("_ready"):
            c = kind[:-6]
            inbox.deliver(c, seq, seq * (clock.hz // rates[c]), tick)
        else:
            drive.advance(tick)
            chosen = inbox.select(tick)
            source = {}
            fresh = {}
            for c, i in chosen.items():
                if i is None or i <= used[c]:
                    source[c] = fresh[c] = None
                else:
                    used[c] = i
                    fresh[c] = packets[c][i]
                    capture = i * (clock.hz // rates[c])
                    source[c] = dict(index=i, capture=capture, available=capture + clock.delay(c, i))
                while packets[c]:
                    first = next(iter(packets[c]))
                    if first > used[c] and tick - first * (clock.hz // rates[c]) <= clock.ticks(
                        clock.max_age_ms
                    ):
                        break
                    del packets[c][first]
            # A slower camera is silent between exposures. Do not advance the
            # tracker or accrue another confirmation during this interval.
            held = None
            if previous is not None and not any(fresh.values()) and seq - previous[0] < interval:
                held, (last, view, actor, _, meta) = previous
                time = seq / SENSOR_HZ
                target = (
                    sensor.crossing.actors(time)[0] if sensor.crossing else sensor.spec.person(time)[:2]
                )
                sample = replace(last, time=time), view, actor, target, meta
            else:
                sample = sensor.observe(seq, fresh["rgb"], fresh["depth"])
                previous = seq, sample
            yield tick, seq, source, held, sample


def _outcome(frames):
    """Check six consecutive distinct readings on a single track and score their true gaps."""
    if not frames or frames[-1].get("held_from") is not None:
        return "timeout"
    rows = []
    for f in reversed(frames):
        if (
            f["action"] != "approach"
            or f["track"] is None
            or f["range_m"] is None
            or f["range_m"] > GOAL
            or f["track"] != frames[-1]["track"]
        ):
            return "timeout"
        if f.get("held_from") is None:
            rows.append(f)
            if len(rows) == 6:
                return outcome(rows)
    return "timeout"


def execute(job, *, policy: Policy | None = None, override=None):
    """Live execution for built-in checkpoints or an explicitly supplied Python policy."""
    if job["contract"] != CONTRACT or job["simulator"] != revision():
        raise ValueError("job requires a different simulator or policy contract")
    if override is not None and (
        job["split"] not in ("development", "validation")
        or not isinstance(override, (tuple, list))
        or len(override) != 2
        or type(override[0]) is not int
        or override[0] < 0
        or override[1] not in ACTIONS
    ):
        raise ValueError("interventions require a non-test case and a valid activity")
    sensor = Sensor(job["world"], job.get("sensor", {}))
    return _execute(job, sensor, policy, override)


def _execute(job, sensor, policy, override=None):
    """Advance an isolated rig. Development probes supply their own screen schedule."""
    from .scenario_async import _Drive

    clock = timing_for(job)
    drive = _Drive(sensor.spec, clock, job["controller"], None)
    window = Window()
    policy = policy_for(job["policy"]) if policy is None else policy
    policy.reset()
    reference = Rule()
    frames, views = [], {}
    pending = deque()
    free = 0
    active, since = "wait", None
    result = "timeout"
    changed = False
    period = clock.hz // SENSOR_HZ
    for tick, i, source, held, (obs, view, actor, target, meta) in _samples(sensor, clock, drive):
        window.add(obs, view)
        pixels = view.tobytes()
        key = sha256(pixels).hexdigest()
        if key not in views:
            views[key] = b64encode(pixels).decode("ascii")
        proposal = complete = due = None
        status = None
        if i % STRIDE == 0:
            if tick < free:
                status = "busy"
            else:
                proposal = policy.predict(*window.inputs(), APPROACH)
                if not isinstance(proposal, str) or proposal not in ACTIONS:
                    raise ValueError("expected a valid activity from the policy")
                if override is not None and i == override[0]:
                    changed = True
                    proposal = override[1]
                complete = free = tick + clock.ticks(clock.inference_ms)
                ready = complete + clock.ticks(clock.command_ms)
                due = ((ready + period - 1) // period) * period
                if due - tick > clock.ticks(clock.deadline_ms):
                    status = "expired"
                else:
                    pending.append((due, i, proposal))
                    status = "pending"
        while pending and pending[0][0] <= tick:
            _, since, active = pending.popleft()
            if since == i:
                status = "applied"
            else:
                frames[since]["status"] = "applied"
        origin = source if held is None else frames[held]["source"]
        entry = dict(
            start=tick,
            complete=tick,
            due=tick,
            action=active,
            **{c: d["index"] if d is not None else None for c, d in origin.items()},
        )
        drive.apply(tick, entry, obs)
        gap = None if target is None else hypot(target[0] - drive.pose[0], target[1] - drive.pose[1])
        teacher = reference.predict(None, np.array([r[1] for r in window.rows]), None, APPROACH)
        frames.append(
            dict(
                t=i / SENSOR_HZ,
                tick=tick,
                source=source,
                held_from=held,
                **meta,
                view_sha256=key,
                state=obs.state().tolist(),
                tracked=obs.track_id is not None,
                track=obs.track_id,
                range_m=obs.range_m,
                proposal=proposal,
                complete=complete,
                due=due,
                status=status,
                teacher=teacher,
                action=active,
                issued_frame=since,
                age_ms=None if since is None else round((i - since) * 1000 / SENSOR_HZ, 3),
                control=drive.command,
                pose=drive.pose,
                target=target,
                actor=actor,
                correct=actor == 1 and target is not None,
                gap_m=gap,
            )
        )
        result = _outcome(frames)
        if result != "timeout":
            break
    if override is not None and not changed:
        raise ValueError("intervention requires an actual decision frame")
    scene = sensor.crossing.schedule if sensor.crossing else sensor.spec.case
    return dict(
        format=TRACE,
        job=job,
        key=digest(job),
        scene=scene,
        controller=job["controller"],
        clock_hz=clock.hz,
        frames=frames,
        views=views,
        outcome=result,
    )


def simulate(job):
    return gzip.compress(_encode(execute(job)), compresslevel=2, mtime=0)


def unpack(raw, key=None):
    run = json.loads(gzip.decompress(raw))
    if (
        run["format"] != TRACE
        or digest(run["job"]) != run["key"]
        or (key is not None and run["key"] != key)
    ):
        raise ValueError("unexpected benchmark trace")
    return run


def score(raw, recovery_s=3.0):
    return evaluate(unpack(raw), recovery_s)
