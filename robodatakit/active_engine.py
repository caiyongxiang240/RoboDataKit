"""Drive paired scenes with a latched activity and an optional signed search direction."""

from __future__ import annotations

from base64 import b64decode, b64encode
from collections import deque
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from math import hypot
from pathlib import Path

import numpy as np

from . import bench_events, pair_observe, pair_world
from .batch_store import _encode, digest
from .bench_engine import TRACE, _outcome, _samples
from .bench_plan import timing_for
from .bench_score import evaluate
from .memory_replay import STRIDE, WINDOW, Rule, Window
from .scenario import ACTIONS, SENSOR_HZ
from .scenario_async import _Drive
from .vla_scenario import APPROACH

_ENGINE = sha256(Path(__file__).read_bytes()).hexdigest()


def job_for(case, future, spec, *, controller="fixed", inference_ms=0):
    """Bind the policy, turn interface and inference latency to the original paired job."""
    if controller not in ("fixed", "pursuit"):
        raise ValueError("choose fixed or pursuit steering")
    job = pair_world.job_for(case, future, spec, custom=True)
    job.update(controller=controller, engine=_ENGINE)
    job["timing"]["inference_ms"] = inference_ms
    timing_for(job)
    return job


def _exposure(frames, i, pose, source):
    """The benchmark camera and observation clocks share the same 15 Hz frame indices."""
    packet = source["rgb"]
    if packet is None:
        return pose, np.nan
    j = packet["index"]
    if type(j) is not int or not 0 <= j <= i:
        raise ValueError("the exposure must precede or coincide with the observation")
    return (frames[j]["pose"] if j < i else pose), j / SENSOR_HZ


def inputs(run):
    """Reconstruct the public numerical stream for fitting, including legacy paired traces."""
    frames = run["frames"]
    poses, times = zip(*(_exposure(frames, i, f["pose"], f["source"]) for i, f in enumerate(frames)))
    return dict(
        states=np.asarray([f["state"] for f in frames], dtype=np.float32),
        times=np.asarray([f["t"] for f in frames], dtype=float),
        odometry=np.asarray(poses, dtype=float),
        captures=np.asarray(times, dtype=float),
    )


def _check(decision):
    if not isinstance(decision, dict) or decision.get("action") not in ACTIONS:
        raise ValueError("expected an activity decision")
    turn = decision.get("turn")
    if type(turn) is not int or turn not in (-1, 0, 1) or (turn and decision["action"] != "wander"):
        raise ValueError("only a search can request a signed turn")
    _encode(decision)  # All diagnostics must be finite JSON values.


class _Steering(_Drive):
    """Keep the original travel speed, search magnitude and controller acceleration limits."""

    def __init__(self, spec, clock, controller):
        super().__init__(spec, clock, controller, None)
        self.settings = {s: replace(spec, turn=s * abs(spec.turn)) for s in (-1, 1)}
        self.settings[0] = spec

    def apply_activity(self, tick, source, obs, action, turn):
        self.spec = self.settings[turn]
        entry = dict(
            start=tick,
            complete=tick,
            due=tick,
            action=action,
            **{c: d["index"] if d else None for c, d in source.items()},
        )
        self.apply(tick, entry, obs)
        if turn:
            if self.pursuit:
                # Pursuit can retain its own search sign across a loss. Override only the yaw request.
                self.command["target_yaw_rate_rad_s"] = self.spec.turn
            else:
                # The fixed integrator takes its yaw rate from the scene settings.
                return dict(self.command, search_yaw_rate_rad_s=self.spec.turn)
        return self.command


def simulate(case, future, spec, policy, *, controller="fixed", inference_ms=0):
    """Run a live feedback loop. Only accepted calls can enqueue a new activity and turn."""
    job = job_for(case, future, spec, controller=controller, inference_ms=inference_ms)
    sensor = pair_world.rig(case, future)
    clock = timing_for(job)
    drive = _Steering(sensor.spec, clock, controller)
    policy.reset()
    window = Window()
    poses, captures = deque(maxlen=WINDOW), deque(maxlen=WINDOW)
    reference = Rule()
    frames, views = [], {}
    pending = deque()
    free = 0
    active, turn, since = "wait", 0, None
    period = clock.hz // SENSOR_HZ
    for tick, i, source, held, (obs, view, actor, target, meta) in _samples(sensor, clock, drive):
        window.add(obs, view)
        pose, capture = _exposure(frames, i, drive.pose, source)
        poses.append(pose)
        captures.append(capture)
        pixels = view.tobytes()
        key = sha256(pixels).hexdigest()
        if key not in views:
            views[key] = b64encode(pixels).decode("ascii")
        decision = proposal = complete = due = status = None
        if i % STRIDE == 0:
            if tick < free:
                status = "busy"
            else:
                decision = deepcopy(
                    policy.decide(*window.inputs(), np.asarray(poses), np.asarray(captures))
                )
                _check(decision)
                proposal = decision["action"]
                complete = free = tick + clock.ticks(clock.inference_ms)
                ready = complete + clock.ticks(clock.command_ms)
                due = ((ready + period - 1) // period) * period
                if due - tick > clock.ticks(clock.deadline_ms):
                    status = "expired"
                else:
                    pending.append((due, i, proposal, decision["turn"]))
                    status = "pending"
        while pending and pending[0][0] <= tick:
            _, since, active, turn = pending.popleft()
            if since == i:
                status = "applied"
            else:
                frames[since]["status"] = "applied"
        control = drive.apply_activity(tick, source, obs, active, turn)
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
                decision=decision,
                proposal=proposal,
                complete=complete,
                due=due,
                status=status,
                teacher=teacher,
                action=active,
                turn=turn,
                issued_frame=since,
                age_ms=None if since is None else round((i - since) * 1000 / SENSOR_HZ, 3),
                control=control,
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
    return dict(
        format=TRACE,
        job=job,
        key=digest(job),
        scene=sensor.crossing.schedule,
        controller=controller,
        clock_hz=clock.hz,
        frames=frames,
        views=views,
        outcome=result,
    )


class _Tape:
    """Keep the original requests fixed while a different controller changes the observations."""

    def __init__(self, frames):
        self.frames = frames

    def reset(self):
        pass

    def decide(self, images, states, times, odometry, captures):
        i = round(times[-1] * SENSOR_HZ)
        if i >= len(self.frames):
            return dict(action="wait", turn=0)
        d = self.frames[i]["decision"]
        return dict(action=d["action"], turn=d["turn"])


def replay(run, controller):
    """Compare controllers on the common horizon. Wait after the last recorded frame."""
    job = run["job"]
    if "replay_of" in job or controller == job["controller"]:
        raise ValueError("replay requires a live trajectory and a different controller")
    result = simulate(
        job["pair"],
        job["future"],
        job["policy"],
        _Tape(run["frames"]),
        controller=controller,
        inference_ms=job["timing"]["inference_ms"],
    )
    result["job"]["replay_of"] = job["controller"]
    result["key"] = digest(result["job"])
    result["replay"] = dict(
        source=run["key"],
        frames=len(run["frames"]),
        requests=sum(f["decision"] is not None for f in run["frames"]),
    )
    return result


def _check_tape(run, live, horizon):
    """Check the replay horizon and, when supplied, each request against its live source."""
    meta = run["replay"]
    length = meta["frames"]
    count = meta["requests"]
    if (
        type(length) is not int
        or not 0 < length <= horizon
        or type(count) is not int
        or not 0 < count <= length
    ):
        raise ValueError("invalid replay horizon")
    if live is not None and (
        meta["source"] != live["key"]
        or live["key"] != digest(live["job"])
        or length != len(live["frames"])
        or count != sum(f["decision"] is not None for f in live["frames"])
    ):
        raise ValueError("replay does not match its live source")
    for i, frame in enumerate(run["frames"]):
        if i >= length:
            if frame["decision"] is not None and frame["decision"] != dict(action="wait", turn=0):
                raise ValueError("expected waiting after the end of the source trajectory")
        elif live is not None:
            decision = live["frames"][i]["decision"]
            expected = (
                None if decision is None else dict(action=decision["action"], turn=decision["turn"])
            )
            if frame["decision"] != expected:
                raise ValueError(f"replay changed a live request at frame {i}")


def _verify(run, clock, live):
    job, frames = run["job"], run["frames"]
    case, future = job["pair"], job["future"]
    expected = job_for(
        case, future, job["policy"], controller=job["controller"], inference_ms=clock.inference_ms
    )
    sensor = pair_world.rig(case, future)
    horizon = int(sensor.spec.duration * SENSOR_HZ)
    if "replay_of" in job:
        source = job["replay_of"]
        if (
            source not in ("fixed", "pursuit")
            or source == job["controller"]
            or (run["replay"]["source"] != digest(dict(expected, controller=source)))
        ):
            raise ValueError("invalid replay source")
        expected["replay_of"] = source
        _check_tape(run, live, horizon)
    elif live is not None:
        raise ValueError("only a replay can have a source")
    if (
        run["format"] != TRACE
        or digest(job) != run["key"]
        or run["key"] != digest(expected)
        or ("replay" in run) != ("replay_of" in job)
        or run["scene"] != sensor.crossing.schedule
        or run["controller"] != job["controller"]
        or run["clock_hz"] != clock.hz
        or not 0 < len(frames) <= horizon
        or (run["outcome"] == "timeout" and len(frames) != horizon)
    ):
        raise ValueError("inconsistent active trajectory header or horizon")
    if set(run["views"]) != {f["view_sha256"] for f in frames}:
        raise ValueError("inconsistent trajectory image references")
    for key, value in run["views"].items():
        view = b64decode(value, validate=True)
        if len(view) != 48 * 48 * 3 or sha256(view).hexdigest() != key:
            raise ValueError("inconsistent trajectory image")
    drive = _Steering(sensor.spec, clock, job["controller"])
    packets = bench_events._packets(clock, sensor.spec.duration)
    seen = []
    for i, f in enumerate(frames):
        if f["proposal"] is not None:
            _check(f["decision"])
            if f["proposal"] != f["decision"]["action"]:
                raise ValueError("the stored activity differs from the decision")
        elif f["decision"] is not None:
            raise ValueError("unexpected decision outside an accepted policy call")
        issuer = f["issued_frame"]
        turn = 0 if issuer is None else frames[issuer]["decision"]["turn"]
        if type(f["turn"]) is not int or f["turn"] != turn:
            raise ValueError(f"inconsistent delivered turn at frame {i}")
        obs, source = bench_events._observation(frames, i, *next(packets), True)
        drive.advance(f["tick"])
        if len(f["pose"]) != 3 or not all(
            bench_events._matches(x, y) for x, y in zip(f["pose"], drive.pose)
        ):
            raise ValueError(f"inconsistent pose at frame {i}")
        target = sensor.crossing.actors(f["t"])[0]
        gap = None if target is None else hypot(target[0] - drive.pose[0], target[1] - drive.pose[1])
        if (
            (None if f["target"] is None else tuple(f["target"])) != target
            or not bench_events._matches(f["gap_m"], gap)
            or f["correct"] is not (f["actor"] == 1 and target is not None)
        ):
            raise ValueError(f"inconsistent target at frame {i}")
        expected_control = drive.apply_activity(f["tick"], source, obs, f["action"], turn)
        if not bench_events._matches(f["control"], expected_control, 1e-6):
            raise ValueError(f"inconsistent steering at frame {i}")
        # Recorded bearings use float32. Continue integrating the checked full-precision command.
        drive.command = {k: f["control"][k] for k in drive.command}
        seen.append(f)
        if i + 1 < len(frames) and _outcome(seen) != "timeout":
            raise ValueError("trajectory continues after termination")


def audit(run, *, source=None):
    """Reconstruct command delivery, steering and physical scores from recorded observations."""
    try:
        clock = timing_for(run["job"])
        frames = run["frames"]
        events = bench_events._decisions(frames, clock)
        _verify(run, clock, source)
        score = evaluate(run)
        scans = bench_events.searches(run)
        return dict(
            score,
            requested_frame=score["first_search"],
            applied_frame=scans[0]["search_start"] if scans else None,
            swept_frame=next((s["swept_frame"] for s in scans if s["swept_frame"] is not None), None),
            search_intervals=len(scans),
            max_sweep_rad=max((s["sweep_rad"] for s in scans), default=None),
            applied=sum(e["status"] == "applied" for e in events.values()),
            pending=sum(e["status"] == "pending" for e in events.values()),
            **bench_events._exposure(frames, 3.0),
        )
    except (KeyError, IndexError, TypeError, AttributeError, StopIteration) as exc:
        raise ValueError("malformed active trajectory") from exc


def compare(left, right):
    """Equal decision windows require equal forecasts, activities and signed turns."""
    observed = pair_observe.compare(left, right, left["job"]["pair"]["clear_frame"])
    for i, (a, b) in enumerate(zip(left["frames"], right["frames"])):
        if i == observed["decision_frame"]:
            break
        if _encode(a["decision"]) != _encode(b["decision"]) or a["turn"] != b["turn"]:
            raise ValueError(f"active decision diverged during the common prefix at frame {i}")
    return observed
