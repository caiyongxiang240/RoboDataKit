"""Audit benchmark execution and separate requests, applied activities and motion."""

from __future__ import annotations

from math import hypot, isclose, isfinite

from .batch_store import digest
from .bench_engine import TRACE, _outcome
from .bench_plan import CONTRACT, timing_for
from .bench_score import evaluate
from .bench_sensor import Sensor
from .memory_replay import STRIDE
from .scenario import ACTIONS, SENSOR_HZ, Observation
from .scenario_async import _Drive
from .scenario_timing import Inbox


def _intervals(frames, predicate):
    """Yield maximal half-open runs. The terminal observation has no observed successor."""
    start = None
    for i, row in enumerate(frames):
        if predicate(row):
            if start is None:
                start = i
        elif start is not None:
            yield start, i
            start = None
    if start is not None:
        yield start, len(frames)


def _exposure(frames, recovery_s):
    wrong = list(_intervals(frames, lambda f: f["actor"] == 2 and f["action"] == "approach"))
    last = len(frames) - 1
    elapsed = sum(frames[min(stop, last)]["t"] - frames[start]["t"] for start, stop in wrong)
    complete = recovered = unresolved = censored = late = 0
    for start, stop in _intervals(frames, lambda f: not f["correct"]):
        if start == 0:
            continue  # The first sighting has no preceding loss.
        returned = stop <= last
        timely = returned and stop - start <= recovery_s * SENSOR_HZ
        full = last - start >= recovery_s * SENSOR_HZ
        complete += full
        recovered += full and timely
        unresolved += not returned
        late += returned and not timely
        censored += not returned and not full
    return dict(
        wrong_episode=bool(wrong),
        wrong_intervals=len(wrong),
        wrong_seconds=float(elapsed),
        min_gap_m=min((f["gap_m"] for f in frames if f["gap_m"] is not None), default=None),
        complete_losses=complete,
        complete_recovered=recovered,
        unresolved_losses=unresolved,
        late_recovered=late,
        censored_losses=censored,
    )


def searches(run, sweep_rad=0.05):
    """List every continuous untracked search in an audited episode.

    The proposal active at onset owns the interval. A new proposal can sustain a
    search, and one proposal can own several searches if the robot reacquires
    and loses the person again. Use (frame, search_start) to distinguish them.
    """
    if type(sweep_rad) not in (float, int) or not isfinite(sweep_rad) or sweep_rad <= 0:
        raise ValueError("expected a positive heading threshold in radians")
    frames = run["frames"]
    earliest = 2 if run["scene"] == "departure" else 0

    def searching(f):
        return f["t"] >= earliest and f["action"] == "wander" and not f["tracked"]

    rows = []
    for start, stop in _intervals(frames, searching):
        heading = frames[start]["pose"][2]
        swept = None
        extent = 0.0
        # A command issued at i first affects pose i+1, including the next activity's
        # initial pose. Both controllers store unwrapped heading in radians.
        end = min(stop, len(frames) - 1)
        for i in range(start + 1, end + 1):
            extent = max(extent, abs(frames[i]["pose"][2] - heading))
            if swept is None and extent >= sweep_rad:
                swept = i
        rows.append(
            dict(
                frame=frames[start]["issued_frame"],
                search_start=start,
                search_end=end,
                swept_frame=swept,
                sweep_rad=extent,
            )
        )
    return rows


def _decisions(frames, clock):
    """Derive eligibility, dispatch and delivery independently from the observation clock."""
    period = clock.hz // SENSOR_HZ
    free = 0
    schedule = {}
    since = None
    active = "wait"
    events = {}
    for i, f in enumerate(frames):
        tick = i * period
        complete = due = status = proposal = None
        if i % STRIDE == 0:
            if tick < free:
                status = "busy"
            else:
                proposal = f["proposal"]
                if proposal not in ACTIONS:
                    raise ValueError(f"missing or invalid policy proposal at frame {i}")
                free = complete = tick + clock.ticks(clock.inference_ms)
                ready = complete + clock.ticks(clock.command_ms)
                delivery = -(-ready // period)
                due = delivery * period
                if due - tick > clock.ticks(clock.deadline_ms):
                    status = "expired"
                elif delivery >= len(frames):
                    status = "pending"
                else:
                    status = "applied"
                    schedule[delivery] = i, proposal
                events[i] = dict(
                    frame=i,
                    proposal=proposal,
                    status=status,
                    complete=complete,
                    due=due,
                    applied_frame=delivery if status == "applied" else None,
                    search_start=None,
                    search_end=None,
                    swept_frame=None,
                    sweep_rad=None,
                )
        since, active = schedule.pop(i, (since, active))
        expected = dict(
            t=i / SENSOR_HZ,
            tick=tick,
            proposal=proposal,
            status=status,
            complete=complete,
            due=due,
            issued_frame=since,
            action=active,
            age_ms=None if since is None else round((i - since) * 1000 / SENSOR_HZ, 3),
        )
        for field, value in expected.items():
            if type(f[field]) is not type(value) or f[field] != value:
                raise ValueError(f"inconsistent {field} at frame {i}")
    return events


def _packets(clock, duration):
    """Reconstruct fresh captures from their arrival order without rendering any views."""
    periods = dict(rgb=clock.hz // clock.rgb_hz, depth=clock.hz // clock.depth_hz)
    interval = SENSOR_HZ // max(clock.rgb_hz, clock.depth_hz)
    used = dict(rgb=-1, depth=-1)
    previous = None
    inbox = Inbox(clock)
    for tick, kind, seq in clock.events(duration):
        if kind.endswith("_ready"):
            channel = kind[:-6]
            inbox.deliver(channel, seq, seq * periods[channel], tick)
        if kind != "decision":
            continue
        source = {}
        for channel, index in inbox.select(tick).items():
            source[channel] = None
            if index is not None and index > used[channel]:
                used[channel] = index
                capture = periods[channel] * index
                source[channel] = dict(
                    index=index, capture=capture, available=capture + clock.delay(channel, index)
                )
        held = None
        if previous is not None and seq - previous < interval and not any(source.values()):
            held = previous
        else:
            previous = seq
        yield source, held


def _matches(actual, expected, tolerance=1e-10):
    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and actual.keys() == expected.keys()
            and all(_matches(actual[k], v, tolerance) for k, v in expected.items())
        )
    if type(expected) is float:
        return type(actual) in (float, int) and isclose(actual, expected, rel_tol=0, abs_tol=tolerance)
    return type(actual) is type(expected) and actual == expected


def _observation(frames, i, source, held, crossing):
    """Validate the fresh or held sample and reconstruct its controller input."""
    f = frames[i]
    if not _matches(f["source"], source) or not _matches(f["held_from"], held):
        raise ValueError(f"inconsistent sensor lineage at frame {i}")
    if held is not None:
        for field in (
            "state",
            "track",
            "range_m",
            "actor",
            "view_sha256",
            "rgb_visible",
            "rgb_status",
            "depth_status",
            "depth_m",
            "depth_valid",
            "detections",
        ):
            if f[field] != frames[held][field]:
                raise ValueError(f"held observation changes {field} at frame {i}")
        source = frames[held]["source"]
    time = f["t"]
    tracked = f["track"] is not None
    rgb = tracked if crossing else f["rgb_visible"]
    obs = Observation(
        time, rgb, f["depth_m"], f["track"], f["range_m"], f["state"][3] if rgb else None, ()
    )
    if (
        f["tracked"] is not tracked
        or f["state"] != obs.state().tolist()
        or f["actor"] not in (None, 0, 1, 2)
        or tracked != (f["actor"] is not None)
        or (not crossing and tracked and f["actor"] != 1)
        or (f["rgb_visible"] and source["rgb"] is None)
        or (f["depth_valid"] and source["depth"] is None)
    ):
        raise ValueError(f"inconsistent observation at frame {i}")

    return obs, source


def _verify(run, clock, sensor=None):
    """Restore the controller from recorded observations and integrate the validated setpoints."""
    job, frames = run["job"], run["frames"]
    if sensor is None:
        sensor = Sensor(job["world"], job.get("sensor", {}))
    scene = sensor.crossing.schedule if sensor.crossing else sensor.spec.case
    horizon = int(sensor.spec.duration * SENSOR_HZ)
    if (
        run["format"] != TRACE
        or job["contract"] != CONTRACT
        or run["key"] != digest(job)
        or run["controller"] != job["controller"]
        or run["scene"] != scene
        or run["clock_hz"] != clock.hz
        or len(frames) > horizon
        or (run["outcome"] == "timeout" and len(frames) != horizon)
    ):
        raise ValueError("trace header or duration contradicts the simulation job")

    drive = _Drive(sensor.spec, clock, run["controller"], None)
    packets = _packets(clock, sensor.spec.duration)
    seen = []
    for i, f in enumerate(frames):
        obs, source = _observation(frames, i, *next(packets), sensor.crossing)
        time, tick = f["t"], f["tick"]
        drive.advance(tick)
        if len(f["pose"]) != 3 or not all(_matches(x, y) for x, y in zip(f["pose"], drive.pose)):
            raise ValueError(f"inconsistent integrated pose at frame {i}")
        target = sensor.crossing.actors(time)[0] if sensor.crossing else sensor.spec.person(time)[:2]
        gap = None if target is None else hypot(target[0] - drive.pose[0], target[1] - drive.pose[1])
        if (
            (None if f["target"] is None else tuple(f["target"])) != target
            or not _matches(f["gap_m"], gap)
            or f["correct"] is not (f["actor"] == 1 and target is not None)
        ):
            raise ValueError(f"inconsistent target or distance at frame {i}")

        entry = dict(
            start=tick,
            complete=tick,
            due=tick,
            action=f["action"],
            **{c: v["index"] if v else None for c, v in source.items()},
        )
        drive.apply(tick, entry, obs)
        control = f["control"]
        # The public state stores bearing in float32. Allow its rounding in steering
        # calculations, then integrate the recorded full-precision command.
        if not _matches(control, drive.command, 1e-6):
            raise ValueError(f"inconsistent control at frame {i}")
        drive.command = control
        seen.append(f)
        if i + 1 < len(frames) and _outcome(seen) != "timeout":
            raise ValueError(f"trace continues after termination at frame {i}")


def analyze(run, recovery_s=3.0, sweep_rad=0.05, *, sensor=None):
    """Validate a live or decoded episode and return metrics and one row per actual policy call.

    A paired scene supplies its isolated rig to replay the correct actor paths and turn rate.
    An event's applied_frame marks delivery of any activity. The episode's applied_frame
    marks the first untracked wander, which can begin while an older command is active.
    search_end indexes the last pose measured under the search command.
    """
    try:
        frames = run["frames"]
        if not frames:
            raise ValueError("an execution audit requires observations")
        clock = timing_for(run["job"])
        events = _decisions(frames, clock)
        score = evaluate(run, recovery_s)
        _verify(run, clock, sensor)
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ValueError("malformed execution evidence") from exc
    scans = searches(run, sweep_rad)
    for scan in scans:
        # A single proposal can outlast a brief reacquisition. Keep its first
        # scan with measured motion, or the earliest attempt if no scan qualifies.
        event = events[scan["frame"]]
        if event["search_start"] is None or (
            event["swept_frame"] is None and scan["swept_frame"] is not None
        ):
            event.update(scan)
    score.update(
        requested_frame=score["first_search"],
        applied_frame=scans[0]["search_start"] if scans else None,
        swept_frame=next((s["swept_frame"] for s in scans if s["swept_frame"] is not None), None),
        search_intervals=len(scans),
        max_sweep_rad=max((s["sweep_rad"] for s in scans), default=None),
        applied=sum(e["status"] == "applied" for e in events.values()),
        pending=sum(e["status"] == "pending" for e in events.values()),
        **_exposure(frames, recovery_s),
    )
    return score, list(events.values())
