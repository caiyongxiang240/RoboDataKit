"""Build a standalone, synchronized inspection of mobile policy decisions."""

from math import isclose, isfinite
from pathlib import Path

import numpy as np

from .reports import write_standalone
from .scenario import ACTIONS, MOTION_HZ, SENSOR_HZ
from .scenario_eval import score_trace
from .scenario_replay import _geometry
from .scenario_sensor import LINKS, Camera, depth_map, depth_rays, project


def _reading(value):
    if value is not None and (type(value) not in (int, float) or not isfinite(value)):
        raise ValueError("expected a finite measurement or null")
    return value


def _returns(lens, rays, geometry, row):
    """Pack contiguous depth returns as [first pixel, millimeters, ...] in row-major order."""
    if "depth_hits" not in row:
        return None  # Older traces recorded only the closest return.
    if row.get("depth_masked"):
        if row["depth_hits"] != 0:
            raise ValueError("blocked depth cannot have valid returns")
        return []
    flat = depth_map(lens, rays, *geometry).ravel()
    valid = np.flatnonzero(np.isfinite(flat))
    if (
        len(valid) != row["depth_hits"]
        or bool(valid.size) != (row["depth"] is not None)
        or (valid.size and not isclose(flat[valid].min(), row["depth"]))
    ):
        raise ValueError("depth readings disagree with the recorded geometry")
    if not valid.size:
        return []
    chunks = np.split(valid, np.flatnonzero(np.diff(valid) != 1) + 1)
    return [[int(c[0]), *np.rint(flat[c] * 1000).astype(int).tolist()] for c in chunks]


def _run(name, trace):
    if not isinstance(name, str) or not name.strip() or not trace["frames"]:
        raise ValueError("each run requires a name and at least one frame")
    lens = Camera(**trace["camera"])
    rays = depth_rays(lens)
    frames, losses, recoveries = [], [], []
    previous = None
    for i, row in enumerate(trace["frames"]):
        center, axes, person = _geometry(row, i)
        robot = row["robot"]
        track = row["track_id"]
        if (
            len(robot) != 3
            or any(_reading(v) is None for v in robot)
            or row["action"] not in ACTIONS
            or type(row["rgb"]) is not bool
            or (row.get("rgb_masked") and row["rgb"])
            or (row.get("depth_masked") and row["depth"] is not None)
            or (track is not None and (type(track) is not int or track < 1))
        ):
            raise ValueError(f"invalid pose, decision or detection in frame {i}")
        if previous is not None and track is None:
            losses.append(i)
        if previous is None and track is not None and losses:
            recoveries.append(i)
        previous = track
        # Keep partial visibility distinct from the detector accepting a full person.
        points = () if row.get("rgb_masked") else project(lens, center, axes, person)
        controls = row.get("control") or {}
        scores = row.get("scores")
        if scores is not None and (
            len(scores) != len(ACTIONS) or any(_reading(v) is None for v in scores)
        ):
            raise ValueError(f"invalid decision scores in frame {i}")
        frames.append(
            dict(
                robot=robot,
                person=person[:2].tolist(),
                points=[None if p is None else [round(x, 2) for x in p] for p in points],
                track=track,
                rgb=row["rgb"],
                depth=_reading(row["depth"]),
                grid=_returns(lens, rays, (center, axes, person), row),
                range=_reading(row["range_m"]),
                bearing=_reading(row["bearing"]),
                colorOff=bool(row.get("rgb_masked")),
                depthOff=bool(row.get("depth_masked")),
                action=row["action"],
                scores=scores,
                speed=_reading(controls.get("speed_m_s")),
                yaw=_reading(controls.get("yaw_rate_rad_s")),
            )
        )
    instruction = (trace.get("policy") or {}).get("instruction")
    if type(trace["summary"]["success"]) is not bool or (
        instruction is not None and not isinstance(instruction, str)
    ):
        raise ValueError("expected a Boolean outcome and an optional instruction string")
    scene = trace.get("scene_name", trace["scenario"]["case"])
    if not isinstance(scene, str) or not scene.strip():
        raise ValueError("expected a nonempty scene name")
    return dict(
        name=name,
        scene=scene,
        verified=score_trace(trace)["verified_arrival"],
        instruction=instruction,
        arrived=trace["summary"]["success"],
        losses=losses,
        recoveries=recoveries,
        frames=frames,
    )


def write_trace_report(traces, output):
    """Compare named runs on a shared sensor clock. No raw recordings or model files enter the page."""
    if not traces:
        raise ValueError("provide at least one named trace")
    report = dict(
        hz=SENSOR_HZ,
        motionHz=MOTION_HZ,
        actions=ACTIONS,
        links=LINKS,
        runs=[_run(name, trace) for name, trace in traces.items()],
    )
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_standalone(
        report, Path(__file__).parent, None, output, "scenario.html", "___SCENARIOS_JSON___"
    )
    return output
