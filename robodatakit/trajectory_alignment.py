"""Translate verified sensor selections into observation tensors and an integer event ledger."""

from __future__ import annotations

from bisect import bisect_right

import numpy as np
import pyarrow as pa

from .conversion_model import Camera, Dataset, Episode
from .scenario import ACTIONS, SENSOR_HZ
from .scenario_sensor import draw_view

FRONT = "observation.images.front"
SHAPE = (120, 160, 3)
STATE = {
    "tracking": "flag",
    "range_valid": "flag",
    "range_m": "m",
    "bearing_valid": "flag",
    "bearing_rad": "rad",
    "detected": "flag",
    "rgb_present": "flag",
    "rgb_age_s": "s",
    "depth_valid": "flag",
    "depth_m": "m",
    "depth_age_s": "s",
    "elapsed_s": "s",
}
TASKS = {
    "recover": "Find the person and approach them.",
    "survey": "Survey the scene.",
    "recorded": "Reproduce the recorded mobile activity.",
}
_CLOCKS = ("rgb", "depth")
_EVENTS = ("start", "complete", "due", "apply")


def _selection(trace, row, channel):
    index = row[channel]
    if index is None:
        return {}
    packet = trace["packets"][channel][index]
    if not packet["accepted"] or not packet["capture"] <= packet["available"] <= row["start"]:
        raise ValueError(f"unavailable {channel} packet {index} at tick {row['start']}")
    return packet


def _image(packet):
    if not packet or packet["masked"]:
        return np.zeros(SHAPE, dtype=np.uint8)
    points = tuple(tuple(p) if p else None for p in packet["pixels"])
    # Sample the original landmark raster at (4u, 4v). The same scale applies to intrinsics.
    return np.ascontiguousarray(draw_view(points)[::4, ::4])


def observation_state(row, rgb, depth, hz, previous):
    """Use only current measurements and elapsed time since the previous decision."""
    now = row["start"]
    visible = bool(rgb) and not rgb["masked"]
    measured = depth.get("depth") is not None
    return [
        row["track_id"] is not None,
        row["range_m"] is not None,
        row["range_m"] or 0,
        row["bearing"] is not None,
        row["bearing"] or 0,
        row["detected"],
        visible,
        (now - rgb["capture"]) / hz if visible else 0,
        measured,
        depth.get("depth") or 0,
        (now - depth["capture"]) / hz if measured else 0,
        (now - previous) / hz,
    ]


def _episode(trace, number, task, ledger):
    hz, decisions = trace["hz"], trace["decisions"]
    if not decisions:
        raise ValueError(f"episode {number} has no decisions")
    states, actions = [], []
    previous = decisions[0]["start"]
    for index, row in enumerate(decisions):
        rgb, depth = (_selection(trace, row, k) for k in _CLOCKS)
        states.append(observation_state(row, rgb, depth, hz, previous))
        previous = row["start"]
        actions.append([row["action"] == activity for activity in ACTIONS])
        entry = dict(episode_index=number, frame_index=index, hz=hz, status=row["status"])
        entry.update({k: row[k] for k in _EVENTS})
        for channel, packet in zip(_CLOCKS, (rgb, depth)):
            entry[channel] = row[channel]
            for field in ("capture", "available", "status"):
                entry[f"{channel}_{field}"] = packet.get(field)
        ledger.append(entry)

    # LeRobot uses regular playback time. The ledger records physical times even
    # when inference skips a decision slot or two decisions reuse the same image.
    clock = np.arange(len(decisions), dtype=np.float64) / SENSOR_HZ

    def frames():
        for stamp, row in zip(clock, decisions):
            yield stamp, _image(_selection(trace, row, "rgb"))

    return Episode(
        source_episode=number,
        source_frame=np.arange(len(decisions), dtype=np.int64),
        time=clock,
        state_time=clock,
        state=np.asarray(states, dtype=np.float32),
        action=np.asarray(actions, dtype=np.float32),
        task_index=np.full(len(decisions), task, dtype=np.int64),
        cameras={FRONT: Camera(SHAPE, frames)},
    )


def align_trajectories(traces, records):
    """Pack complete decisions in split order. Keep exposure and execution on separate clocks."""
    train = sum(r["split"] == "train" for r in records)
    tasks = list(dict.fromkeys(TASKS[t["policy"]] for t in traces))
    meta = dict(
        fps=SENSOR_HZ,
        robot_type="mobile",
        tasks=tasks,
        splits={"train": f"0:{train}", "validation": f"{train}:{len(traces)}"},
        state={"names": list(STATE), "units": list(STATE.values())},
        action={"names": list(ACTIONS), "units": ["indicator"] * len(ACTIONS)},
        control_mode="requested_activity",
        calibration={
            FRONT: {
                "source_size": [640, 480],
                "pixel_stride": 4,
                "per_episode": [t["camera"] for t in traces],
            }
        },
    )
    ledger = []
    episodes = [_episode(t, i, tasks.index(TASKS[t["policy"]]), ledger) for i, t in enumerate(traces)]
    # Nullable fields keep their declared type even when a sensor never arrives.
    schema = pa.schema(
        [(key, pa.string() if key.endswith("status") else pa.int64()) for key in ledger[0]]
    )
    return Dataset(meta, episodes), pa.Table.from_pylist(ledger, schema=schema)


def alignment_counts(traces):
    """Count unavailable packets under a capture-only join and under the verified selection."""
    result = {}
    for channel in _CLOCKS:
        selected = unavailable = naive = 0
        for trace in traces:
            packets = trace["packets"][channel]
            ticks = [p["capture"] for p in packets]
            for row in trace["decisions"]:
                now = row["start"]
                recent = bisect_right(ticks, now) - 1
                if recent >= 0 and packets[recent]["available"] > now:
                    naive += 1
                if row[channel] is not None:
                    selected += 1
                    unavailable += packets[row[channel]]["available"] > now
        result[channel] = dict(
            selected=selected, unavailable=unavailable, capture_only_unavailable=naive
        )
    return result
