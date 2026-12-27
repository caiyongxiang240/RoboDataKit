"""Schedule reproducible sensor outages on the simulator's measurement clock."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import replace

from .scenario import SENSOR_HZ, Scenario


def inject_outages(spec: Scenario, frames: Iterable[int], sensor: str = "both") -> Scenario:
    """Mask the selected zero-based sensor frames without changing the input scenario.

    Consecutive indices form a single half-open interval in seconds. The last possible
    observation occurs at floor(duration * SENSOR_HZ), unless the robot stops earlier.
    """
    if not isinstance(spec, Scenario):
        raise ValueError("expected a Scenario")
    if not isinstance(sensor, str) or sensor not in ("rgb", "depth", "both"):
        raise ValueError("sensor must be rgb, depth or both")
    if isinstance(frames, (str, bytes, bytearray, Mapping)) or not isinstance(frames, Iterable):
        raise ValueError("frames must be an iterable of sensor indices")

    last = int(spec.duration * SENSOR_HZ)
    indices = set()
    for index in frames:
        if type(index) is not int or not 0 <= index <= last:
            raise ValueError(f"frame indices must be integers from 0 to {last}")
        if index in indices:
            raise ValueError("frame indices must be unique")
        indices.add(index)

    windows = []
    for index in sorted(indices):
        if windows and windows[-1][1] == index:
            windows[-1][1] += 1
        else:
            windows.append([index, index + 1])
    added = tuple((start / SENSOR_HZ, stop / SENSOR_HZ, sensor) for start, stop in windows)
    return replace(spec, outages=spec.outages + added)
