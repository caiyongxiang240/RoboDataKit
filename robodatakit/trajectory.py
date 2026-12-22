"""Optional streaming trajectory diagnostics. Time in seconds, raw coordinate units.

The caller supplies position channels in observation.state and a separate action
vector. No inference of radians, actuator limits, or equivalence of the vectors.
"""

from collections import deque
from dataclasses import dataclass
import math
from typing import Optional

import numpy as np


def outside_interval(dt, nominal, tolerance):
    """Match the v0.1 sampling warning, including the one-microsecond cushion."""
    return abs(dt - nominal) > tolerance * nominal + 1e-6


def _number(x):
    return type(x) in (int, float) and math.isfinite(x)


def _limits(spec, n, name):
    """Broadcast scalar or accept a per-axis list. None in a list masks an axis."""
    if spec is None:
        return None
    values = spec if isinstance(spec, list) else [spec] * n
    if len(values) != n or not any(x is not None for x in values):
        raise ValueError(f"{name}: expected {n} limits with at least one active axis")
    if any(x is not None and (not _number(x) or x < 0) for x in values):
        raise ValueError(f"{name}: use nonnegative finite limits or null to mask an axis")
    return np.array([np.inf if x is None else x for x in values], dtype=np.float64)


def _vector(values, size):
    if not isinstance(values, list) or len(values) != size or not all(_number(x) for x in values):
        return None
    return np.asarray(values, dtype=np.float64)


@dataclass
class Sample:
    loc: dict
    t: float
    q: Optional[np.ndarray]
    u: Optional[np.ndarray]


class IdleWindow:
    """Find non-overlapping, low-speed segments with bounded position spread."""

    def __init__(self, speed, span, seconds, flag):
        self.speed, self.span, self.seconds = speed, span, seconds
        self.mask = np.isfinite(speed)
        self.flag = flag
        self.total = 0.0
        self.pending = deque()
        self.first = self.last = None
        self.qualified = False

    def close(self):
        if self.qualified:
            duration = self.last.t - self.first.t
            self.total += duration
            self.flag(
                "stationary_segment",
                f"low motion for {duration:.6g}s",
                warn=True,
                **self.first.loc,
                end_frame=self.last.loc["frame"],
                start_s=self.first.t,
                end_s=self.last.t,
                duration_s=duration,
                axes=np.flatnonzero(self.mask).tolist(),
                span=(self.high - self.low)[self.mask].tolist(),
            )
        self.pending.clear()
        self.first = self.last = None
        self.qualified = False

    def push(self, left, right, velocity):
        # A fast step is not part of either neighboring stationary run.
        if np.any(np.abs(velocity) > self.speed):
            self.close()
            return
        if self.first is None:
            self.first = left
            self.low = self.high = left.q
            self.pending.append(left)

        low = np.minimum(self.low, right.q)
        high = np.maximum(self.high, right.q)
        if self.qualified and np.any(high - low > self.span):
            # Emit through the previous frame. The next candidate starts at right.
            self.close()
            return
        if not self.qualified:
            self.pending.append(right)
            # Before qualification, retain the longest feasible suffix. Otherwise
            # a slow drift just before a real stop could conceal the stop.
            while np.any(high - low > self.span):
                self.pending.popleft()
                positions = [sample.q for sample in self.pending]
                low, high = np.min(positions, axis=0), np.max(positions, axis=0)
            self.first = self.pending[0]
            if right.t - self.first.t + 1e-6 >= self.seconds and len(self.pending) >= 2:
                self.qualified = True
                self.pending.clear()
        self.low, self.high, self.last = low, high, right


class TrajectoryMonitor:
    """One instance per audit. Call reset() on unreadable rows and at EOF."""

    def __init__(self, config, info, tolerance, flag, *, on_measure=None):
        self.on_measure = on_measure
        keys = {
            "max_speed",
            "max_acceleration",
            "max_action_step",
            "idle_speed",
            "idle_range",
            "idle_seconds",
        }
        if not isinstance(config, dict) or not set(config) <= keys:
            raise ValueError(f"trajectory must be an object with keys from {sorted(keys)}")
        self.config, self.flag = dict(config), flag
        self.nominal, self.tolerance = 1 / info["fps"], tolerance
        self.nq = info["features"]["observation.state"]["shape"][0]
        self.nu = info["features"]["action"]["shape"][0]
        self.names = {}
        for key, size in (("observation.state", self.nq), ("action", self.nu)):
            names = info["features"][key].get("names")
            if isinstance(names, list) and len(names) == size and all(isinstance(s, str) for s in names):
                self.names[key] = names
        self.limits = {
            "joint_speed": _limits(config.get("max_speed"), self.nq, "max_speed"),
            "joint_acceleration": _limits(config.get("max_acceleration"), self.nq, "max_acceleration"),
            "action_jump": _limits(config.get("max_action_step"), self.nu, "max_action_step"),
        }
        self.peaks = {k: None for k in self.limits}
        self.counts = {k: 0 for k in self.limits}
        self.idle = None
        if {"idle_speed", "idle_range", "idle_seconds"} & config.keys():
            speed = _limits(config.get("idle_speed"), self.nq, "idle_speed")
            span = _limits(config.get("idle_range"), self.nq, "idle_range")
            seconds = config.get("idle_seconds")
            if speed is None or span is None or not _number(seconds) or seconds <= 0:
                raise ValueError(
                    "static detection needs idle_speed, idle_range and positive idle_seconds"
                )
            if not np.array_equal(np.isfinite(speed), np.isfinite(span)):
                raise ValueError("idle_speed and idle_range must use the same active axes")
            self.idle = IdleWindow(speed, span, seconds, flag)
        self.previous = self.prev_v = self.prev_dt = None

    def reset(self):
        if self.idle is not None:
            self.idle.close()
        self.previous = self.prev_v = self.prev_dt = None

    def _measure(self, rule, sample, values, **window):
        """One event per frame per rule. Preserve sign in examples, magnitude in peaks."""
        if not np.all(np.isfinite(values)):
            raise ValueError(f"arithmetic overflow in {rule} at {sample.loc}")
        absolute = np.abs(values)
        old = self.peaks[rule]
        self.peaks[rule] = absolute if old is None else np.maximum(old, absolute)
        self.counts[rule] += 1
        if self.on_measure is not None:
            self.on_measure(rule, sample, values)
        limit = self.limits[rule]
        if limit is None:
            return
        indices = np.flatnonzero(absolute > limit)
        if indices.size:
            self.flag(
                rule,
                "absolute value above configured limit",
                warn=True,
                **sample.loc,
                **window,
                time_s=sample.t,
                axes=indices.tolist(),
                values=values[indices].tolist(),
                limits=limit[indices].tolist(),
            )

    def push(self, row, loc):
        """Consume a frame with a valid structural index. Never differentiate across gaps."""
        t = row["timestamp"]
        if not _number(t) or t < 0:
            self.reset()
            return
        current = Sample(
            loc, float(t), _vector(row["observation.state"], self.nq), _vector(row["action"], self.nu)
        )
        left = self.previous
        if left is not None:
            dt = current.t - left.t
            if (
                loc["episode"] != left.loc["episode"]
                or loc["file"] != left.loc["file"]
                or loc["frame"] != left.loc["frame"] + 1
                or dt <= 0
                or outside_interval(dt, self.nominal, self.tolerance)
            ):
                self.reset()
            else:
                with np.errstate(over="raise", divide="raise", invalid="raise"):
                    self._pair(left, current, dt)
        self.previous = current

    def _pair(self, left, right, dt):
        # Command changes are per step, independent of the measured state.
        if left.u is not None and right.u is not None:
            self._measure("action_jump", right, right.u - left.u, dt_s=dt)
        if left.q is None or right.q is None:
            self.prev_v = self.prev_dt = None
            if self.idle is not None:
                self.idle.close()
            return

        v = (right.q - left.q) / dt
        self._measure("joint_speed", right, v, dt_s=dt)
        if self.prev_v is not None:
            # Velocity samples describe adjacent intervals; use their midpoint spacing.
            a = 2.0 * (v - self.prev_v) / (dt + self.prev_dt)
            self._measure("joint_acceleration", left, a, left_dt_s=self.prev_dt, right_dt_s=dt)
        if self.idle is not None:
            self.idle.push(left, right, v)
        self.prev_v, self.prev_dt = v, dt

    def summary(self):
        return {
            "config": self.config,
            "axis_names": self.names,
            "valid_windows": dict(self.counts),
            "peak_abs": {k: None if v is None else v.tolist() for k, v in self.peaks.items()},
            "stationary_seconds": None if self.idle is None else self.idle.total,
            "units": {
                "joint_speed": "state/s",
                "joint_acceleration": "state/s^2",
                "action_jump": "action/step",
                "stationary_seconds": "s",
            },
        }
