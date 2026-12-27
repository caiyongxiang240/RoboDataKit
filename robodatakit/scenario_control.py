"""Steer a mobile robot using only odometry and the current track's observations."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, copysign, cos, hypot, isfinite, pi, remainder, sin


@dataclass(frozen=True)
class PursuitConfig:
    """Filter gains, prediction times and actuator limits in SI units."""

    alpha: float = 0.65
    beta: float = 0.16
    lead_s: float = 0.12
    max_gap_s: float = 0.20
    target_speed_m_s: float = 3.0
    yaw_gain: float = 4.0
    max_yaw_rad_s: float = 1.2
    max_yaw_accel_rad_s2: float = 8.0

    def __post_init__(self):
        if any(type(v) not in (int, float) or not isfinite(v) for v in vars(self).values()):
            raise ValueError("pursuit settings must be finite numbers")
        if not 0 < self.alpha <= 1 or not 0 <= self.beta <= 1:
            raise ValueError("alpha must be in (0, 1] and beta in [0, 1]")
        if min(self.lead_s, self.max_gap_s) < 0:
            raise ValueError("prediction times must be nonnegative")
        if min(self.target_speed_m_s, self.yaw_gain, self.max_yaw_rad_s, self.max_yaw_accel_rad_s2) <= 0:
            raise ValueError("speed limits, yaw gain and yaw acceleration must be positive")


def _bound(value, limit):
    return max(-limit, min(limit, value))


def _integrate(x, y, heading, speed, yaw_rate, dt):
    """Integrate one constant-speed, constant-turn arc, including its straight-line limit."""
    half = yaw_rate * dt / 2
    chord = speed * dt * (sin(half) / half if half else 1.0)
    return x + chord * cos(heading + half), y + chord * sin(heading + half), heading + 2 * half


class Pursuit:
    """Keep estimator and steering state for one episode. The policy selects the activity."""

    def __init__(self, config=None):
        self.config = PursuitConfig() if config is None else config
        if not isinstance(self.config, PursuitConfig):
            raise ValueError("expected a PursuitConfig")
        self._time = self._track = self._seen = None
        self._vx = self._vy = self._rate = 0.0
        self._search_sign = None

    def _update(self, obs, robot):
        """Filter absolute positions so a turn in place cannot create target motion."""
        c = self.config
        if obs.track_id != self._track:
            self._track, self._seen = obs.track_id, None
            self._vx = self._vy = 0.0
            # Retain only the last approach's search direction across a loss.
            if self._track is not None:
                self._search_sign = None
        if self._seen is not None and obs.time - self._seen > c.max_gap_s + 1e-9:
            self._seen = None
            self._vx = self._vy = 0.0
        if self._track is None or not obs.rgb or obs.range_m is None or obs.bearing is None:
            return False
        x, y, heading = robot
        theta = heading + obs.bearing
        mx, my = x + obs.range_m * cos(theta), y + obs.range_m * sin(theta)
        if self._seen is None:
            self._x, self._y = mx, my
        else:
            dt = obs.time - self._seen
            px, py = self._x + self._vx * dt, self._y + self._vy * dt
            dx, dy = mx - px, my - py
            self._x, self._y = px + c.alpha * dx, py + c.alpha * dy
            vx, vy = self._vx + c.beta * dx / dt, self._vy + c.beta * dy / dt
            scale = c.target_speed_m_s / max(c.target_speed_m_s, hypot(vx, vy))
            self._vx, self._vy = vx * scale, vy * scale
        self._seen = obs.time
        return True

    def command(self, obs, action, robot, spec, steps):
        """Update the estimator once. Budget travel over the nominal control interval."""
        from .scenario import ACTIONS, GOAL, MOTION_HZ

        if action not in ACTIONS or type(steps) is not int or steps < 0:
            raise ValueError("expected a supported activity and nonnegative motion tick count")
        if len(robot) != 3 or not all(isfinite(v) for v in (*robot, obs.time)):
            raise ValueError("expected a finite robot pose and observation time")
        if obs.time < 0 or (self._time is not None and obs.time <= self._time):
            raise ValueError("observation times must be nonnegative and strictly increasing")
        if (obs.range_m is not None and (not isfinite(obs.range_m) or obs.range_m <= 0)) or (
            obs.bearing is not None and not isfinite(obs.bearing)
        ):
            raise ValueError("expected a positive finite range and finite bearing when available")

        c = self.config
        x, y, heading = map(float, robot)
        fresh = self._update(obs, (x, y, heading))
        self._time = obs.time
        age = error = None
        if self._seen is not None:
            age = float(obs.time - self._seen)
            dx = self._x + self._vx * (age + c.lead_s) - x
            dy = self._y + self._vy * (age + c.lead_s) - y
            error = remainder(atan2(dy, dx) - heading, 2 * pi)

        speed = desired = 0.0
        mode = "hold"
        if action == "wander":
            if self._track is None and self._search_sign is not None:
                mode, desired = "search", self._search_sign * abs(spec.turn)
            else:
                mode, speed, desired = "wander", spec.speed, spec.turn
        elif action == "approach" and error is not None:
            mode = "track" if fresh else "predict"
            desired = c.yaw_gain * error
            if fresh:
                self._search_sign = copysign(1.0, error if abs(error) > 0.02 else spec.turn)
                if obs.range_m > GOAL and steps:
                    # Limit travel near the goal while allowing a small margin for noisy ranges.
                    budget = (obs.range_m - GOAL + 0.005) * MOTION_HZ / steps
                    speed = min(budget, spec.approach_speed * max(0.0, cos(error)))

        return dict(
            steering=mode,
            speed_m_s=float(speed) if steps else 0.0,
            target_yaw_rate_rad_s=_bound(desired, c.max_yaw_rad_s),
            bearing_error_rad=error,
            estimate_age_s=age,
        )

    def advance(self, robot, command, steps):
        """Apply a held command without treating it as a fresh sensor measurement."""
        from .scenario import MOTION_HZ

        x, y, heading = map(float, robot)
        dt = 1 / MOTION_HZ
        total = 0.0
        for _ in range(steps):
            if command is None or command["steering"] == "hold":
                self._rate = 0.0
            else:
                self._rate += _bound(
                    command["target_yaw_rate_rad_s"] - self._rate, self.config.max_yaw_accel_rad_s2 * dt
                )
            speed = command["speed_m_s"] if command is not None else 0.0
            x, y, heading = _integrate(x, y, heading, speed, self._rate, dt)
            total += self._rate
        return (x, y, heading), float(total / steps) if steps else 0.0

    def step(self, obs, action, robot, spec, steps):
        """Consume one observation and execute the requested activity for the next motion ticks."""
        command = self.command(obs, action, robot, spec, steps)
        pose, rate = self.advance(robot, command, steps)
        del command["target_yaw_rate_rad_s"]
        command["yaw_rate_rad_s"] = rate
        return pose, command
