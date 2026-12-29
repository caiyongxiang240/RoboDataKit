"""Estimate a missing track from causal, camera-time positions and a development survival curve."""

from __future__ import annotations

from collections import deque
from math import atan2, cos, floor, hypot, isfinite, pi, remainder, sin

import numpy as np

_STEPS = 8
_SPEED = 1.5
_HORIZON = 3.0


def _observations(states, times, odometry, captures):
    """Project each fresh, measured track using the pose at exposure, before transport."""
    states, times, poses, captures = [
        np.asarray(v, dtype=float) for v in (states, times, odometry, captures)
    ]
    n = times.size
    if (
        not n
        or times.shape != (n,)
        or captures.shape != (n,)
        or poses.shape != (n, 3)
        or states.shape != (n, 4)
        or not all(np.isfinite(x).all() for x in (states, times, poses))
        or np.isinf(captures).any()
        or times[0] < 0
        or (np.diff(times) <= 0).any()
        or (captures < 0).any()
        or (captures > times + 1e-9).any()
        or (np.diff(captures[np.isfinite(captures)]) < 0).any()
        or not ((states[:, :2] == 0) | (states[:, :2] == 1)).all()
    ):
        raise ValueError("expected aligned observations with causal timestamps and finite poses")
    for t, capture, (x, y, yaw), (tracked, measured, distance, bearing) in zip(
        times, captures, poses, states
    ):
        position = None
        if tracked and measured and isfinite(capture):
            if distance <= 0:
                raise ValueError("expected a positive measured range")
            position = x + distance * cos(yaw + bearing), y + distance * sin(yaw + bearing)
        yield float(t), float(capture), (x, y, yaw), position


def _rates(points):
    """Eight normalized lateral rates, with zero padding for a short track."""
    result = np.zeros(_STEPS)
    for i, (a, b) in enumerate(zip(points, list(points)[1:]), start=_STEPS + 1 - len(points)):
        result[i] = (b[2] - a[2]) / ((b[0] - a[0]) * _SPEED)
    return np.clip(result, -1, 1)


def _gru(x, weights):
    """Run one scalar gated recurrent unit over a batch of short velocity histories."""
    z_x, z_h, z_b, r_x, r_h, r_b, w_x, w_h = weights
    h = np.zeros(x.shape[1])
    tape = []
    for v in x:
        z = 1 / (1 + np.exp(-(z_x * v + z_h * h + z_b)))
        r = 1 / (1 + np.exp(-(r_x * v + r_h * h + r_b)))
        candidate = np.tanh(w_x * v + w_h * r * h)
        tape.append((v, h, z, r, candidate))
        h = z * h + (1 - z) * candidate
    return h, tape


def _train(samples, targets):
    """Backpropagate next-step prediction error through all eight recurrent steps."""
    x = np.asarray(samples).T
    y = np.asarray(targets)
    # Reflect both input velocity and target so the learned direction has no preferred side.
    x, y = np.column_stack((x, -x)), np.concatenate((y, -y))
    w = np.random.default_rng(34).uniform(-0.2, 0.2, 8)
    for _ in range(120):
        pred, tape = _gru(x, w)
        dh = 2 * (pred - y)
        grad = np.zeros_like(w)
        for v, h, z, r, candidate in reversed(tape):
            dz = dh * (h - candidate) * z * (1 - z)
            dc = dh * (1 - z) * (1 - candidate**2)
            dr = dc * w[7] * h * r * (1 - r)
            grad += np.mean([dz * v, dz * h, dz, dr * v, dr * h, dr, dc * v, dc * r * h], axis=1)
            dh = dh * z + dz * w[1] + dr * w[4] + dc * w[7] * r
        w -= 0.5 * grad
    return w.round(9).tolist()


def fit(examples):
    """Fit on the first continuous visible segment and the first gap of each development run.

    A missing track at the final exposure is right-censored. Each complete second of
    observation contributes to its risk set. An observed recovery contributes to its
    own interval even if the recording ends before that interval closes.
    """
    gaps, samples, targets = [], [], []
    for row in examples:
        if (
            row["split"] != "development"
            or row["future"] not in ("return", "departure")
            or not isinstance(row["session"], str)
            or not row["session"].strip()
        ):
            raise ValueError("fit memory only on identified development trajectories")
        points = deque(maxlen=_STEPS + 1)
        lost = recovered = False
        end = -1
        for _, capture, _, pos in _observations(
            row["states"], row["times"], row["odometry"], row["captures"]
        ):
            if not isfinite(capture) or capture <= end:
                continue
            end = capture
            if pos is None:
                lost = bool(points)
            elif lost:
                recovered = True
                break
            else:
                if len(points) >= 2:
                    samples.append(_rates(points))
                    delta = (pos[1] - points[-1][2]) / (capture - points[-1][0])
                    targets.append(float(np.clip(delta / _SPEED, -1, 1)))
                points.append((capture, *pos))
        if lost:
            gaps.append((row["future"], round(end - points[-1][0], 8), recovered))

    returns = [(t, hit) for future, t, hit in gaps if future == "return"]
    if not samples or not 0 < len(returns) < len(gaps):
        raise ValueError("expected visible motion and losses in both development futures")
    survival = [1.0]
    for second in range(1, 1 + int(np.ceil(max(t for t, _ in returns)))):
        events = sum(hit and second - 1 < t <= second for t, hit in returns)
        at_risk = events + sum(t > second or (not hit and t == second) for t, hit in returns)
        if at_risk:
            hazard = (events + 0.5) / (at_risk + 1)
            survival.append(survival[-1] * (1 - hazard))
    return dict(
        prior=(1 + len(returns)) / (2 + len(gaps)),
        survival=survival,
        weights=_train(samples, targets),
        gaps=len(gaps),
        samples=len(samples),
    )


class Memory:
    """Consume overlapping windows without counting a single exposure twice.

    Masking removes the geometry of earlier sightings but preserves the loss clock and
    the probability that the person remains in the scene. A fresh sighting closes a gap.
    """

    def __init__(self, model, *, recurrent=False, masked=False):
        self.prior = model["prior"]
        self.survival = tuple(model["survival"])
        self.weights = tuple(model["weights"])
        self.recurrent = recurrent
        self.masked = masked
        self.reset()

    def reset(self):
        self.points = deque(maxlen=_STEPS + 1)
        self.time = self.capture = -1.0
        self.visible = False

    def update(self, states, times, odometry, captures):
        for now, capture, pose, pos in _observations(states, times, odometry, captures):
            if now <= self.time:
                continue
            self.time = now
            if not isfinite(capture):
                self.visible = False
                continue
            if capture <= self.capture:
                continue
            self.capture = capture
            if pos is not None:
                if not self.visible or self.masked:
                    self.points.clear()
                self.points.append((capture, *pos))
            self.visible = pos is not None
        if now < self.time:
            raise ValueError("memory updates must advance in time")
        if not self.points:
            return None

        seen, x, y = self.points[-1]
        age = now - seen
        seconds = min(floor(self.capture - seen + 1e-9), len(self.survival) - 1)
        mass = self.prior * self.survival[seconds]
        probability = 1.0 if self.visible else mass / (1 - self.prior + mass)
        if self.masked and not self.visible:
            bearing, sigma, vy = 0.0, pi, 0.0
        else:
            vx = vy = 0.0
            if len(self.points) > 1:
                history = np.asarray(self.points)
                dt = history[:, 0] - history[:, 0].mean()
                vx, vy = np.clip(dt @ history[:, 1:] / (dt @ dt), -_SPEED, _SPEED)
                if self.recurrent:
                    prediction, _ = _gru(_rates(self.points)[:, None], self.weights)
                    vy = _SPEED * prediction[0]
            lead = min(age, _HORIZON)
            dx, dy = x + vx * lead - pose[0], y + vy * lead - pose[1]
            bearing = remainder(atan2(dy, dx) - pose[2], 2 * pi)
            # A geometric uncertainty scale for steering, with 3 cm positional noise
            # and 12 cm/s drift. It continues to expand after extrapolation stops.
            sigma = atan2(0.03 + 0.12 * age, hypot(dx, dy))
        return dict(
            visible=self.visible,
            age_s=round(age, 8),
            bearing_rad=round(float(bearing), 8),
            sigma_rad=round(float(sigma), 8),
            velocity_m_s=round(float(vy), 8),
            return_probability=round(probability, 8),
        )
