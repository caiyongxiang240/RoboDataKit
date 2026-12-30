"""Learn short camera rotations from one walk and compare them with a different walk."""

from __future__ import annotations

from math import isfinite
from random import Random

import numpy as np

from .scenario import MOTION_HZ, SENSOR_HZ

LAGS = 6
WARMUP = 100
CLIP = 25 * MOTION_HZ - 24


def residuals(seconds, gravity):
    """Resample each recording independently. Discard the half windows at its boundaries."""
    t = np.asarray(seconds, dtype=float)
    g = np.asarray(gravity, dtype=float)
    if (
        t.ndim != 1
        or len(t) < 25
        or g.shape != (len(t), 3)
        or not np.isfinite(t).all()
        or not np.isfinite(g).all()
        or np.any(np.diff(t) <= 0)
        or np.any(np.diff(t) > 0.1 + 1e-6)
        or np.any(np.linalg.norm(g, axis=1) < 1e-6)
    ):
        raise ValueError("expected contiguous, strictly ordered body gravity measurements")
    x, y, z = g.T
    angles = np.unwrap(np.array([np.arctan2(-y, -z), np.arctan2(-x, np.hypot(y, z))]))
    grid = np.arange(int((t[-1] - t[0] + 1e-6) * MOTION_HZ) + 1) / MOTION_HZ
    if len(grid) < 25:
        raise ValueError("a full 25-tick window is required")
    signal = np.array([np.interp(grid, t - t[0], col) for col in angles])
    smooth = [np.convolve(col, np.ones(25) / 25, "valid") for col in signal]
    return (signal[:, 12:-12] - smooth).T


def _data(values):
    data = np.asarray(values, dtype=float)
    if data.ndim != 2 or data.shape[1] != 2 or len(data) < 50 or not np.isfinite(data).all():
        raise ValueError("expected a finite sequence of roll and pitch pairs")
    return data


def fit(values):
    """Regress each two-axis sample on the six preceding samples jointly."""
    data = _data(values)
    y = data[LAGS:]
    h = np.hstack([data[LAGS - i : len(data) - i] for i in range(1, LAGS + 1)])
    a = np.linalg.solve(h.T @ h + 1e-5 * np.eye(2 * LAGS), h.T @ y)
    errors = y - h @ a
    covariance = np.cov(errors.T)
    if np.linalg.eigvalsh(covariance).min() <= 1e-12:
        raise ValueError("both tilt channels need measurable innovations")
    model = dict(
        hz=MOTION_HZ,
        coefficients=a.round(10).tolist(),
        innovation=np.linalg.cholesky(covariance).round(10).tolist(),
    )
    validate(model)
    return model


def validate(model):
    if not isinstance(model, dict) or model.get("hz") != MOTION_HZ:
        raise ValueError("expected 50 Hz body motion")
    a, factor = [np.asarray(model.get(k)) for k in ("coefficients", "innovation")]
    if (
        a.shape != (2 * LAGS, 2)
        or factor.shape != (2, 2)
        or any(x.dtype.kind not in "fiu" or not np.isfinite(x).all() for x in (a, factor))
        or np.max(np.abs(a)) > 10
        or np.max(np.abs(factor)) > 0.1
        or factor[0, 1]
        or min(factor.diagonal()) <= 0
    ):
        raise ValueError("invalid motion coefficients or innovation factor")
    companion = np.vstack((a.T, np.eye(2 * LAGS)[:-2]))
    if np.abs(np.linalg.eigvals(companion)).max() >= 1:
        raise ValueError("unstable camera motion model")


def generate(model, seed, ticks=CLIP):
    """Generate the entire exogenous signal before any controller can influence the camera."""
    validate(model)
    if type(ticks) is not int or not 1 <= ticks <= 100000 or type(seed) is not int:
        raise ValueError("expected a positive tick count and an integer seed")
    rng = Random(seed)
    a = np.array(model["coefficients"])
    factor = np.array(model["innovation"])
    states = np.zeros((LAGS + WARMUP + ticks, 2))
    for i in range(LAGS, len(states)):
        past = states[i - LAGS : i][::-1].ravel()
        states[i] = past @ a + factor @ [rng.gauss(0, 1), rng.gauss(0, 1)]
    return states[-ticks:].round(7)


def exposure(angles, index):
    """Sample the latest complete 50 Hz pose at the 15 Hz shutter."""
    if type(index) is not int or index < 0:
        raise ValueError("expected a nonnegative exposure index")
    tick = index * MOTION_HZ // SENSOR_HZ
    if tick >= len(angles):
        raise ValueError("gait ended before the exposure")
    roll, pitch = map(float, angles[tick])
    if not all(isfinite(x) and abs(x) <= 0.20 for x in (roll, pitch)):
        raise ValueError("camera tilt exceeds the supported angular envelope")
    return roll, pitch


def _series(values):
    roll, pitch = np.degrees(_data(values)).T
    return {
        "Absolute roll": np.abs(roll),
        "Absolute pitch": np.abs(pitch),
        "Angular step": np.hypot(np.diff(roll), np.diff(pitch)),
    }


def compare(model, measured):
    """Estimate the distance to the held-out marginal from independent equal-length walks."""
    real = _series(measured)
    synthetic = [_series(generate(model, seed, len(measured))) for seed in range(32)]
    rows = []
    for label, values in real.items():
        sims = np.array([sample[label] for sample in synthetic])
        # For equal sample counts, pairing order statistics evaluates the exact 1-D W1.
        distance = np.abs(np.sort(sims, axis=1) - np.sort(values)).mean()
        for metric, observed, ideal, simulated in (
            (label + " · mean", values.mean(), 0, sims.mean()),
            (label + " · p95", np.quantile(values, 0.95), 0, np.quantile(sims, 0.95, axis=1).mean()),
            (label + " · Wasserstein distance", 0, values.mean(), distance),
        ):
            rows.append(
                dict(
                    metric=metric,
                    unit="deg",
                    observed=round(float(observed), 6),
                    ideal=round(float(ideal), 6),
                    simulated=round(float(simulated), 6),
                )
            )
    return dict(ticks=len(measured), replicates=len(synthetic), rows=rows)
