"""Estimate and replay local axial depth errors relative to an RGB checkerboard pose."""

from math import isfinite

import numpy as np

FORMAT = "robodatakit.axial-depth/1"
LOWER = (1, 2, 3, 4)
QUANTILES = 64
MAX_DEPTH_MM = 65535 / 5  # The 16-bit depth image stores five counts per millimeter.


def _finite(value):
    return type(value) in (int, float) and isfinite(value)


def validate(model):
    """Check a four-band sampler once, independently of the evaluation measurements."""
    if (
        not isinstance(model, dict)
        or set(model) != {"support_m", "bins", "lag_correlation"}
        or not _finite(model["lag_correlation"])
        or not 0 <= model["lag_correlation"] <= 1
    ):
        raise ValueError("expected a depth model with a valid persistence probability")
    limits, bands = model["support_m"], model["bins"]
    if (
        not isinstance(limits, list)
        or len(limits) != 2
        or not all(_finite(v) for v in limits)
        or not 1 <= limits[0] < 2
        or not 4 <= limits[1] <= 5
        or not isinstance(bands, list)
        or len(bands) != len(LOWER)
    ):
        raise ValueError("expected depth measurements spanning all four one-meter bands")
    for lower, band in zip(LOWER, bands):
        if (
            not isinstance(band, dict)
            or set(band) != {"lower_m", "invalid_rate", "residuals_mm"}
            or type(band["lower_m"]) is not int
            or band["lower_m"] != lower
            or not _finite(band["invalid_rate"])
            or not 0 <= band["invalid_rate"] < 1
        ):
            raise ValueError("invalid depth band or missing fraction")
        errors = band["residuals_mm"]
        if (
            not isinstance(errors, list)
            or len(errors) != QUANTILES
            or not all(_finite(v) and 0 < lower * 1000 + v <= MAX_DEPTH_MM for v in errors)
            or errors != sorted(errors)
        ):
            raise ValueError("expected ordered finite depth residuals in millimeters")


def sample(model, axial_m, quantile):
    """Sample an axial reading in meters from a validated model. None denotes a missing patch.

    The caller supplies one uniform variate, optionally retained from the last exposure.
    Distances beyond empirical support use the residuals of the nearest band.
    """
    if not _finite(axial_m) or axial_m <= 0 or not _finite(quantile) or not 0 <= quantile < 1:
        raise ValueError("expected positive axial depth and a quantile in [0, 1)")
    band = model["bins"][min(4, max(1, int(axial_m))) - 1]
    invalid = band["invalid_rate"]
    if quantile < invalid:
        return None
    index = min(QUANTILES - 1, int(QUANTILES * (quantile - invalid) / (1 - invalid)))
    measured = axial_m + band["residuals_mm"][index] / 1000
    return measured if measured > 0 else None


def _lag(data):
    """Correlate errors at the same board location two exposures apart within a depth band."""
    valid = data[np.isfinite(data[:, 4])]
    lookup = {(i, point): (t, int(z), e) for i, t, z, point, e in valid}
    pairs = {band: [] for band in LOWER}
    for (i, point), (t, band, error) in lookup.items():
        other = lookup.get((i + 2, point))
        if other and other[1] == band and 0.050 <= other[0] - t <= 0.085:
            pairs[band].append((error, other[2]))
    centered = []
    for group in pairs.values():
        if len(group) > 1:
            x = np.asarray(group)
            centered.extend(x - x.mean(axis=0))
    correlation = None
    if len(centered) > 1 and np.all(np.std(centered, axis=0) > 0):
        correlation = round(float(np.corrcoef(np.asarray(centered).T)[0, 1]), 6)
    return dict(pairs=len(centered), correlation=correlation)


def _bands(data):
    for lower in LOWER:
        values = data[(data[:, 2] >= lower) & (data[:, 2] < lower + 1), 4]
        valid = values[np.isfinite(values)]
        if not len(valid):
            raise ValueError(f"no valid readings in depth band starting at {lower} m")
        yield lower, valid, 1 - len(valid) / len(values)


def fit(calibration):
    """Use equal-mass quantile centers to approximate the signed error distribution."""
    bins = []
    for lower, valid, invalid in _bands(calibration):
        values = np.quantile(valid, (np.arange(QUANTILES) + 0.5) / QUANTILES)
        bins.append(
            dict(lower_m=lower, invalid_rate=round(invalid, 8), residuals_mm=values.round(3).tolist())
        )
    correlation = _lag(calibration)["correlation"]
    z = calibration[:, 2]
    model = dict(
        support_m=[round(float(z.min()), 6), round(float(z.max()), 6)],
        lag_correlation=max(0.0, correlation or 0.0),
        bins=bins,
    )
    validate(model)
    return model


def _distance(a, b):
    """One-dimensional Wasserstein distance by integration of empirical CDFs."""
    x, y = np.sort(a), np.sort(b)
    edges = np.sort(np.concatenate([x, y]))
    difference = np.searchsorted(x, edges, side="right") / len(x) - np.searchsorted(
        y, edges, side="right"
    ) / len(y)
    return float(np.sum(np.diff(edges) * np.abs(difference[:-1])))


def _summary(data):
    return dict(
        frames=int(len(np.unique(data[:, 0]))),
        patches=len(data),
        invalid=int(np.isnan(data[:, 4]).sum()),
        start_s=round(float(data[:, 1].min()), 6),
        end_s=round(float(data[:, 1].max()), 6),
        lag=_lag(data),
    )


def evaluate(model, data):
    """Compare conditional errors at the same distribution of held-out reference depths."""
    validate(model)
    results, generated = [], []
    missing = 0.0
    for (lower, observed, _), band in zip(_bands(data), model["bins"]):
        count = int(np.count_nonzero(np.floor(data[:, 2]) == lower))
        invalid = band["invalid_rate"]
        missing += count * invalid
        # Stratification fixes the number of draws at each held-out range and avoids seed noise.
        draws = round(count * (1 - invalid))
        if not draws:
            raise ValueError("expected at least one valid simulated patch per depth band")
        simulated = np.asarray(
            [
                1000 * (sample(model, lower, invalid + (1 - invalid) * (i + 0.5) / draws) - lower)
                for i in range(draws)
            ]
        )
        generated.append(simulated)
        results.append(
            dict(
                lower_m=lower,
                patches=count,
                valid=len(observed),
                ideal_w1_mm=round(float(np.mean(abs(observed))), 4),
                simulated_w1_mm=round(_distance(observed, simulated), 4),
            )
        )
    observed = data[np.isfinite(data[:, 4]), 4]
    simulated = np.concatenate(generated)
    rows = []

    def row(metric, unit, measurement, ideal, prediction):
        rows.append(
            dict(
                metric=metric,
                unit=unit,
                observed=round(float(measurement), 4),
                ideal=round(float(ideal), 4),
                simulated=round(float(prediction), 4),
            )
        )

    row("Signed depth error", "mm", observed.mean(), 0, simulated.mean())
    row("Mean absolute depth error", "mm", abs(observed).mean(), 0, abs(simulated).mean())
    row(
        "95th percentile absolute error",
        "mm",
        np.quantile(abs(observed), 0.95),
        0,
        np.quantile(abs(simulated), 0.95),
    )
    row("Invalid patches", "%", 100 * (1 - len(observed) / len(data)), 0, 100 * missing / len(data))
    row("Depth distribution distance", "mm", 0, abs(observed).mean(), _distance(observed, simulated))
    return dict(**_summary(data), by_depth=results, rows=rows)


def profile(measurements):
    """Separate the two checkerboard traversals before fitting.

    Each row contains a depth frame number, seconds from the first color exposure,
    reference axial depth in meters, corner index and a signed patch residual in
    millimeters. A missing patch has a NaN residual.
    """
    data = np.asarray(measurements, dtype=float)
    if (
        data.ndim != 2
        or data.shape[1] != 5
        or not np.isfinite(data[:, :4]).all()
        or (data[:, :4] < 0).any()
        or (data[:, 2] == 0).any()
        or np.isinf(data[:, 4]).any()
        or (data[:, (0, 3)] % 1 != 0).any()
    ):
        raise ValueError("expected timed depth measurements and signed residuals")
    # A frame cannot be relabeled with a second timestamp to cross the temporal split.
    keys = data[:, (0, 3)]
    exposures = np.unique(data[:, :2], axis=0)
    if len(np.unique(keys, axis=0)) != len(keys) or (np.diff(exposures, axis=0) <= 0).any():
        raise ValueError("expected distinct corners and strictly ordered depth exposures")
    data = data[(data[:, 2] >= 1) & (data[:, 2] < 5)]
    calibration = data[data[:, 1] < 26]
    evaluation = data[data[:, 1] >= 30]
    model = fit(calibration)
    return dict(
        format=FORMAT,
        calibration_end_s=26,
        evaluation_start_s=30,
        model=model,
        calibration=_summary(calibration),
        evaluation=evaluate(model, evaluation),
    )
