"""Model person detector errors from independent annotations at the simulation frame rate."""

from __future__ import annotations

from collections import Counter
from math import atan2, isfinite
from random import Random

import numpy as np

from .identity_scene import CX, FX, HEIGHT, WIDTH
from .identity_tracker import _assign, describe
from .perception_metrics import _iou, evaluate_frames

FORMAT = "robodatakit.fidelity.detector/1"
SCORE = 0.20
IOU = 0.50
_CELLS = ("large", "large_overlap", "small", "small_overlap")


def _cell(index, boxes, height):
    """Use the largest fraction of this box covered by any single neighbor."""
    x, y, r, b = boxes[index]
    area = (r - x) * (b - y)
    size = "small" if b - y < 0.35 * height else "large"
    for other, (i, j, u, v) in enumerate(boxes):
        if other == index:
            continue
        common = max(0, min(r, u) - max(x, i)) * max(0, min(b, v) - max(y, j))
        if common > 0.15 * area:
            return size + "_overlap"
    return size


def _residual(box, proposal):
    """Keep offsets, scale factors and score together so a sample preserves their dependence."""
    x, y, r, b = box
    i, j, u, v = proposal["box"]
    w, h = r - x, b - y
    return [
        (i + u - x - r) / (2 * w),
        (j + v - y - b) / (2 * h),
        (u - i) / w,
        (v - j) / h,
        proposal["score"],
    ]


def _persistence(pairs, rates):
    # Reusing one uniform draw for thresholds p and q gives covariance min(p,q) - p*q.
    cross = scale = 0.0
    for (k, a, _), (j, b, _) in pairs:
        p, q = rates[k], rates[j]
        cross += (a - p) * (b - q)
        scale += min(p, q) - p * q
    return min(1.0, max(0.0, cross / scale)) if scale else 0.0


def _localization(pairs):
    """Estimate a common retention probability from the two lag-one displacement correlations."""
    jointly_seen = [(a, b) for (_, _, a), (_, _, b) in pairs if a and b]
    if len(jointly_seen) < 2:
        return 0.0
    correlations = []
    for axis in (0, 1):
        values = np.asarray(jointly_seen)[:, :, axis]
        if np.all(values.std(axis=0) > 1e-12):
            correlations.append(float(np.corrcoef(values.T)[0, 1]))
    return min(1.0, max(0.0, sum(correlations) / max(1, len(correlations))))


def fit(frames, height=480):
    """Fit one calibration sequence. Its annotation IDs establish adjacency only during fitting."""
    if type(height) is not int or height < 1:
        raise ValueError("expected a positive image height")
    scored = evaluate_frames(frames, score_threshold=SCORE, iou_threshold=IOU)
    counts, misses = Counter(), Counter()
    samples, extras, pairs = [], [], []
    previous = {}
    for index, (frame, result) in enumerate(zip(frames, scored["frames"])):
        if frame["sequence"] != frames[0]["sequence"] or frame["frame"] != index:
            raise ValueError("expected one consecutive calibration sequence starting at zero")
        boxes = [t["box"] for t in frame["truth"]]
        predictions = frame["predictions"]
        matches = {m["truth"]: predictions[m["prediction"]] for m in result["matches"]}
        current = {}
        for i, box in enumerate(boxes):
            key = _cell(i, boxes, height)
            counts[key] += 1
            error = None
            if i in matches:
                error = _residual(box, matches[i])
                samples.append(error)
            else:
                misses[key] += 1
            identity = frame["truth"][i]["id"]
            current[identity] = (key, int(error is None), error)
            if identity in previous:
                pairs.append((previous[identity], current[identity]))
        previous = current
        # Model extras near a person. Keep isolated false alarms in the measured
        # distribution, where their absence from the model remains visible.
        for i in result["unmatched_predictions"]:
            proposal = predictions[i]
            if boxes:
                nearest = max(boxes, key=lambda b: _iou(b, proposal["box"]))
                if _iou(nearest, proposal["box"]) >= 0.10:
                    extras.append(_residual(nearest, proposal))
    if not samples:
        raise ValueError("calibration requires a matched person")
    total = sum(counts.values())
    pooled = sum(misses.values()) / total
    rates = {k: (misses[k] + 8 * pooled) / (counts[k] + 8) for k in _CELLS}

    def pool(values):
        # Keep only dimensionless errors. Sorting removes annotation and temporal order.
        return sorted([round(v, 6) for v in row] for row in values)

    model = dict(
        format=FORMAT,
        hz=15,
        miss={k: round(p, 8) for k, p in rates.items()},
        retain_miss=round(_persistence(pairs, rates), 8),
        retain_box=round(_localization(pairs), 8),
        extra_rate=round(min(1.0, len(extras) / total), 8),
        residuals=pool(samples),
        extras=pool(extras),
    )
    validate(model)
    return model, dict(
        frames=len(frames),
        boxes=total,
        matched=len(samples),
        missed=sum(misses.values()),
        extra=scored["summary"]["fp"],
        modeled_extra=len(extras),
        adjacent_pairs=len(pairs),
        cells={k: dict(boxes=counts[k], missed=misses[k]) for k in _CELLS},
    )


def validate(profile):
    """Accept the full camera report or only its portable calibration model."""
    model = profile.get("model", profile) if isinstance(profile, dict) else None
    if (
        not isinstance(model, dict)
        or set(model)
        != {"format", "hz", "miss", "retain_miss", "retain_box", "extra_rate", "residuals", "extras"}
        or model["format"] != FORMAT
        or model["hz"] != 15
    ):
        raise ValueError("expected a 15 Hz detector calibration")
    rates = model["miss"]
    if not isinstance(rates, dict) or set(rates) != set(_CELLS):
        raise ValueError("expected all four miss strata")
    for prob in (*rates.values(), model["retain_miss"], model["retain_box"], model["extra_rate"]):
        if type(prob) not in (float, int) or not 0 <= prob <= 1:
            raise ValueError("expected a detector probability in [0, 1]")
    for key in ("residuals", "extras"):
        rows = model[key]
        if not isinstance(rows, list) or (not rows and (key == "residuals" or model["extra_rate"])):
            raise ValueError("expected a detector residual pool")
        for row in rows:
            if (
                not isinstance(row, list)
                or len(row) != 5
                or any(type(v) not in (int, float) or not isfinite(v) for v in row)
                or max(abs(row[0]), abs(row[1])) > 10
                or not 0 < min(row[2:4]) <= max(row[2:4]) <= 10
                or not SCORE <= row[4] <= 1
            ):
                raise ValueError("invalid detector residual")
    return model


def _project(box, error, width, height):
    x, y, r, b = box
    dx, dy, sx, sy, score = error
    w, h = r - x, b - y
    u = (x + r) / 2 + w * dx
    v = (y + b) / 2 + h * dy
    left = max(0, round(u - sx * w / 2))
    top = max(0, round(v - sy * h / 2))
    right = min(width, round(u + sx * w / 2))
    bottom = min(height, round(v + sy * h / 2))
    if left < right and top < bottom:
        return dict(box=[left, top, right, bottom], score=score)
    return None


def measure_box(proposal, rgb, depth):
    """Read public color, range and bearing at one clipped detector proposal."""
    left, top, right, bottom = proposal["box"]
    region = depth[top:bottom, left:right]
    samples = region[region > 0]
    if not samples.size:
        return None
    return dict(
        proposal,
        feature=describe(rgb, proposal["box"]),
        range_m=float(np.median(samples)) / 1000,
        bearing_rad=atan2(CX - (left + right - 1) * 0.5, FX),
    )


class Detector:
    """Perturb anonymous public boxes. Use a fresh detector for every episode."""

    def __init__(self, profile, seed, *, independent=False):
        self.model = validate(profile)
        if type(seed) is not int or seed < 0 or type(independent) is not bool:
            raise ValueError("expected a nonnegative detector seed and a Boolean control")
        self.seed = seed
        self.independent = independent
        self.previous = []
        self.index = 0

    def _sample(self, index, boxes, width, height):
        """Draw from fixed slots even when some proposals disappear or some draws persist."""
        model = self.model
        rng = Random((self.seed << 32) + index)
        old = _assign([[1 - _iou(box, b) for b, _, _ in self.previous] for box in boxes])
        current = []
        output = []
        missed = extra = invalid = 0
        for i, (box, prior) in enumerate(zip(boxes, old)):
            latent = rng.random()
            error = rng.choice(model["residuals"])
            keep_miss, keep_box = rng.random(), rng.random()
            insert = rng.random() < model["extra_rate"]
            duplicate = rng.choice(model["extras"]) if model["extras"] else None
            if prior is not None and not self.independent:
                previous, value, residual = self.previous[prior]
                if _iou(box, previous) >= 0.20:
                    if keep_miss < model["retain_miss"]:
                        latent = value
                    if keep_box < model["retain_box"]:
                        error = residual
            current.append((box, latent, error))
            miss = latent < model["miss"][_cell(i, boxes, height)]
            missed += miss
            extra += insert
            for sample in (None if miss else error, duplicate if insert else None):
                if sample is None:
                    continue
                predicted = _project(box, sample, width, height)
                if predicted is None:
                    invalid += 1
                else:
                    output.append(predicted)
        self.previous = current
        return output, dict(inputs=len(boxes), missed=missed, extra=extra, invalid=invalid)

    def step(self, index, detections, rgb, depth):
        """Preserve enrollment. Recompute measurements on clipped boxes after each later exposure."""
        if type(index) is not int or index != self.index:
            raise ValueError("expected consecutive detector frames starting at zero")
        if (
            not isinstance(rgb, np.ndarray)
            or not isinstance(depth, np.ndarray)
            or rgb.shape != (HEIGHT, WIDTH, 3)
            or rgb.dtype != np.uint8
            or depth.shape != (HEIGHT, WIDTH)
            or depth.dtype != np.uint16
        ):
            raise ValueError("expected aligned 160 by 120 color and millimeter range images")
        if not isinstance(detections, (list, tuple)):
            raise ValueError("expected public detector rows")
        boxes = []
        for d in detections:
            box = d.get("box") if isinstance(d, dict) else None
            if (
                not isinstance(box, (list, tuple))
                or len(box) != 4
                or not all(type(v) in (float, int) for v in box)
                or not 0 <= box[0] < box[2] <= WIDTH
                or not 0 <= box[1] < box[3] <= HEIGHT
            ):
                raise ValueError("expected an in-frame detector box")
            boxes.append(tuple(box))
        self.index += 1
        if not index:
            return list(detections), dict(inputs=len(detections), missed=0, extra=0, invalid=0)
        boxes.sort()
        proposals, stats = self._sample(index, boxes, WIDTH, HEIGHT)
        output = []
        for proposal in proposals:
            measured = measure_box(proposal, rgb, depth)
            if measured is None:
                stats["invalid"] += 1
            else:
                output.append(measured)
        return sorted(output, key=lambda p: p["box"]), stats
