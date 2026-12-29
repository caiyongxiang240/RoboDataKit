"""Associate public detections with an enrolled person and retain an unmatched hypothesis."""

from __future__ import annotations

from collections import deque
from math import atan2, cos, exp, fsum, pi, remainder, sin, tau
from statistics import median

from .identity_tracker import Tracker, _box, _finite, _normalize, _variation
from .perception_metrics import _iou

FORCED = ("nearest", "motion", "appearance", "fused")
METHODS = (*FORCED, "abstain", "decay", "never", "no_depth", "no_motion", "no_appearance")
_UNMATCHED = 0.06
_GAP = 0.20


def _position(detection, pose, heading):
    """Place each measurement in a common frame aligned with the enrollment camera."""
    x, y, yaw = pose
    distance = detection.get("range_m")
    angle = detection.get("bearing_rad")
    if not _finite(distance) or distance <= 0 or not _finite(angle) or abs(angle) > pi:
        raise ValueError("expected a positive range and a finite bearing in radians")
    distance, angle = float(distance), float(angle)
    u = x * cos(heading) + y * sin(heading)
    v = -x * sin(heading) + y * cos(heading)
    return u + distance * cos(yaw - heading + angle), v + distance * sin(yaw - heading + angle)


def _forecast(points, age):
    """Take the median of secants spanning half the recent track to limit pixel jitter."""
    _, x, y = points[-1]
    if len(points) < 2:
        return x, y
    stride = len(points) // 2
    pairs = list(zip(points, list(points)[stride:]))

    def velocity(axis):
        slope = median((b[axis] - a[axis]) / (b[0] - a[0]) for a, b in pairs)
        # A 3 cm displacement over four camera intervals can be one pixel of quantization.
        return 0.0 if abs(slope) < 0.12 else min(1.5, max(-1.5, slope))

    lead = min(age, 3.0)
    return x + lead * velocity(1), y + lead * velocity(2)


def _weight(method, candidate, nearest, age):
    if method == "nearest":
        return exp((nearest - candidate["range_m"]) / 0.25)
    if method == "motion" or method == "appearance":
        return candidate[method]
    weight = 1.0
    for cue in ("motion", "depth", "appearance"):
        if method == "decay" and cue == "motion":
            # Reduce the influence of stale velocity without changing the measured residual.
            weight *= candidate[cue] ** (1.0 / (1.0 + age * age))
        elif method != "no_" + cue:
            weight *= candidate[cue]
    return weight


class Selector:
    """Track the requested person from fresh camera exposures and robot odometry.

    Track numbers link consecutive detections. Only the enrollment box supplies identity.
    A rejected detection updates the anonymous tracker but never the target history.
    """

    def __init__(self, method, threshold=0.70, confirmations=3):
        if method not in METHODS:
            raise ValueError("unknown identity selector")
        if not _finite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("expected a confidence threshold in [0, 1]")
        if type(confirmations) is not int or confirmations < 1:
            raise ValueError("expected a positive number of confirmation frames")
        self.method = method
        self.threshold = threshold
        self.confirmations = confirmations
        self.reset()

    def reset(self):
        self.tracker = Tracker("motion", max_gap_s=_GAP)
        self.anchor = self.heading = self.bound = self.pending = None
        self.points = deque(maxlen=9)
        self.last = -1.0
        self.streak = 0
        self.rival = 0.0

    def _decide(self, candidates, ranked, unmatched, enrollment):
        previous, self.pending = self.pending, None
        if enrollment is not None:
            return enrollment, "The reference box establishes the target."
        if not candidates:
            return None, "No person was detected."
        if self.method == "never":
            return None, "The control declines every match after enrollment."
        best = ranked[0]
        if self.method in FORCED:
            return best, "The control selects the highest scoring visible person."
        winner = candidates[best]
        score = winner["confidence"]
        if len(ranked) > 1 and score - candidates[ranked[1]]["confidence"] < 0.05:
            return None, "Two candidates have comparable support."
        if score <= unmatched:
            return None, "The unmatched hypothesis has at least as much support."
        if score < self.threshold:
            return None, "The leading candidate falls below the confidence threshold."
        track = winner["track"]
        if track != self.bound:
            self.streak = self.streak + 1 if track == previous else 1
            if self.streak < self.confirmations:
                self.pending = track
                return None, "Awaiting fresh observations of the same candidate."
            return best, "Fresh observations confirm the identity."
        return best, "The current track still matches the enrolled person."

    def step(self, time_s, detections, pose, *, reference_box=None):
        """Consume one capture. Candidate indices follow the supplied detection order."""
        if not _finite(time_s) or time_s < 0 or time_s <= self.last:
            raise ValueError("expected strictly increasing capture times")
        if not isinstance(detections, (list, tuple)) or not all(isinstance(d, dict) for d in detections):
            raise ValueError("expected a sequence of detection records")
        if (self.anchor is None) != (reference_box is not None):
            raise ValueError("supply the reference box only at enrollment")
        try:
            pose = tuple(pose)
        except TypeError as exc:
            raise ValueError("expected a sequence of camera coordinates") from exc
        if len(pose) != 3 or not all(map(_finite, pose)):
            raise ValueError("expected a finite camera pose")
        pose = tuple(map(float, pose))
        time_s = float(time_s)
        heading = pose[2] if self.anchor is None else self.heading
        positions = [_position(d, pose, heading) for d in detections]
        features = [_normalize(d.get("feature")) for d in detections]
        anchor = self.anchor
        enrollment = None
        if reference_box is not None:
            box = _box(reference_box)
            matches = [i for i, d in enumerate(detections) if _iou(box, _box(d.get("box"))) >= 0.5]
            if len(matches) != 1:
                raise ValueError("enroll exactly one visible person")
            enrollment = matches[0]
            anchor = features[enrollment]
        if any(f.shape != anchor.shape for f in features):
            raise ValueError("inconsistent appearance dimensions")

        tracks = self.tracker.update(time_s, detections)
        if time_s - self.last > _GAP:
            self.bound = self.pending = None
        self.anchor, self.heading, self.last = anchor, heading, time_s
        age = time_s - self.points[-1][0] if self.points else 0.0
        x, y = _forecast(self.points, age) if self.points else positions[enrollment]
        spread = 0.10 + 0.18 * min(age, 3.0)
        candidates = []
        for d, track, feature, (u, v) in zip(detections, tracks, features, positions):
            candidates.append(
                dict(
                    track=track,
                    range_m=float(d["range_m"]),
                    bearing_rad=float(d["bearing_rad"]),
                    appearance=exp(-0.5 * (_variation(anchor, feature) / 0.12) ** 2),
                    motion=1 / (1 + ((v - y) / spread) ** 2),
                    depth=exp(-0.5 * ((u - x) / 0.10) ** 2),
                )
            )
        nearest = min((c["range_m"] for c in candidates), default=0.0)
        weights = [_weight(self.method, c, nearest, age) for c in candidates]
        ranked = sorted(range(len(weights)), key=weights.__getitem__, reverse=True)
        # Losing a plausible rival at the image boundary does not identify the remaining person.
        alternative = _UNMATCHED + (self.rival if len(weights) == 1 else 0.0)
        total = alternative + fsum(weights)
        unmatched = alternative / total if enrollment is None else 0.0
        for i, c in enumerate(candidates):
            c["confidence"] = weights[i] / total if enrollment is None else float(i == enrollment)
        if len(ranked) >= 2 and weights[ranked[0]] - weights[ranked[1]] < 0.05 * total:
            self.rival = weights[ranked[1]]

        chosen, reason = self._decide(candidates, ranked, unmatched, enrollment)
        if chosen is not None:
            if self.bound != tracks[chosen]:
                self.points.clear()
            x, y = positions[chosen]
            self.points.append((time_s, x, y))
            self.rival = age = 0.0
        self.bound = None if chosen is None else tracks[chosen]
        dx = x * cos(heading) - y * sin(heading) - pose[0]
        dy = x * sin(heading) + y * cos(heading) - pose[1]
        return dict(
            state="known" if chosen is not None else "unknown" if candidates else "missing",
            chosen=chosen,
            best=enrollment if enrollment is not None else ranked[0] if ranked else None,
            candidates=candidates,
            unmatched=unmatched,
            age_s=age,
            bearing_rad=remainder(atan2(dy, dx) - pose[2], tau),
            reason=reason,
        )
