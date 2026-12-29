"""Associate person boxes online using motion and optional clothing histograms."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from math import ceil, floor, hypot, inf, isfinite
from numbers import Real

import numpy as np

from .perception_metrics import _iou

_STALE_S = 0.5


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


def _box(box):
    if (
        not isinstance(box, (list, tuple, np.ndarray))
        or np.shape(box) != (4,)
        or not all(map(_finite, box))
    ):
        raise ValueError("expected four finite box edges")
    left, top, right, bottom = map(float, box)
    if right <= left or bottom <= top or not isfinite((right - left) * (bottom - top)):
        raise ValueError("expected a finite box with positive width and height")
    return left, top, right, bottom


def describe(rgb, box):
    """Return a unit-mass color histogram with separate upper and lower body regions."""
    if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("expected an H × W × 3 uint8 RGB image")
    left, top, right, bottom = _box(box)
    height, width = rgb.shape[:2]
    x1, y1 = max(0, floor(left)), max(0, floor(top))
    x2, y2 = min(width, ceil(right)), min(height, ceil(bottom))
    if x1 >= x2 or y1 >= y2:
        raise ValueError("expected a box that intersects the image")
    margin = int(0.15 * (x2 - x1))
    crop = rgb[y1:y2, x1 + margin : x2 - margin]
    r, g, b = (crop.astype(np.uint16) >> 5).transpose(2, 0, 1)
    bins = 64 * r + 8 * g + b
    bins[(y2 - y1 + 1) // 2 :] += 512
    return np.bincount(bins.ravel(), minlength=1024) / bins.size


def _normalize(feature):
    values = np.asarray(feature)
    if values.ndim != 1 or values.dtype.kind not in "fiu":
        raise ValueError("expected a one-dimensional appearance histogram")
    values = values.astype(float, copy=False)
    total = values.sum()
    if not isfinite(total) or total <= 0 or np.any(values < 0):
        raise ValueError("expected finite nonnegative values with positive mass")
    return values / total


def _variation(a, b):
    return min(1.0, float(np.abs(a - b).sum()) / 2)


def distance(a, b):
    """Measure total variation, from zero for identical colors to one for disjoint colors."""
    a, b = _normalize(a), _normalize(b)
    if a.shape != b.shape:
        raise ValueError("expected appearance histograms of equal length")
    return _variation(a, b)


def _assign(costs):
    """Minimum-cost one-to-one matching with a unit cost for leaving each row unmatched.

    The rectangular Hungarian algorithm adds one row at a time. Column zero anchors
    each augmenting path. Extra columns allow every track to decline a detection.
    """
    n = len(costs)
    if not n:
        return []
    m = len(costs[0])
    if not m:
        return [None] * n
    size = m + n
    u, v = [0.0] * (n + 1), [0.0] * (size + 1)
    owner, parent = [0] * (size + 1), [0] * (size + 1)
    for row in range(1, n + 1):
        owner[0] = row
        column = 0
        used, slack = [False] * (size + 1), [inf] * (size + 1)
        while owner[column]:
            used[column] = True
            i = owner[column]
            delta, nxt = inf, 0
            for j in range(1, size + 1):
                if used[j]:
                    continue
                # Each row owns a private dummy column so gated tracks do not compete for it.
                if j <= m:
                    cost = costs[i - 1][j - 1]
                else:
                    cost = 1.0 if j == m + i else inf
                reduced = cost - u[i] - v[j]
                if reduced < slack[j]:
                    slack[j], parent[j] = reduced, column
                if slack[j] < delta or (slack[j] == delta and owner[nxt] and not owner[j]):
                    delta, nxt = slack[j], j
            for j in range(size + 1):
                if used[j]:
                    u[owner[j]] += delta
                    v[j] -= delta
                else:
                    slack[j] -= delta
            column = nxt
        while column:
            owner[column] = owner[parent[column]]
            column = parent[column]
    matches = [None] * n
    for j in range(1, m + 1):
        if owner[j] and costs[owner[j] - 1][j - 1] < 1.0:
            matches[owner[j] - 1] = j - 1
    return matches


def _center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


@dataclass
class _Track:
    number: int
    seen: float
    box: tuple
    vx: float = 0.0
    vy: float = 0.0
    gallery: deque = field(default_factory=lambda: deque(maxlen=8))

    def observe(self, now, box, feature):
        dt = now - self.seen
        x, y = _center(self.box)
        u, v = _center(box)
        self.vx = 0.875 * self.vx + 0.125 * (u - x) / dt
        self.vy = 0.875 * self.vy + 0.125 * (v - y) / dt
        self.seen, self.box = now, box
        if feature is not None:
            self.gallery.append(feature)

    def cost(self, now, box, feature):
        dt = now - self.seen
        # Limit extrapolation when the camera or pedestrian could have changed direction.
        dx, dy = self.vx * min(dt, 0.75), self.vy * min(dt, 0.75)
        a, b, c, d = self.box
        predicted = (a + dx, b + dy, c + dx, d + dy)
        x, y = _center(predicted)
        u, v = _center(box)
        w, h = box[2] - box[0], box[3] - box[1]
        scale = max(h / (d - b), (d - b) / h)
        residual = hypot((x - u) / max(c - a, w), (y - v) / max(d - b, h))
        gate = 0.6 + 2.0 * dt
        if scale > 2.0 or residual > gate:
            return inf
        motion = 0.5 * (1 - _iou(predicted, box) + residual / gate)
        if feature is None:
            return motion
        appearance = min(_variation(old, feature) for old in self.gallery)
        if appearance > (0.40 if dt > _STALE_S + 1e-9 else 0.60):
            return inf
        return 0.2 * motion + 0.8 * appearance


def _gate_returns(tracks, now, costs):
    """After a gap, require an unambiguous best match in both directions."""
    result = []
    for i, (track, row) in enumerate(zip(tracks, costs)):
        if not row or now - track.seen <= _STALE_S + 1e-9:
            result.append(row)
            continue
        j = min(range(len(row)), key=row.__getitem__)
        # Compare before pruning so a tie cannot resolve itself through row order.
        alternate = min((v for k, v in enumerate(row) if k != j), default=inf)
        competitor = min((r[j] for k, r in enumerate(costs) if k != i), default=inf)
        gated = [inf] * len(row)
        if row[j] + 0.05 <= min(alternate, competitor, 1.0):
            gated[j] = row[j]
        result.append(gated)
    return result


class Tracker:
    """Maintain a single camera stream. Only detections in the current image receive IDs."""

    def __init__(self, method="appearance", max_gap_s=3.0):
        if method not in ("motion", "appearance"):
            raise ValueError("expected motion or appearance association")
        if not _finite(max_gap_s) or max_gap_s <= 0:
            raise ValueError("expected a positive track lifetime")
        self.method = method
        self.max_gap_s = max_gap_s
        self._tracks = []
        self._time = -1.0
        self._next = 1
        self._dimension = None

    def update(self, time_s, detections):
        """Return positive track numbers in detection order at strictly increasing times."""
        if not _finite(time_s) or time_s < 0 or time_s <= self._time:
            raise ValueError("expected strictly increasing nonnegative observation times")
        if not isinstance(detections, (list, tuple)):
            raise ValueError("expected a sequence of detections")
        time_s = float(time_s)
        observations = []
        dimension = self._dimension
        for obj in detections:
            if not isinstance(obj, dict) or not _finite(obj.get("score")) or not 0 <= obj["score"] <= 1:
                raise ValueError("expected a detection score in [0, 1]")
            feature = None
            if self.method == "appearance":
                feature = _normalize(obj.get("feature"))
                if dimension is not None and feature.size != dimension:
                    raise ValueError("inconsistent appearance dimensions")
                dimension = feature.size
            observations.append((_box(obj.get("box")), feature))

        tracks = [t for t in self._tracks if time_s - t.seen <= self.max_gap_s + 1e-9]
        costs = [[t.cost(time_s, *obs) for obs in observations] for t in tracks]
        ids = [None] * len(observations)
        for track, j in zip(tracks, _assign(_gate_returns(tracks, time_s, costs))):
            if j is not None:
                track.observe(time_s, *observations[j])
                ids[j] = track.number
        for j, (box, feature) in enumerate(observations):
            if ids[j] is None:
                track = _Track(self._next, time_s, box)
                if feature is not None:
                    track.gallery.append(feature)
                ids[j] = self._next
                self._next += 1
                tracks.append(track)
        self._tracks, self._time, self._dimension = tracks, time_s, dimension
        return ids
