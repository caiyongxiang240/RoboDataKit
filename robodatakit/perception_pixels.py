"""Learn appearance and apparent size from labeled, single-person landmark views."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil, isfinite
from numbers import Real

import numpy as np

_HEIGHT, _WIDTH = 120, 160
_BINS = 16**3
_MARGIN = 3.0  # Two 1.5-pixel margins around the projected landmark extents.


def _bins(image):
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.shape != (_HEIGHT, _WIDTH, 3)
    ):
        raise ValueError("expected one 120 x 160 uint8 RGB landmark view")
    # Pack the high nibble of each channel into a 12-bit color index.
    result = (image[..., 0].astype(np.uint16) & 240) << 4
    result |= image[..., 1] & 240
    result |= image[..., 2] >> 4
    return result


def _finite(x):
    return isinstance(x, Real) and not isinstance(x, bool) and isfinite(x)


def _span(left, right, fx, cx):
    # A viewer-facing segment grows with sec(bearing)^2 away from the principal axis.
    tangent = ((left + right) / 2 - cx) / fx
    return (right - left - _MARGIN) / (1 + tangent**2)


@dataclass(frozen=True)
class PixelDetector:
    """A foreground lookup table and a monocular width model for the v2.5 renderer."""

    colors: tuple[int, ...]
    width_m: float
    support_px: float
    fx: float
    cx: float
    offset_m: float
    _lookup: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if (
            not isinstance(self.colors, (tuple, list))
            or not self.colors
            or any(type(c) is not int or not 0 <= c < _BINS for c in self.colors)
        ):
            raise ValueError("expected a nonempty list of foreground colors")
        if (
            not all(map(_finite, (self.width_m, self.support_px, self.fx, self.cx, self.offset_m)))
            or min(self.width_m, self.support_px, self.fx) <= 0
            or self.offset_m < 0
        ):
            raise ValueError("invalid detector calibration")
        lookup = np.zeros(_BINS, dtype=bool)
        lookup[list(self.colors)] = True
        lookup.setflags(write=False)
        object.__setattr__(self, "colors", tuple(self.colors))
        object.__setattr__(self, "_lookup", lookup)

    def __call__(self, image):
        """Find a single visible extent. The score measures horizontal support."""
        mask = self._lookup[_bins(image)]
        columns = np.flatnonzero(mask.any(axis=0))
        if not len(columns):
            return []
        rows = np.flatnonzero(mask.any(axis=1))
        left, right = max(0.0, float(columns[0]) - 0.5), float(columns[-1]) + 0.5
        top, bottom = max(0.0, float(rows[0]) - 0.5), float(rows[-1]) + 0.5
        span = _span(left, right, self.fx, self.cx)
        if span <= 0:
            return []
        return [
            dict(
                box=[left, top, right, bottom],
                score=min(1.0, span / self.support_px),
                range_m=self.offset_m + self.fx * self.width_m / span,
            )
        ]

    def to_dict(self):
        return dict(
            colors=list(self.colors),
            width_m=float(self.width_m),
            support_px=float(self.support_px),
            fx=float(self.fx),
            cx=float(self.cx),
            offset_m=float(self.offset_m),
        )

    @classmethod
    def from_dict(cls, record):
        keys = {"colors", "width_m", "support_px", "fx", "cx", "offset_m"}
        if not isinstance(record, dict) or set(record) != keys:
            raise ValueError("invalid pixel detector record")
        return cls(**record)


def fit_pixels(examples, *, fx=110.0, cx=80.0, offset_m=0.06):
    """Fit from an iterator of (RGB, targets) pairs from the training split only."""
    if not all(map(_finite, (fx, cx, offset_m))) or fx <= 0 or offset_m < 0:
        raise ValueError("invalid camera calibration")
    total = np.zeros(_BINS, dtype=np.int64)
    inside = np.zeros_like(total)
    widths, spans = [], []
    for image, targets in examples:
        indices = _bins(image)
        total += np.bincount(indices.ravel(), minlength=_BINS)
        if not isinstance(targets, (tuple, list)) or len(targets) > 1:
            raise ValueError("expected at most one labeled person per landmark image")
        if not targets:
            continue
        target = targets[0]
        box = target.get("box") if isinstance(target, dict) else None
        if not isinstance(box, (tuple, list)) or len(box) != 4 or not all(map(_finite, box)):
            raise ValueError("expected a finite bounding box")
        left, top, right, bottom = box
        distance = target.get("range_m")
        if not (
            0 <= left < right <= _WIDTH
            and 0 <= top < bottom <= _HEIGHT
            and _finite(distance)
            and distance > offset_m
        ):
            raise ValueError("expected an in-frame box and a positive camera range")
        region = indices[ceil(top) : ceil(bottom), ceil(left) : ceil(right)]
        inside += np.bincount(region.ravel(), minlength=_BINS)
        span = _span(left, right, fx, cx)
        if left > 0 and right < _WIDTH and span > 0:
            spans.append(span)
            widths.append(span * (distance - offset_m) / fx)
    # A training box includes background. Retain colors strongly associated with a target.
    colors = np.flatnonzero((total > 0) & (5 * inside >= 4 * total)).tolist()
    if not colors or not widths:
        raise ValueError("need foreground evidence and a person with measurable horizontal extent")
    return PixelDetector(
        colors, float(np.median(widths)), float(np.percentile(spans, 10)), fx, cx, offset_m
    )
