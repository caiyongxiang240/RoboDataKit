"""Render two people into aligned color and range images, with a separate scoring mask."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, hypot, sin

import numpy as np

from .scenario import Scenario

WIDTH, HEIGHT = 160, 120
FX, CX = 110.0, 80.0
SCHEDULES = {
    "brief": "Brief occlusion",
    "extended": "Extended occlusion",
    "departure": "Target departure",
    "crossing": "Open crossing",
    "parallel": "Separated people",
    "partition": "Separated people with screen",
}
_SHIRTS = ((31, 124, 203), (224, 82, 45))


@dataclass(frozen=True)
class Crossing:
    """Mirror both paths and vary the visibility and distinctiveness of the reference."""

    schedule: str = "brief"
    side: int = 1
    uniform: bool = False

    def __post_init__(self):
        if self.schedule not in SCHEDULES or type(self.side) is not int or self.side not in (-1, 1):
            raise ValueError("choose a supported crossing and initial side")
        if type(self.uniform) is not bool:
            raise ValueError("expected a Boolean uniform flag")

    @property
    def hide_s(self):
        return 2.0 if self.schedule in ("brief", "extended", "departure", "partition") else None

    @property
    def return_s(self):
        return {"brief": 2.8, "extended": 4.4, "partition": 2.8}.get(self.schedule)

    def screened(self, time):
        return self.hide_s is not None and self.hide_s <= time < (self.return_s or 2.8)

    def actors(self, time):
        """Return world positions for scoring and projection. A departed target stays absent."""
        if self.schedule in ("parallel", "partition"):
            return ((3.45, 0.82 * self.side), (4.10, -0.95 * self.side))
        u = min(1.0, max(0.0, (time - 0.55) / 4.1))
        x = 4.10 - 1.55 * min(1.0, time / 1.8)
        target = (3.45, (0.82 - 1.64 * u) * self.side)
        if self.schedule == "departure" and time >= 2.0:
            target = None
        return target, (x, (-0.95 + 1.75 * u) * self.side)

    def control(self):
        """Only speed and turn limits are used by the steering controller."""
        return Scenario(case="approach_center", duration=15.0, turn=0.09, speed=0, approach_speed=0.32)


def _silhouette(draw, x, y, scale, shirt):
    """Draw an upright figure. Only the garment has high color saturation."""

    def rect(left, top, right, bottom):
        return (
            round(x + left * scale),
            round(y + top * scale),
            round(x + right * scale),
            round(y + bottom * scale),
        )

    trousers = (54, 69, 86)
    for side in (-0.11, 0.11):
        draw.rectangle(rect(side - 0.08, 0.2, side + 0.08, 1.11), fill=trousers)
        draw.rectangle(rect(side - 0.10, 1.07, side + 0.10, 1.15), fill=(26, 41, 52))
    draw.ellipse(rect(-0.14, -0.56, 0.14, -0.26), fill=(209, 184, 165))
    draw.pieslice(rect(-0.15, -0.58, 0.15, -0.29), 180, 360, fill=(49, 55, 68))
    draw.rounded_rectangle(
        rect(-0.23, -0.26, 0.23, 0.32), radius=max(1, round(0.08 * scale)), fill=shirt
    )
    for side in (-0.23, 0.23):
        draw.rounded_rectangle(
            rect(side - 0.05, -0.19, side + 0.05, 0.25), radius=max(1, round(0.04 * scale)), fill=shirt
        )
        draw.ellipse(rect(side - 0.05, 0.25, side + 0.05, 0.36), fill=(209, 184, 165))


def render(scene, pose, time):
    """Project far to near. The opaque partition stands between the two paths."""
    from PIL import Image, ImageDraw

    x, y, yaw = pose
    view = Image.new("RGB", (WIDTH, HEIGHT), (223, 231, 236))
    pen = ImageDraw.Draw(view)
    pen.rectangle((0, 60, WIDTH, HEIGHT), fill=(192, 206, 211))
    for row in (66, 74, 87, 108):
        pen.line((0, row, WIDTH, row), fill=(164, 181, 188))
    for col in range(-200, 361, 56):
        pen.line((80, 60, col, HEIGHT), fill=(164, 181, 188))
    if scene.screened(time):
        left, right = 0, WIDTH
        if scene.schedule == "partition":
            # The half screen ends on the midline between the two stationary people.
            dx = 2.95 - x
            edge = round(CX + FX * (y * cos(yaw) + dx * sin(yaw)) / (dx * cos(yaw) - y * sin(yaw)))
            if scene.side == 1:
                right = edge
            else:
                left = edge
        pen.rectangle((left, 4, right, 106), fill=(143, 155, 166))
        for col in range(left, right, 10):
            pen.line((col, 4, col, 106), fill=(126, 138, 149))
    depth = np.zeros((HEIGHT, WIDTH), dtype=np.uint16)
    owner = np.zeros_like(depth, dtype=np.uint8)
    layers = []
    for actor, pos in enumerate(scene.actors(time), 1):
        if pos is None:
            continue
        if scene.screened(time) and pos[0] > 2.95:
            if scene.schedule != "partition":
                continue
            intercept = y + (pos[1] - y) * (2.95 - x) / (pos[0] - x)
            if intercept * scene.side > 0:
                continue
        dx, dy = pos[0] - x, pos[1] - y
        z = dx * cos(yaw) + dy * sin(yaw)
        if z < 0.20:
            continue
        center = CX - FX * (dy * cos(yaw) - dx * sin(yaw)) / z
        layers.append((z, center, hypot(dx, dy), actor))
    for z, center, distance, actor in sorted(layers, reverse=True):
        layer = Image.new("RGBA", view.size)
        shirt = (int(scene.side < 0) + (actor - 1) * int(not scene.uniform)) % 2
        _silhouette(ImageDraw.Draw(layer), center, 53, FX / z, _SHIRTS[shirt])
        mask = layer.getchannel("A")
        view.paste(layer, mask=mask)
        covered = np.asarray(mask) != 0
        depth[covered] = round(1000 * distance)
        owner[covered] = actor
    return np.asarray(view), depth, owner


def detect_people(rgb, depth):
    """Find saturated torso regions and split touching silhouettes at range discontinuities."""
    from .identity_tracker import describe

    if (
        rgb.shape != (HEIGHT, WIDTH, 3)
        or rgb.dtype != np.uint8
        or depth.shape != (HEIGHT, WIDTH)
        or depth.dtype != np.uint16
    ):
        raise ValueError("expected aligned 160 × 120 RGB and millimeter range images")
    # Red and blue separate the two garment hues from the neutral background and skin.
    mask = (np.abs(rgb[:, :, 0].astype(np.int16) - rgb[:, :, 2]) >= 80) & (depth > 0)
    ys, xs = np.nonzero(mask)
    detections = []
    # Use one horizontal component per contiguous range band. This also separates
    # a visible sliver of a partially hidden body from the nearer torso.
    ranges = depth[ys, xs]
    for level in np.unique(ranges // 50):
        band = (ranges // 50) == level
        bx, by = xs[band], ys[band]
        cols = np.unique(bx)
        for component in np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1):
            left, right = int(component[0]), int(component[-1]) + 1
            subset = (bx >= left) & (bx < right)
            top, bottom = int(by[subset].min()), int(by[subset].max()) + 1
            width, height = right - left, bottom - top
            if width < 4 or height < 5 or width < 0.43 * height:
                continue
            box = [left, top, right, bottom]
            detections.append(
                dict(
                    box=box,
                    score=min(1.0, width / (0.9 * height)),
                    feature=describe(rgb, box),
                    range_m=float(np.median(depth[by[subset], bx[subset]])) / 1000,
                    bearing_rad=atan2(CX - (left + right - 1) * 0.5, FX),
                )
            )
    return sorted(detections, key=lambda d: d["box"])
