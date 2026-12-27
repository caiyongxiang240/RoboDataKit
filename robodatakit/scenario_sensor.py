"""Project a standing person into a moving camera and sample an independent depth grid."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from math import atan2, cos, sin
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Camera:
    """Example mounting, radial distortion and range calibration. Lengths are in meters."""

    fx: float = 440.0
    fy: float = 440.0
    cx: float = 320.0
    cy: float = 240.0
    k1: float = -0.03
    k2: float = 0.005
    neck_height: float = 1.15
    offset: float = 0.06
    correction: float = 0.30
    minimum: float = 0.19

    def __post_init__(self):
        if not all(type(v) in (float, int) and np.isfinite(v) for v in vars(self).values()):
            raise ValueError("camera parameters must be finite numbers")
        if (
            min(self.fx, self.fy, self.neck_height, self.minimum) <= 0
            or min(self.correction, self.offset) < 0
        ):
            raise ValueError("invalid focal length, mounting or depth calibration")


def motion_csv(path):
    """Extract a periodic residual from 50 Hz gravity vectors and neck angles in radians."""
    keys = ("gx", "gy", "gz", "nj1", "nj2", "head_joint")
    with Path(path).open(encoding="utf-8", newline="") as source:
        rows = csv.DictReader(source)
        if not set(keys) <= set(rows.fieldnames or ()):
            raise ValueError(f"expected columns {keys}")
        samples = np.array([[float(row[key]) for key in keys] for row in rows])
    if len(samples) < 25 or not np.isfinite(samples).all():
        raise ValueError("provide at least 25 finite samples at 50 Hz")
    if np.any(np.linalg.norm(samples[:, :3], axis=1) < 1e-6):
        raise ValueError("gravity vectors must be nonzero")
    gx, gy, gz = samples[:, :3].T
    tilt = np.column_stack((np.arctan2(-gy, -gz), np.arctan2(-gx, np.hypot(gy, gz))))
    angles = np.unwrap(np.column_stack((tilt, samples[:, 3:])), axis=0)
    return angles - sum(np.roll(angles, i, axis=0) for i in range(-12, 13)) / 25


def _rotation(yaw, pitch, roll):
    a, b = cos(yaw), sin(yaw)
    c, d = cos(pitch), sin(pitch)
    e, f = cos(roll), sin(roll)
    return np.array(
        [
            [a * c, -b * e - a * d * f, b * f - a * d * e],
            [b * c, a * e - b * d * f, -a * f - b * d * e],
            [d, c * f, c * e],
        ]
    )


def camera_pose(camera, robot, angles):
    """Map camera axes (forward, left, up) to the world via neck and base rotations."""
    x, y, heading = robot
    roll, pitch, pan, nod, bank = angles
    body = _rotation(heading, pitch, roll)
    axes = body @ _rotation(pan, nod, bank)
    center = [x, y, 0] + body[:, 2] * camera.neck_height + axes[:, 0] * camera.offset
    return center, axes


# (lateral displacement in meters, fraction of height). Pairs extend from left to right.
LANDMARKS = np.array(
    [
        (0, 1),
        (0.08, 0.93),
        (-0.08, 0.93),
        (0, 0.78),
        (0, 0.60),
        (0.21, 0.83),
        (-0.21, 0.83),
        (0.26, 0.66),
        (-0.26, 0.66),
        (0.29, 0.49),
        (-0.29, 0.49),
        (0.16, 0.54),
        (-0.16, 0.54),
        (0.13, 0.29),
        (-0.13, 0.29),
        (0.12, 0.03),
        (-0.12, 0.03),
    ]
)
LINKS = (
    (0, 1),
    (0, 2),
    (1, 2),
    (1, 3),
    (2, 3),
    (3, 4),
    (5, 6),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (12, 14),
    (13, 15),
    (14, 16),
)


def project(camera, center, axes, person):
    """The person faces the lens. Discard points behind the camera and outside the image."""
    x, y, height = person
    dx, dy = x - center[0], y - center[1]
    angle = atan2(dy, dx)
    lat, z = LANDMARKS.T
    local = (np.column_stack((x - lat * sin(angle), y + lat * cos(angle), z * height)) - center) @ axes
    uv = -local[:, 1:] / np.maximum(local[:, 0:1], 1e-6)
    r2 = np.sum(uv**2, axis=1, keepdims=True)
    pixels = uv * (1 + r2 * (camera.k1 + camera.k2 * r2)) * [camera.fx, camera.fy] + [
        camera.cx,
        camera.cy,
    ]
    visible = (local[:, 0] > 0) & (pixels >= 0).all(axis=1) & (pixels < [640, 480]).all(axis=1)
    return tuple((float(u), float(v)) if ok else None for (u, v), ok in zip(pixels, visible))


def depth_rays(camera):
    """Create a pinhole time-of-flight grid co-located with the color camera."""
    u, v = np.meshgrid(np.arange(8, 640, 16), np.arange(8, 480, 16))
    return np.column_stack(
        (np.ones(u.size), (camera.cx - u.ravel()) / camera.fx, (camera.cy - v.ravel()) / camera.fy)
    )


def measure_depth(camera, rays, center, axes, person):
    """Intersect rays with a vertical silhouette and apply the range correction."""
    x, y, height = person
    delta = np.array([x, y]) - center[:2]
    distance = np.linalg.norm(delta)
    if distance < 1e-6:
        return None
    normal = delta / distance
    world = rays @ axes.T
    forward = world[:, :2] @ normal
    t = distance / np.maximum(forward, 1e-9)
    lateral = abs(world[:, :2] @ [-normal[1], normal[0]]) * t
    z = (center[2] + t * world[:, 2]) / height
    radius = np.where(z > 0.86, 0.085, np.where(z > 0.49, 0.21, 0.15))
    hits = (forward > 0) & (lateral <= radius) & (z >= 0) & (z <= 1)
    if not hits.any():
        return None
    corrected = float(np.min(t[hits] * np.linalg.norm(rays[hits], axis=1))) - camera.correction
    return corrected if corrected >= camera.minimum else None


def estimate(camera, pixels, pan, depth):
    """Pair known widths with their pixel spans. A depth-only return supplies no new bearing."""
    spans = []
    for left in (1, 5, 11):
        a, b = pixels[left : left + 2]
        if a is not None and b is not None:
            spans.append((abs(a[0] - b[0]), 2 * LANDMARKS[left, 0], (a[0] + b[0]) / 2))
    if len(spans) < 2 or pixels[3] is None:
        return False, depth, None
    width, size, mid = max(spans)
    if width < 1:
        return False, depth, None
    angle = atan2(camera.cx - mid, camera.fx)
    # The apparent horizontal span of a viewer-facing segment grows with sec(angle)^2.
    radius = camera.fx * size / (width * cos(angle) ** 2)
    return True, float(radius + camera.offset), angle + pan


def draw_view(pixels):
    """Rasterize only the projected points and visible links available to the policy."""
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (640, 480), "#122235")
    draw = ImageDraw.Draw(image)
    for i, j in LINKS:
        if pixels[i] and pixels[j]:
            draw.line([pixels[i], pixels[j]], fill="#59c9c0", width=7)
    for point in pixels:
        if point:
            x, y = point
            draw.ellipse((x - 5, y - 5, x + 5, y + 5), fill="#ffbd6b")
    return np.asarray(image)
