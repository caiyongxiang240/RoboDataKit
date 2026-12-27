"""Project a standing person into a moving camera and sample an independent depth grid."""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from io import StringIO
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
    maximum: float | None = None
    depth_fx: float | None = None
    depth_fy: float | None = None
    depth_cx: float | None = None
    depth_cy: float | None = None
    depth_forward: float = 0.0
    depth_left: float = 0.0
    depth_up: float = 0.0
    depth_yaw: float = 0.0
    depth_pitch: float = 0.0
    depth_roll: float = 0.0

    def __post_init__(self):
        optional = {"depth_fx", "depth_fy", "depth_cx", "depth_cy", "maximum"}
        for key, value in vars(self).items():
            if key in optional and value is None:
                continue
            if type(value) not in (float, int) or not np.isfinite(value):
                raise ValueError(f"expected a finite camera parameter for {key}")
        if (
            min(self.fx, self.fy, self.neck_height, self.minimum, *depth_intrinsics(self)[:2]) <= 0
            or min(self.correction, self.offset) < 0
            or (self.maximum is not None and self.maximum < self.minimum)
        ):
            raise ValueError("invalid focal length, mounting or depth calibration")


def _resample(stamps, angles):
    """Interpolate unwrapped joint and tilt angles onto the 20 ms clock."""
    # An epoch timestamp may lose fractions of a microsecond upon subtraction.
    tolerance = 1e-6
    intervals = np.diff(stamps)
    if np.any(intervals <= 0) or np.any(intervals > 0.1 + tolerance):
        raise ValueError("timestamp must increase in seconds with gaps no larger than 100 ms")
    times = stamps - stamps[0]
    ticks = int((times[-1] + tolerance) * 50) + 1
    grid = np.arange(ticks) / 50
    if len(grid) == len(times) and np.allclose(grid, times, rtol=0, atol=tolerance):
        return angles
    return np.column_stack([np.interp(grid, times, channel) for channel in angles.T])


def motion_csv(path):
    """Read a path or raw CSV bytes into periodic 50 Hz residuals. Timestamps use seconds."""
    keys = ("gx", "gy", "gz", "nj1", "nj2", "head_joint")
    source = (
        StringIO(path.decode("utf-8-sig"), newline="")
        if isinstance(path, bytes)
        else Path(path).open(encoding="utf-8-sig", newline="")
    )
    with source:
        rows = csv.DictReader(source)
        names = rows.fieldnames or []
        if not set(keys) <= set(names) or len(names) != len(set(names)):
            raise ValueError(f"expected unique columns including {keys}")
        timed = "timestamp" in names
        columns = (*keys, "timestamp") if timed else keys
        try:
            samples = np.array([[float(row[key]) for key in columns] for row in rows])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid motion sample at line {rows.line_num}") from exc
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError("provide a recording with finite motion samples")
    if np.any(np.linalg.norm(samples[:, :3], axis=1) < 1e-6):
        raise ValueError("gravity vectors must be nonzero")
    gx, gy, gz = samples[:, :3].T
    tilt = np.column_stack((np.arctan2(-gy, -gz), np.arctan2(-gx, np.hypot(gy, gz))))
    angles = np.unwrap(np.column_stack((tilt, samples[:, 3:6])), axis=0)
    if timed:
        angles = _resample(samples[:, 6], angles)
    if len(angles) < 25:
        raise ValueError("provide at least 25 samples on the 50 Hz clock")
    # The simulator repeats the clip. Use the same boundary condition for the baseline.
    return angles - sum(np.roll(angles, i, axis=0) for i in range(-12, 13)) / 25


def motion_id(motion):
    """Identify exactly the five residual channels played back at 50 Hz, independent of file paths."""
    values = np.ascontiguousarray(motion, dtype="<f8")
    if values.ndim != 2 or values.shape[1] != 5 or not len(values) or not np.isfinite(values).all():
        raise ValueError("expected finite [ticks, 5] motion")
    return hashlib.sha256(values).hexdigest()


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


def camera_pose(camera, robot, angles, *, mount_pitch_rad=0.0):
    """Map camera axes (forward, left, up) to the world via neck and base rotations."""
    x, y, heading = robot
    roll, pitch, pan, nod, bank = angles
    body = _rotation(heading, pitch, roll)
    axes = body @ _rotation(pan, nod, bank)
    center = [x, y, 0] + body[:, 2] * camera.neck_height + axes[:, 0] * camera.offset
    if mount_pitch_rad:
        # The rigid sensor pair pivots about the color camera's optical center.
        axes = axes @ _rotation(0, mount_pitch_rad, 0)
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


def depth_intrinsics(camera):
    """Resolve the depth pinhole in native 40 by 30 pixels with a shared field of view by default."""
    return (
        camera.fx / 16 if camera.depth_fx is None else camera.depth_fx,
        camera.fy / 16 if camera.depth_fy is None else camera.depth_fy,
        camera.cx / 16 if camera.depth_cx is None else camera.depth_cx,
        camera.cy / 16 if camera.depth_cy is None else camera.depth_cy,
    )


def depth_rays(camera):
    """Cast through depth pixel centers. Flatten in row-major order for batched projection."""
    fx, fy, cx, cy = depth_intrinsics(camera)
    u, v = np.meshgrid(np.arange(40) + 0.5, np.arange(30) + 0.5)
    return np.column_stack((np.ones(u.size), (cx - u.ravel()) / fx, (cy - v.ravel()) / fy))


def depth_pose(camera, center, axes):
    """Transform the depth mount from the moving color camera frame into the world frame."""
    center, axes = np.asarray(center), np.asarray(axes)
    offset = [camera.depth_forward, camera.depth_left, camera.depth_up]
    angles = (camera.depth_yaw, camera.depth_pitch, camera.depth_roll)
    origin = center + axes @ offset if any(offset) else center
    return origin, axes @ _rotation(*angles) if any(angles) else axes


def depth_map(camera, rays, center, axes, person):
    """Return a 30 by 40 map of corrected radial ranges in meters. Missing returns use NaN."""
    return depth_frame(camera, rays, center, axes, person)[0]


def depth_frame(camera, rays, center, axes, person, *, bias_m=0.0):
    """Return the depth grid and distinguish missed rays from range rejection."""
    rays = np.asarray(rays)
    if rays.shape != (1200, 3):
        raise ValueError("expected one ray per pixel of the 40 by 30 depth grid")
    x, y, height = person
    grid = np.full((30, 40), np.nan)
    # Both sensors see the same vertical plane, oriented toward the color camera.
    delta = np.array([x, y]) - center[:2]
    distance = np.linalg.norm(delta)
    if distance < 1e-6:
        return grid, "no_hit"
    normal = delta / distance
    tangent = np.array([-normal[1], normal[0]])
    origin, rotation = depth_pose(camera, center, axes)
    offset = origin[:2] - center[:2]
    world = rays @ rotation.T
    forward = world[:, :2] @ normal
    separation = distance - offset @ normal
    t = np.divide(separation, forward, out=np.zeros_like(forward), where=np.abs(forward) > 1e-9)
    lateral = abs((world[:, :2] @ tangent) * t + offset @ tangent)
    z = (origin[2] + t * world[:, 2]) / height
    radius = np.where(z > 0.86, 0.085, np.where(z > 0.49, 0.21, 0.15))
    hits = (t > 0) & (lateral <= radius) & (z >= 0) & (z <= 1)
    if not hits.any():
        return grid, "no_hit"
    ranges = t[hits] * np.linalg.norm(rays[hits], axis=1) - camera.correction
    if bias_m:
        ranges += bias_m
    # Preserve near-field rejection. A longer oblique ray must not mask a blind foreground.
    nearest = ranges.min()
    if nearest < camera.minimum or (camera.maximum is not None and nearest > camera.maximum):
        return grid, "range_rejected"
    if camera.maximum is not None:
        ranges[ranges > camera.maximum] = np.nan
    grid.ravel()[hits] = ranges
    return grid, "valid"


def depth_summary(grid):
    """Summarize the valid depth pixels without serializing a full map at every decision."""
    grid = np.asarray(grid, dtype=float)
    if grid.shape != (30, 40):
        raise ValueError("expected a 30 by 40 depth map")
    values = grid[np.isfinite(grid) & (grid > 0)]
    return dict(
        depth=float(values.min()) if values.size else None,
        depth_hits=values.size,
        depth_coverage=values.size / grid.size,
    )


def measure_depth(camera, rays, center, axes, person):
    """Read the closest valid range from the same grid used for diagnostics."""
    return depth_summary(depth_map(camera, rays, center, axes, person))["depth"]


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
