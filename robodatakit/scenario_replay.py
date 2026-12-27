"""Recreate the policy's first-person images from a saved camera and person trajectory."""

import math
from pathlib import Path

import numpy as np

from .scenario import ACTIONS, SENSOR_HZ
from .scenario_sensor import (
    Camera,
    draw_view,
    project,
    depth_pose,
    depth_intrinsics,
    depth_map,
    depth_rays,
    LANDMARKS,
)


def _geometry(frame, index):
    pose = frame["camera"]
    center = np.asarray(pose["center"], dtype=float)
    axes = np.asarray(pose["axes"], dtype=float)
    person = np.asarray(frame["person"], dtype=float)
    if (
        center.shape != (3,)
        or axes.shape != (3, 3)
        or person.shape != (3,)
        or not all(np.isfinite(a).all() for a in (center, axes, person))
        or not np.allclose(axes.T @ axes, np.eye(3), atol=1e-6)
        or np.linalg.det(axes) < 0
        or person[2] <= 0
    ):
        raise ValueError(f"invalid camera or person pose in frame {index}")
    if not math.isclose(frame["time"], index / SENSOR_HZ, abs_tol=1e-7, rel_tol=0):
        raise ValueError(f"expected a contiguous {SENSOR_HZ} Hz clock at frame {index}")
    return center, axes, person


def render_views(trace):
    """Yield the RGB sequence independently of decisions, tracking and the original motion file."""
    camera = Camera(**trace["camera"])
    if not trace["frames"]:
        raise ValueError("empty camera trajectory")
    for index, frame in enumerate(trace["frames"]):
        geometry = _geometry(frame, index)
        pixels = (None,) * len(LANDMARKS) if frame.get("rgb_masked") else project(camera, *geometry)
        yield draw_view(pixels)


def render_depth(trace):
    """Reconstruct corrected depth in meters, respecting outages on the recorded clock."""
    camera = Camera(**trace["camera"])
    rays = depth_rays(camera)
    if not trace["frames"]:
        raise ValueError("empty camera trajectory")
    for index, row in enumerate(trace["frames"]):
        geometry = _geometry(row, index)
        yield (
            np.full((30, 40), np.nan) if row.get("depth_masked") else depth_map(camera, rays, *geometry)
        )


def _overview(trace):
    """Return a drawing function with fixed world bounds over the entire trajectory."""
    from PIL import Image, ImageDraw

    rows = trace["frames"]
    robots = np.asarray([r["robot"] for r in rows], dtype=float)
    people = np.asarray([r["person"] for r in rows], dtype=float)
    if robots.shape != (len(rows), 3) or people.shape != robots.shape or not np.isfinite(robots).all():
        raise ValueError("invalid overview trajectory")
    paths = np.vstack((robots, people))[:, :2]
    center = (paths.min(axis=0) + paths.max(axis=0)) / 2
    scale = 240 / max(1, np.ptp(paths, axis=0).max())
    lens = Camera(**trace["camera"])

    def point(x, y, _):
        return 160 - scale * (y - center[1]), 176 - scale * (x - center[0])

    trail = []

    def render(i, rgb):
        canvas = Image.new("RGB", (960, 480), "#0b1624")
        canvas.paste(Image.fromarray(rgb), (0, 0))
        row = rows[i]
        if row["action"] not in ACTIONS:
            raise ValueError(f"invalid activity in frame {i}")
        # Clip the horizontal depth fan to the map. The policy receives the original view.
        panel = Image.new("RGB", (320, 320), "#0b1624")
        draw = ImageDraw.Draw(panel)
        pose = row["camera"]
        origin, axes = depth_pose(lens, np.asarray(pose["center"]), np.asarray(pose["axes"]))
        fx, _, cx0, _ = depth_intrinsics(lens)
        cx, cy = point(*origin)
        fan = [(cx, cy)]
        for u in (0, 40):
            dx, dy = (axes[:, 0] + axes[:, 1] * ((cx0 - u) / fx))[:2]
            fan.append((cx - 500 * dy, cy - 500 * dx))
        draw.polygon(fan, fill="#15363f")
        x, y = point(*robots[i])
        px, py = point(*people[i])
        trail.append((x, y))
        if i:
            draw.line(trail, fill="#57969f", width=3)
        yaw = robots[i, 2]
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill="#59c9c0")
        draw.line([(x, y), (x - 18 * math.sin(yaw), y - 18 * math.cos(yaw))], fill="#59c9c0", width=4)
        draw.ellipse((px - 6, py - 6, px + 6, py + 6), fill="#ffbd6b")
        draw.rectangle((0, 0, 320, 34), fill="#0b1624")
        for offset, label, color in [(20, "Robot", "#59c9c0"), (161, "Person", "#ffbd6b")]:
            draw.ellipse((offset, 13, offset + 9, 22), fill=color)
            draw.text((offset + 16, 7), label, font_size=16, fill=color)
        canvas.paste(panel, (640, 0))
        draw = ImageDraw.Draw(canvas)
        draw.text((660, 334), row["action"].upper(), font_size=21, fill="#59c9c0")
        draw.text((940, 334), f"{row['time']:.2f} s", font_size=21, fill="#f3f6ff", anchor="ra")
        info = [
            ("Track", str(row["track_id"] or "None")),
            ("Color detection", "Yes" if row["rgb"] else "No"),
            ("Depth", f"{row['depth']:.2f} m" if row["depth"] is not None else "Missing"),
        ]
        for n, (label, value) in enumerate(info):
            y = 372 + n * 31
            draw.text((660, y), label, font_size=17, fill="#a9c2e1")
            draw.text((940, y), value, font_size=17, fill="#f3f6ff", anchor="ra")
        return np.asarray(canvas)

    return render


def export_video(trace, output, *, overview=False):
    """Encode each reading exactly once, without interpolating missing geometry."""
    import av

    path = Path(output)
    if path.suffix.lower() != ".mp4":
        raise ValueError("specify a new .mp4 file")
    if not trace["frames"]:
        raise ValueError("empty camera trajectory")
    render = _overview(trace) if overview else None
    with path.open("xb") as target:
        try:
            with av.open(target, "w", format="mp4") as dst:
                stream = dst.add_stream("libx264", rate=SENSOR_HZ)
                codec = stream.codec_context
                codec.width, codec.height = (960 if overview else 640), 480
                codec.pix_fmt = "yuv420p"
                for i, image in enumerate(render_views(trace)):
                    if render:
                        image = render(i, image)
                    frame = av.VideoFrame.from_ndarray(image, format="rgb24")
                    frame.pts = i
                    for packet in stream.encode(frame):
                        dst.mux(packet)
                for packet in stream.encode():
                    dst.mux(packet)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
    return {"frames": len(trace["frames"]), "fps": SENSOR_HZ, "output": str(path)}
