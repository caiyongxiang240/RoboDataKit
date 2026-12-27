"""Render two synchronized grasps. Identical gripper commands lead to different outcomes."""

import argparse
import json
from functools import cached_property
from math import cos, radians, sin
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from robodatakit.conversion_model import Camera, Dataset, Episode, validate
from robodatakit.convert_lerobot import write_lerobot


FPS, COUNT = 10, 40
WIDTH, HEIGHT = 480, 320
TASK = "Pick up the orange cube and hold it above the table."
PHASES = [(0, "approach"), (10, "close"), (16, "lift"), (26, "hold")]
SLIP = {"kind": "slip", "start": 29, "end": 34}


def _ease(t):
    t = min(1, max(0, t))
    return t * t * (3 - 2 * t)


def _pose(frame):
    """Horizontal displacement, rise above the grasp pose and jaw gap, in mm."""
    x = -100 * (1 - _ease(frame / 7))
    z = 88 * (1 - _ease((frame - 2) / 7)) + 100 * _ease((frame - 15) / 10)
    gap = 110 - 58 * _ease((frame - 9) / 6)
    return x, z, gap


def _height(episode, frame, z):
    if frame < 16:
        return 0
    if episode == 0 or frame < SLIP["start"]:
        return z
    # A scripted slide through the finger pads, then a fall onto the table.
    drop = (5, 12, 20, 30, 42, 100)
    return z - drop[min(frame, SLIP["end"]) - SLIP["start"]]


class View:
    """Orthographic projection shared by all parts, including shadows on the table."""

    def __init__(self, name):
        yaw, tilt, self.baseline = (12, 13, 270) if name == "side" else (-23, 51, 237)
        self.c, self.s = cos(radians(yaw)), sin(radians(yaw))
        self.ct, self.st = cos(radians(tilt)), sin(radians(tilt))

    def point(self, x, y, z):
        u = self.c * x - self.s * y
        v = self.st * (self.s * x + self.c * y) + self.ct * z
        return round(2 * (255 + 1.24 * u)), round(2 * (self.baseline - 1.24 * v))

    def plate(self, x, y, z, w, d):
        return [
            self.point(x + i * w / 2, y + j * d / 2, z) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ]

    def box(self, center, size, colors):
        x, y, z = center
        w, d, h = size
        a, b = [self.plate(x, y, z + sign * h / 2, w, d) for sign in (-1, 1)]
        i = 3 if self.s > 0 else 1
        draw = self.draw
        draw.polygon([a[i], a[(i + 1) % 4], b[(i + 1) % 4], b[i]], colors[1])
        draw.polygon([a[0], a[1], b[1], b[0]], colors[0])
        draw.polygon(b, colors[2])
        draw.line([b[0], b[1]], "#ffffff70", width=2)
        draw.line([a[0], b[0]], "#ffffff44", width=2)
        draw.line([a[0], a[1], b[1]], "#0b1e3528", width=2)

    @cached_property
    def bench(self):
        # Light from the upper left. Back wall, brushed worktop and mounting holes.
        v, u = np.mgrid[: 2 * HEIGHT, : 2 * WIDTH]
        shade = 20 - 43 * ((u / WIDTH - 0.45) ** 2 + (v / HEIGHT - 0.3) ** 2) / 4
        image = Image.fromarray((shade[:, :, None] + [186, 199, 209]).astype("uint8"))
        self.draw = draw = ImageDraw.Draw(image, "RGBA")
        self.box((0, 30, -32), (660, 350, 16), ("#405161", "#2d4050", "#697983"))
        self.box((0, 30, -12), (660, 350, 24), ("#92a6b1", "#7c929d", "#f0f4f5"))
        for x in range(-250, 251, 50):
            for y in range(-100, 151, 50):
                if abs(x) <= 50 and abs(y) <= 50:
                    continue
                a, b = self.point(x, y, 0)
                r = round(7 * self.st)
                draw.ellipse((a - 7, b - r, a + 7, b + r + 2), "#ffffff")
                draw.ellipse((a - 7, b - r, a + 7, b + r), "#bbcad2")
                draw.ellipse((a - 4, b - r // 2, a + 4, b + r // 2), "#647987")
        for i, j in ((-1, -1), (-1, 1), (1, 1), (1, -1)):
            corners = [(i * x, j * y, 0) for x, y in ((42, 26), (42, 42), (26, 42))]
            draw.line([self.point(*pt) for pt in corners], "#419595", width=5)
        return image

    def render(self, episode, frame):
        x, z, gap = _pose(frame)
        height = _height(episode, frame, z)
        image = self.bench.copy()
        mask = Image.new("L", image.size)
        shadows = ImageDraw.Draw(mask)
        for i in (-1, 1):
            shadows.polygon(self.plate(x + i * (gap / 2 + 9) + 0.22 * z, 14 + 0.1 * z, 0, 25, 66), 65)
        shadows.polygon(self.plate(0.22 * height, 0.1 * height, 0, 58, 58), 130)
        image.paste(
            "#253e54", (0, 0, *image.size), mask.filter(ImageFilter.GaussianBlur(5 + height / 7))
        )
        self.draw = draw = ImageDraw.Draw(image, "RGBA")
        alloy = ("#b5c8d1", "#819bab", "#e1ebf0")
        dark = ("#283f52", "#162d40", "#4a6374")
        rubber = ("#172632", "#0e1b28", "#293b48")
        teal = ("#04948e", "#016861", "#35c3b5")
        # Wrist, housing and linear slide sit behind the cube.
        for i in (-1, 1):
            jaw = x + i * (gap / 2 + 11)
            self.box((jaw, 40, z + 43), (24, 44, 8), teal)
            self.box((jaw, 32, z + 32), (16, 32, 17), dark)
        self.box((x, 44, z + 50), (152, 44, 8), dark)
        self.box((x, 44, z + 71), (166, 54, 34), alloy)
        self.box((x, 44, z + 90), (74, 60, 4), teal)
        self.box((x, 44, z + 96), (74, 60, 8), dark)
        self.box((x, 44, z + 205), (48, 46, 210), alloy)
        self.box((x, 20, z + 205), (12, 3, 210), dark)
        self.box((x, 16, z + 71), (70, 3, 16), dark)
        self.box((x, 14, z + 71), (46, 2, 5), teal)
        for i in (-1, 1):
            for h in (62, 80):
                a, b = self.point(x + i * 73, 16, z + h)
                draw.ellipse((a - 6, b - 6, a + 6, b + 6), "#e5eff5")
                draw.ellipse((a - 6, b - 7, a + 6, b + 5), "#41586d")
        # Paint the far finger first so the two views have opposite occlusion.
        near = -1 if self.s > 0 else 1
        for i in (-near, 0, near):
            if i == 0:
                self.box((0, 0, height + 26), (52, 52, 52), ("#ff751e", "#ce4611", "#ffb34d"))
                continue
            jaw = x + i * (gap / 2 + 11)
            self.box((jaw, 0, z + 14), (16, 40, 20), dark)
            self.box((jaw, -1, z + 32), (16, 38, 17), dark)
            self.box((jaw - i * 9, 0, z + 22), (4, 41, 34), rubber)
            self.box((jaw, -21, z + 32), (9, 2, 6), teal)
        return np.asarray(image.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS))


def _episode(episode):
    frames = np.arange(COUNT, dtype=np.int64)
    times = frames / FPS
    poses = np.array([_pose(i) for i in range(COUNT + 1)], dtype=np.float32)

    def camera(name):
        def images():
            view = View(name)
            for frame, t in enumerate(times):
                yield t, view.render(episode, frame)

        return Camera((HEIGHT, WIDTH, 3), images)

    return Episode(
        source_episode=episode,
        source_frame=frames,
        time=times,
        state_time=times,
        state=poses[:-1],
        action=poses[1:],
        task_index=np.zeros_like(frames),
        cameras={f"observation.images.{name}": camera(name) for name in ("side", "up")},
    )


def make_annotation_demo(root):
    """Create a LeRobot source and keep scripted reference labels outside that source."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    axes = {"names": ["x_mm", "z_mm", "gap_mm"], "units": ["mm"] * 3}
    meta = dict(
        fps=FPS,
        robot_type="robodatakit_annotation_demo",
        tasks=[TASK],
        splits={"train": "0:2"},
        state=axes,
        action=axes,
        control_mode="position",
        calibration={},
    )
    data = Dataset(meta, [_episode(0), _episode(1)])
    validate(data)
    write_lerobot(root / "robot", data)
    episodes = [
        dict(
            episode=i,
            task=TASK,
            outcome="failure" if i else "success",
            phases=[dict(start=start, phase=name) for start, name in PHASES],
            anomalies=[SLIP] if i else [],
        )
        for i in range(2)
    ]
    reference = {"source": "scripted_kinematics", "episodes": episodes}
    (root / "reference.json").write_text(json.dumps(reference, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="new directory for robot/ and reference.json")
    args = parser.parse_args()
    try:
        make_annotation_demo(args.root)
    except (OSError, ValueError, ImportError) as exc:
        parser.error(str(exc))
