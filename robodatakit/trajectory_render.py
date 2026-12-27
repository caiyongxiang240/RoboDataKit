"""Isolate a gesture in paired first-person clips with a shared, fixed camera path."""

from __future__ import annotations

import json
from math import atan2, cos, pi, sin
from pathlib import Path

import numpy as np

from .scenario_sensor import Camera, camera_pose

_HEIGHT, _WIDTH = 240, 320
_CAMERA = Camera(fx=316, fy=316, cx=160, cy=120, k1=0, k2=0, offset=0, neck_height=1.05)
_HZ = 10
_TASKS = {
    "wave": "Approach when the person waves. Otherwise wait.",
    "survey": "Survey the room. Wait while a person in teal is visible.",
}


def _room(center, rays):
    """Intersect the back wall, a tiled floor and a foreground partition."""
    dx, dy, dz = rays.T
    wall = (5.6 - center[0]) / dx
    y = center[1] + wall * dy
    z = center[2] + wall * dz
    rgb = (0.89 + 0.035 * z[:, None]) * [209, 222, 231]
    rgb[(z > 1.15) & (z < 2.7) & ((y + 0.7) % 1.4 > 0.07)] = [232, 246, 251]
    rgb[z < 0.14] = [104, 127, 145]

    floor = center[2] / np.maximum(-dz, 1e-8)
    hit = floor < wall
    x = center[0] + floor * dx
    y = center[1] + floor * dy
    tile = (np.floor(x / 0.8) + np.floor(y / 0.8)) % 2
    shadow = np.exp(-((x - 3.2) ** 2 + y**2) / 0.16)
    rgb[hit] = (0.91 + 0.08 * tile[hit] - 0.27 * shadow[hit])[:, None] * [171, 189, 202]
    depth = np.minimum(wall, floor)

    panel = (2.05 - center[0]) / dx
    y = center[1] + panel * dy
    z = center[2] + panel * dz
    hit = (panel < depth) & (y > 0.035) & (y < 0.41) & (z < 1.03)
    rgb[hit] = [77, 98, 123]
    rgb[hit & (z > 0.98)] = [130, 152, 181]
    depth[hit] = panel[hit]
    return rgb, depth


def _actor(frame, wave):
    """Rotate two fixed-length arm segments in the plane facing the camera."""
    navy, teal, skin = (39, 57, 87), (21, 159, 162), (225, 160, 123)
    # Each ellipsoid has a center, three radii, a color, an angle about x and a part ID.
    yield (3.2, 0, 1.18), (0.15, 0.23, 0.38), teal, 0, 1
    yield (3.2, 0, 1.62), (0.135, 0.127, 0.16), skin, 0, 1
    yield (3.23, 0, 1.70), (0.15, 0.14, 0.105), navy, 0, 1
    for side in (-1, 1):
        yield (3.07, side * 0.048, 1.62), (0.012, 0.012, 0.018), navy, 0, 1
        yield (3.2, side * 0.105, 0.53), (0.105, 0.095, 0.51), navy, 0, 1
        yield (3.13, side * 0.105, 0.06), (0.16, 0.095, 0.065), navy, 0, 1
        lift = min(1, max(0, (frame - 3) / 4)) if wave and side == 1 else 0
        upper = side * 0.22 + lift * 0.80
        lower = lift * (pi + 0.51 * cos((frame - 7) * pi / 3))
        joint = np.array([3.2, side * 0.18, 1.40])
        for angle in (upper, lower):
            next_joint = joint + [0, 0.30 * sin(angle), -0.30 * cos(angle)]
            yield (joint + next_joint) / 2, (0.077, 0.073, 0.205), teal, angle, 1
            joint = next_joint
        if side == -1:
            yield joint, (0.06, 0.06, 0.087), skin, 0, 1
        else:
            yield joint, (0.08, 0.075, 0.095), (255, 110, 28), lower, 2


def _render(center, axes, frame, wave):
    """Use one nearest surface per pixel for color, optical-axis depth and labels."""
    c = _CAMERA
    v, u = np.indices((_HEIGHT, _WIDTH), dtype=float).reshape(2, -1) + 0.5
    local = np.column_stack((np.ones_like(u), (c.cx - u) / c.fx, (c.cy - v) / c.fy))
    rays = local @ axes.T
    rgb, depth = _room(center, rays)
    labels = np.zeros(depth.shape, dtype=np.uint8)
    for point, radii, color, angle, part in _actor(frame, wave):
        if part == 2:
            wrist = point
        # Bound the projected ellipsoid by a box around its enclosing sphere.
        x, y, z = (point - center) @ axes
        r = max(radii)
        scale = r / (x - r)
        cols = abs(u - c.cx + c.fx * y / x) <= c.fx * (1 + abs(y / x)) * scale
        rows = abs(v - c.cy + c.fy * z / x) <= c.fy * (1 + abs(z / x)) * scale
        ids = np.flatnonzero(cols & rows)

        # Transform a parameterized world ray into unit-sphere coordinates.
        a, b = cos(angle), sin(angle)
        transform = np.array([[1, 0, 0], [0, a, -b], [0, b, a]]) / radii
        origin = (center - point) @ transform
        direction = rays[ids] @ transform
        aa = np.sum(direction**2, axis=1)
        half_b = direction @ origin
        disc = half_b**2 - aa * (origin @ origin - 1)
        t = (-half_b - np.sqrt(np.maximum(disc, 0))) / aa
        hit = (disc >= 0) & (t > 0) & (t < depth[ids])
        pixels = ids[hit]
        normal = (origin + t[hit, None] * direction[hit]) @ transform.T
        light = normal @ [-0.65, 0.4, 0.64] / np.linalg.norm(normal, axis=1)
        rgb[pixels] = color * (0.58 + 0.42 * light.clip(0, 1))[:, None]
        depth[pixels] = t[hit]
        labels[pixels] = part
    shape = (_HEIGHT, _WIDTH)
    return (
        rgb.reshape(*shape, 3).astype(np.uint8),
        depth.reshape(shape).astype(np.float32),
        labels.reshape(shape),
        wrist,
    )


def _activity(history, task):
    """Inspect only the visible colors in the last five images through this decision."""
    if task == "survey":
        r, g, b = history[-1].astype(float).T
        jacket = (g > 3 * r) & (b > 3 * r)
        return "wait" if jacket.sum() > 100 else "wander"
    positions = []
    for image in history[-5:]:
        r, g, b = image.astype(float).T
        x, y = np.nonzero((r > 2 * g) & (g > 2 * b))
        if len(x) < 20 or y.mean() > 0.4 * _HEIGHT:
            return "wait"
        positions.append(x.mean())
    if len(positions) == 5:
        left, right = np.diff(positions[::2])
        if left * right < 0 and min(abs(left), abs(right)) > 0.025 * _WIDTH:
            return "approach"
    return "wait"


def _comparison(path, rgb, depth, labels):
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (4 * 330 + 22, 574), "#111e32")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=19)
    for col, title in enumerate(("Rest", "Wave", "Wave depth", "Visible actor and glove")):
        draw.text((16 + col * 330, 15), title, font=font, fill="#f2f8ff")
    near, far = np.array([254, 227, 121]), np.array([39, 74, 144])
    scale = np.linspace(near, far, 100).astype(np.uint8)
    image.paste(Image.fromarray(np.tile(scale, (12, 1, 1))), (852, 21))
    draw.text((811, 15), "2 m", font=font, fill="white")
    draw.text((960, 15), "6 m", font=font, fill="white")
    for row, i in enumerate((7, 10)):
        d = np.clip((depth[1, i] - 2) / 4, 0, 1)
        palette = np.array([[24, 42, 65], [80, 213, 205], [255, 159, 77]])
        heat = (1 - d[..., None]) * near + d[..., None] * far
        views = [rgb[0, i], rgb[1, i], heat, palette[labels[1, i]]]
        for col, view in enumerate(views):
            x, y = 16 + col * 330, 49 + row * 252
            image.paste(Image.fromarray(view.astype(np.uint8)), (x, y))
        draw.rectangle((16, y, 87, y + 28), fill="#1e3856")
        draw.text((25, y + 3), f"{i / _HZ:.1f} s", font=font, fill="white")
    image.save(path)


def gesture_probe(output):
    """Render the same path twice, vary one arm, then compare instruction responses."""
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    if root.is_symlink() or any(root.iterdir()):
        raise ValueError("expected an empty gesture output directory")
    ticks = np.arange(18)
    poses = [
        camera_pose(_CAMERA, (0, y, atan2(-y, 3.2)), (0,) * 5)
        for y in np.linspace(-0.28, 0.28, len(ticks))
    ]
    frames = [_render(*pose, i, wave) for wave in (False, True) for i, pose in enumerate(poses)]
    rgb, depth, labels, wrists = [
        np.stack(values).reshape(2, len(ticks), *values[0].shape) for values in zip(*frames)
    ]
    tasks = {}
    differences = {}
    for name, instruction in _TASKS.items():
        actions = [[_activity(clip[: i + 1], name) for i in ticks] for clip in rgb]
        tasks[name] = dict(instruction=instruction, actions=actions)
        differences[name] = np.flatnonzero(np.array(actions[0]) != actions[1]).tolist()
    changed = np.any(rgb[0] != rgb[1], axis=-1)
    summary = dict(
        clips=["rest", "wave"],
        frames_per_clip=len(ticks),
        hz=_HZ,
        changed_frames=np.flatnonzero(changed.any(axis=(1, 2))).tolist(),
        visible_glove_frames=(labels == 2).any(axis=(2, 3)).sum(axis=1).tolist(),
        differing_decisions=differences,
    )
    c = _CAMERA
    np.savez_compressed(
        root / "observations.npz",
        rgb=rgb,
        depth_m=depth,
        intrinsics=[c.fx, c.fy, c.cx, c.cy],
        capture=ticks,
        hz=_HZ,
    )
    centers, axes = zip(*poses)
    np.savez_compressed(
        root / "evaluator.npz",
        center_m=centers,
        axes=axes,
        wrist_m=wrists,
        actor=labels > 0,
        glove=labels == 2,
        visible_pixels=(labels > 0).sum(axis=(2, 3)),
    )
    for name, obj in (("tasks", tasks), ("summary", summary)):
        (root / f"{name}.json").write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    _comparison(root / "comparison.png", rgb, depth, labels)
    return summary
