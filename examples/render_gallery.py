"""Render the README task gallery from two examples and a visual policy report."""

import argparse
import json
from math import cos, sin
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from examples.make_annotation_demo import COUNT, PHASES, SLIP, View
from robodatakit.grasp import GraspEnv, HORIZON
from robodatakit.scenario import Scenario, run_scenario

MINT = "#58ebcd"
GOLD = "#ffbf59"
NAVY = "#0e2132"


def _panel(scene, label, value, progress, color=MINT):
    panel = Image.new("RGB", (480, 384), NAVY)
    panel.paste(scene)
    draw = ImageDraw.Draw(panel)
    font = ImageFont.load_default(size=26)
    draw.text((20, 350), label, anchor="lm", fill=color, font=font)
    draw.text((460, 350), value, anchor="rm", fill="white", font=font)
    draw.rectangle((0, 379, round(479 * progress), 383), fill=color)
    return panel


def review():
    """Render episode 1 with its scripted slip interval and original frame numbers."""
    view = View("side")
    for i in range(COUNT):
        label = next(name for start, name in reversed(PHASES) if i >= start).capitalize()
        if i >= SLIP["start"]:
            label = "Slipping" if i < SLIP["end"] else "Dropped"
        yield _panel(
            Image.fromarray(view.render(1, i)),
            label,
            f"Frame {i:02d}",
            i / (COUNT - 1),
            GOLD if i >= SLIP["start"] else MINT,
        )


def grasp(report):
    """Replay the first standard two-camera ACT trial and check against its recorded physics."""
    run = report["runs"][2]
    config = run["config"]
    if (config["model"], config["views"], config["fusion"]) != ("act", [0, 1], "concat"):
        raise ValueError("Expected the third case from examples/vision_grasp.json")
    trial = run["rollout"]["in_domain"]["example"]
    if any(len(trial[key]) != HORIZON for key in ("actions", "heights", "bilateral")):
        raise ValueError("Incomplete grasp trajectory")
    with GraspEnv(size=512) as env:
        env.reset(trial["seed"])
        for i, command in enumerate(trial["actions"]):
            _, info = env.step(command)
            same_lift = np.isclose(info["height"], trial["heights"][i], rtol=0, atol=1e-5)
            if not same_lift or info["bilateral"] != trial["bilateral"][i]:
                raise ValueError(f"Replay diverged at step {i + 1}")
            if i == HORIZON - 1 and info["success"] != trial["success"]:
                raise ValueError("Replay changed the grasp outcome")
            image = Image.fromarray(env.observe()[1]).crop((0, 0, 480, 320))
            label = ("No contact", "One finger", "Both fingers")[sum(info["contacts"])]
            yield _panel(image, label, f"Lift {100 * info['height']:.1f} cm", (i + 1) / HORIZON)


def _field_of_view(draw, camera, lens):
    """Approximate the horizontal field of view with rays through the image edges."""
    axes = np.array(camera["axes"])
    cx, cy, _ = camera["center"]
    origin = np.array([60 + 110 * cx, 270 - 110 * cy])
    cone = [tuple(2 * origin)]
    for pixel in (0, 2 * lens["cx"]):
        ray = axes[:2, 0] + axes[:2, 1] * (lens["cx"] - pixel) / lens["fx"]
        cone.append(tuple(2 * (origin + ray * [600, -600])))
    draw.polygon(cone, fill="#52ebcf30", outline="#52ebcf88", width=2)


def tracking():
    """Follow the fixed controller in Cross left. Positive world y points up."""
    trace = run_scenario(Scenario(case="approach_side", distance=3.2))
    rows = trace["frames"]
    # Keep track transitions and the final pose when sampling the 15 Hz sensor stream.
    route = []
    target = []
    for i, row in enumerate(rows):
        if i % 3 and i != len(rows) - 1 and row["track_id"] == rows[i - 1]["track_id"]:
            continue
        x, y, yaw = row["robot"]
        u, v, _ = row["person"]
        route.append((60 + x * 110, 270 - y * 110))
        target.append((60 + u * 110, 270 - v * 110))
        image = Image.new("RGB", (960, 640), "#152e43")
        draw = ImageDraw.Draw(image, "RGBA")
        for i in range(10):
            draw.line((10 + i * 110, 0, 10 + i * 110, 640), "#27465b", 2)
            draw.line((0, 100 + i * 110, 960, 100 + i * 110), "#27465b", 2)
        a, b = route[-1]
        _field_of_view(draw, row["camera"], trace["camera"])
        for path, color in [(target, GOLD), (route, MINT)]:
            points = [(2 * px, 2 * py) for px, py in path]
            if len(points) > 1:
                draw.line(points, color, 7)
        px, py = target[-1]
        draw.ellipse((2 * px - 24, 2 * py - 24, 2 * px + 24, 2 * py + 24), GOLD, "white", 3)
        arrow = [(2 * a + 52 * cos(yaw + d), 2 * b - 52 * sin(yaw + d)) for d in (0, 2.38, -2.38)]
        draw.polygon(arrow, MINT, "#072032", width=4)
        track = row["track_id"]
        if track is None:
            label = "Searching" if row["action"] == "wander" else "Track lost"
        else:
            label = "Tracking" if track == 1 else "Reacquired"
        yield _panel(
            image.resize((480, 320), Image.Resampling.LANCZOS),
            label,
            f"{row['time']:.2f} s",
            row["time"] / rows[-1]["time"],
            MINT if track is not None else GOLD,
        )


def save(path, frames, interval):
    images = [frame.quantize(128, dither=Image.Dither.NONE) for frame in frames]
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        loop=0,
        duration=[interval] * (len(images) - 1) + [900],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Visual policy report from examples/vision_grasp.json")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True)
    save(args.output / "grasp.gif", grasp(report), 160)
    save(args.output / "slip.gif", review(), 100)
    save(args.output / "tracking.gif", tracking(), 70)
