"""Embed selected observation streams in one self-contained, synchronized replay."""

from base64 import b64encode
from io import BytesIO
from pathlib import Path

from PIL import Image

from .bench_plan import ARMS
from .mining_scene import image
from .reports import write_standalone
from .scenario import SENSOR_HZ


def media(run, score):
    keys = (
        "pose",
        "target",
        "track",
        "correct",
        "actor",
        "proposal",
        "action",
        "gap_m",
        "range_m",
        "rgb_visible",
        "depth_valid",
        "age_ms",
        "status",
    )
    frames, images, lookup = [], {}, {}
    for i, row in enumerate(run["frames"]):
        key = row["view_sha256"]
        if key not in lookup:
            buf = BytesIO()
            Image.fromarray(image(run, i)).save(buf, format="PNG")
            lookup[key] = f"v{len(images)}"
            images[lookup[key]] = "data:image/png;base64," + b64encode(buf.getvalue()).decode("ascii")
        frames.append(dict(image=lookup[key], **{k: row[k] for k in keys}))
    return dict(frames=frames, images=images, score=score)


def payload(plan, pairs):
    return dict(
        name=plan["name"],
        hz=SENSOR_HZ,
        recovery_s=plan["recovery_s"],
        pairs=pairs,
        **{a: plan["policies"][a]["name"] for a in ARMS},
    )


def viewer(path, plan, pairs, overlap):
    write_standalone(
        dict(payload(plan, pairs), overlap=overlap),
        Path(__file__).parent,
        None,
        path,
        "bench.html",
        "___BENCH_JSON___",
    )
