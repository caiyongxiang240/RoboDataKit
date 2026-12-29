"""Render the observed camera views again and overlay the recorded, scored matches."""

from base64 import b64encode
import gzip
from io import BytesIO
import json
from pathlib import Path

from PIL import Image

from .reid_analysis import diagnostic
from .reid_runs import trace_path
from .reid_scene import Scene
from .reports import write_standalone


def _view(rgb):
    buf = BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return "data:image/png;base64," + b64encode(buf.getvalue()).decode("ascii")


def _frames(run, views, keys):
    scene = Scene(run["case"], run["future"])
    records = []
    for f in run["frames"]:
        image = f["image"]
        if image not in keys:
            keys[image] = str(len(keys))
            rgb, _, _ = scene.render(f["pose"], f["t"])
            views[keys[image]] = _view(rgb)
        fields = ("action", "turn", "chosen", "state", "unmatched", "reason", "intent", "visible")
        records.append(
            dict(
                {k: f[k] for k in fields},
                candidates=[dict(c, actor=a) for c, a in zip(f["candidates"], f["labels"])],
                image=keys[image],
                heading=f["pose"][2],
                call=f["proposal"] is not None,
                diagnostic=diagnostic(f),
            )
        )
    return records


def render(folder, rows, report, destination):
    """Use the first session for all illustrations, including the two hidden assignments."""
    examples = [
        ("crossing", "similar", "return", 1),
        ("edge", "equal", "return", 1),
        ("intercept", "distinct", "return", 1),
        ("crossing", "equal", "departure", 1),
        ("symmetric", "equal", "return", 1),
        ("symmetric", "equal", "return", -1),
        ("decoy", "equal", "departure", 1),
    ]
    clips, views, keys = [], {}, {}
    for geometry, appearance, future, assignment in examples:
        selected = [
            r
            for r in rows
            if r["case"]["session"] == rows[0]["case"]["session"]
            and r["case"]["geometry"] == geometry
            and r["case"]["appearance"] == appearance
            and r["case"].get("offset_m", 0.14) == 0.14
            and r["case"]["assignment"] == assignment
            and r["future"] == future
            and r["policy"] == "History"
            and r["threshold"] == report["threshold"]
        ]
        clip = dict(selected[0]["case"], future=future, policy="History", runs={})
        for r in selected:
            run = json.loads(gzip.decompress(trace_path(folder, r["index"]).read_bytes()))
            clip["runs"][r["arm"]] = dict(
                frames=_frames(run, views, keys),
                outcome=r["outcome"],
                clean=r["clean"],
                wrong_s=r["wrong_intervals"] / report["fps"],
            )
        clips.append(clip)
    payload = dict(report, clips=clips, views=views)
    write_standalone(payload, Path(__file__).parent, None, destination, "reid.html", "___REID_JSON___")
