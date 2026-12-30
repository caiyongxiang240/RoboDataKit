"""Compare robot decisions in the browser and reconstruct sensor evidence along an archived path."""

from __future__ import annotations

import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import fidelity_camera as camera, fidelity_plan as plan
from .batch_store import digest
from .mining_runs import publish, write
from .pair_plan import read
from .reid_analysis import diagnostic
from .reid_plan import HIDE, CLEAR
from .reid_report import _view
from .reid_runs import trace_path
from .reports import write_standalone
from .scenario import SENSOR_HZ


def _load(path):
    with gzip.open(path, "rt", encoding="utf-8") as file:
        return json.load(file)


def _verified(run, models, sensor=None):
    """Require both image and feature identity under the original sensor."""
    same = sensor is None or sensor == run["setting"]["sensor"]
    for i, packet in enumerate(camera.render(run, models, sensor=sensor)):
        frame = run["frames"][i]
        if same and (packet["image"] != frame["image"] or packet["sensor"] != frame["sensor"]):
            raise ValueError(f"recorded sensor readings differ at frame {i}")
        yield packet


def export(folder, episode, output, *, sensor=None):
    """Export color and ideal radial images alongside post-calibration measurements."""
    root = Path(folder)
    if type(episode) is not int or episode < 0 or root.is_symlink():
        raise ValueError("expected a local study and a nonnegative episode index")
    receipt = read(root / "receipt.json")
    path = trace_path(root, episode)
    for p in (root / "plan.json", path):
        if (
            p.parent.is_symlink()
            or p.is_symlink()
            or not p.is_file()
            or receipt["files"].get(p.relative_to(root).as_posix()) != sha256(p.read_bytes()).hexdigest()
        ):
            raise ValueError("study plan or requested trajectory is missing or changed")
    experiment = read(root / "plan.json")
    plan.validate(experiment)
    run = _load(path)
    models = plan.models(experiment)
    original = run["setting"]["sensor"]
    source = original if sensor is None else sensor
    header = dict(
        format="robodatakit.sensor-frames/1",
        episode=episode,
        source=original,
        sensor=source,
        seed=run["setting"]["seed"],
        calibration=digest(models),
        fps=SENSOR_HZ,
        case=run["case"],
        future=run["future"],
        frames=len(run["frames"]),
        verified=original == source,
    )
    with publish(output) as destination:
        color, ranges, rows = [], [], []
        for packet in _verified(run, models, sensor):
            color.append(packet.pop("rgb"))
            ranges.append(packet.pop("depth_mm"))
            packet["detections"] = [dict(d, feature=d["feature"].tolist()) for d in packet["detections"]]
            rows.append(packet)
        np.savez_compressed(destination / "images.npz", rgb=np.stack(color), range_mm=np.stack(ranges))
        write(destination / "measurements.json", dict(header, exposures=rows))
    return header


def _clip(root, row, models, views):
    run = _load(trace_path(root, row["index"]))
    frames = []
    for f, packet in zip(run["frames"], _verified(run, models)):
        key = f["image"]
        if key not in views:
            views[key] = _view(packet["rgb"])
        chosen = ("pose", "chosen", "action", "state", "reason", "intent", "unmatched")
        fields = ("roll", "pitch", "missed", "extra", "depth_error_mm")
        candidates = [dict(c, actor=label) for c, label in zip(f["candidates"], f["labels"])]
        frames.append(
            dict(
                {k: f[k] for k in chosen},
                **{k: f["sensor"][k] for k in fields},
                image=key,
                candidates=candidates,
                invalid=f["sensor"]["invalid"],
                call=f["proposal"] is not None,
                diagnostic=diagnostic(f),
                turn=(f["turn"] or row["case"]["turn"]) if f["action"] == "wander" else 0,
            )
        )
    return dict(frames=frames, outcome=run["outcome"], clean=row["clean"], index=row["index"])


def _examples(rows):
    """Use stable experimental coordinates, independent of display order and worker count."""
    examples = [
        ("foyer-a", "edge", "equal", "return", 1, "Observe"),
        ("foyer-a", "crossing", "similar", "return", 1, "Observe"),
        ("quay-a", "brake", "similar", "return", 1, "Observe"),
        ("quay-a", "swerve", "equal", "return", 1, "No motion"),
        ("quay-a", "swerve", "equal", "departure", 1, "Motion decay"),
        ("foyer-a", "symmetric", "equal", "return", 1, "Observe"),
        ("foyer-a", "symmetric", "equal", "return", -1, "Observe"),
    ]
    sessions = list(dict.fromkeys(r["case"]["session"] for r in rows if r["panel"] == plan.PANELS[1]))
    for session, path, shirt, future, assignment, arm in examples:
        selected = {
            r["sensor"]: r
            for r in rows
            if r["case"]["session"] == (sessions[0] if session == "quay-a" else session)
            and r["case"]["geometry"] == path
            and r["case"]["appearance"] == shirt
            and r["case"]["assignment"] == assignment
            and r["future"] == future
            and r["arm"] == arm
            and r["sensor"] in ("Rigid", "Combined")
            and r["repeat"] == 0
        }
        yield selected


def render(root, experiment, rows, panels, destination):
    views, clips = {}, []
    models = plan.models(experiment)
    for selected in _examples(rows):
        row = selected["Combined"]
        runs = {k: _clip(root, r, models, views) for k, r in selected.items()}
        clips.append(
            dict(case=row["case"], future=row["future"], seed=row["seed"], arm=row["arm"], runs=runs)
        )
    sections = []
    for key, name, source in (
        ("motion", "Body motion", "JEPLO · EIL Mix"),
        ("detector", "Detection", "MOT15 · TUD-Stadtmitte"),
        ("depth", "Depth", "TUM RGB-D · Freiburg 3, held-out interval"),
    ):
        sections.append(
            dict(name=name, source=source, rows=experiment["profiles"][key]["evaluation"]["rows"])
        )
    payload = dict(
        fps=SENSOR_HZ,
        hide=HIDE,
        clear=CLEAR,
        views=views,
        clips=clips,
        sections=sections,
        panels=panels,
        episodes=len(rows),
    )
    write_standalone(
        payload, Path(__file__).parent, None, destination, "fidelity.html", "___FIDELITY_JSON___"
    )
