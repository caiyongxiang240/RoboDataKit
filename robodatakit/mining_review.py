"""Bind development-only interventions to observable windows and explicit review decisions."""

from __future__ import annotations

from base64 import b64encode
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from .batch_store import digest
from .memory_cpu import _features
from .memory_replay import WINDOW
from .mining_scene import execute, failure, image
from .reports import write_standalone
from .scenario import ACTIONS, SENSOR_HZ
from .vla_scenario import APPROACH

FORMAT = "robodatakit.mining.review/1"


def _development(run):
    if run["job"]["split"] != "development" or not failure(run):
        raise ValueError("mine only failed development trajectories")


def locate(run, score):
    """Prefer the first search after a loss. Keep the last real proposal as a fallback."""
    _development(run)
    if not score["failed"]:
        raise ValueError("a successful control cannot enter review")
    frames = run["frames"]
    calls = [i for i, f in enumerate(frames) if f["proposal"] is not None]
    for i in calls:
        if frames[i]["actor"] == 2 and frames[i]["proposal"] == "approach":
            return i
    index = score["first_search"]
    if index is not None:
        if (
            type(index) is not int
            or index not in calls
            or frames[index]["proposal"] != "wander"
            or frames[index]["tracked"]
        ):
            raise ValueError("expected an untracked search at a real policy call")
        return index
    return next((i for i in calls if frames[i]["proposal"] != frames[i]["teacher"]), calls[-1])


def evidence(run, index):
    """Identify duplicate failures across training seeds by the complete observed path."""
    return digest(
        dict(
            session=run["job"]["session"],
            scene=run["scene"],
            frame=index,
            frames=[[f["view_sha256"], f["state"], f["proposal"], f["action"]] for f in run["frames"]],
        )
    )


def suggest(run, index):
    """Intervene once. Accept a simulated suggestion only after a clean physical recovery."""
    _development(run)
    proposal = run["frames"][index]["proposal"]
    if run["scene"] != "departure" and proposal != "wait":
        trial = execute(run["job"], override=(index, "wait"))
        if trial["outcome"] == "verified" and not any(
            f["actor"] == 2 and f["action"] == "approach" for f in trial["frames"]
        ):
            return "wait", "verified"
    return None, None


def event(run, index, sources, *, intervention=suggest):
    alternative, outcome = intervention(run, index)
    job = run["job"]
    row = dict(
        key=run["key"],
        sources=sources,
        scene=run["scene"],
        session=job["session"],
        seed=job["policy"]["seed"],
        controller=run["controller"],
        outcome=run["outcome"],
        frame=index,
        proposal=run["frames"][index]["proposal"],
        evidence=evidence(run, index),
        alternative=alternative,
        counterfactual=outcome,
    )
    return dict(id=digest(row), **row)


def example(run, index):
    """Form one policy input from the pre-decision prefix, including the decision frame."""
    _development(run)
    if (
        type(index) is not int
        or not 0 <= index < len(run["frames"])
        or run["frames"][index]["proposal"] is None
    ):
        raise ValueError("labels must refer to an actual policy call")
    start = max(0, index + 1 - WINDOW)
    frames = run["frames"][start : index + 1]
    views = np.stack([image(run, i) for i in range(start, index + 1)])
    states = np.array([f["state"] for f in frames], dtype=np.float32)
    times = np.array([f["t"] for f in frames])
    return _features(views, states, times, APPROACH, "history")


def simulation_review(batch):
    """A deterministic demonstration with its own provenance. Human labels are separate."""
    decisions = []
    for e in batch["events"]:
        label = e["alternative"]
        reason = (
            "One decision changed the outcome to a verified arrival."
            if label
            else "The single wait intervention supplied no verified correction."
        )
        decisions.append(
            dict(id=e["id"], decision="replace" if label else "exclude", label=label, reason=reason)
        )
    return dict(
        format=FORMAT,
        batch=batch["batch"],
        reviewer="Single-action simulation",
        origin="simulation",
        decisions=decisions,
    )


def _text(value, limit):
    return isinstance(value, str) and 0 < len(value.strip()) <= limit and len(value) <= limit


def validate(batch, review, *, simulated=False):
    """Reject missing decisions, stale evidence and ambiguous or unacknowledged changes."""
    if (
        not isinstance(review, dict)
        or set(review) != {"format", "batch", "reviewer", "origin", "decisions"}
        or review["format"] != FORMAT
        or review["batch"] != batch["batch"]
        or not _text(review["reviewer"], 80)
        or not isinstance(review["decisions"], list)
    ):
        raise ValueError("review must identify a reviewer and the exact evidence batch")
    if simulated:
        if review != simulation_review(batch):
            raise ValueError("simulation decisions must reproduce the interventions")
    elif review["origin"] != "human":
        raise ValueError("import a human review or explicitly request the simulation")
    expected = {e["id"]: e for e in batch["events"]}
    accepted = {}
    for row in review["decisions"]:
        if (
            not isinstance(row, dict)
            or set(row) != {"id", "decision", "label", "reason"}
            or not _text(row["reason"], 500)
        ):
            raise ValueError("each decision requires a label field and a reason")
        identity = row["id"]
        if not isinstance(identity, str) or identity not in expected:
            raise ValueError("duplicate or unknown decision")
        item = expected.pop(identity)
        choice, label = row["decision"], row["label"]
        if choice == "exclude" and label is None:
            continue
        if (
            choice not in ("keep", "replace")
            or label not in ACTIONS
            or (choice == "keep") != (label == item["proposal"])
        ):
            raise ValueError(
                "a replacement must change the activity and exclusion requires a null label"
            )
        accepted[identity] = label
    if expected or not accepted:
        raise ValueError("complete the batch and retain at least one training example")
    return accepted


def _preview(run):
    images = {}
    for i, f in enumerate(run["frames"]):
        key = f["view_sha256"]
        if key not in images:
            buf = BytesIO()
            Image.fromarray(image(run, i)).save(buf, format="PNG")
            images[key] = "data:image/png;base64," + b64encode(buf.getvalue()).decode("ascii")
        row = {k: f[k] for k in ("t", "action", "proposal", "tracked", "correct", "gap_m")}
        yield dict(image=images[key], **row)


def viewer(path, batch, traces, *, review=None, result=None):
    data = dict(
        hz=SENSOR_HZ,
        batch=batch["batch"],
        episodes=batch["episodes"],
        failures=batch["failures"],
        review=review,
        result=result,
        events=[dict(e, frames=list(_preview(traces[e["key"]]))) for e in batch["events"]],
    )
    write_standalone(data, Path(__file__).parent, None, path, "mining.html", "___MINING_JSON___")
