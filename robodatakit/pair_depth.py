"""Decompose the historical walking diagnostic into four independently controlled factors."""

from __future__ import annotations

from copy import deepcopy

from .batch_store import SHA, digest
from .bench_engine import execute
from .bench_events import analyze
from .bench_overlap import Index
from .bench_plan import CONTRACT, revision
from .scenario import SENSOR_HZ


def jobs(policy):
    """Vary range bias, depth sampling, color transport and inference in bit order."""
    return [
        dict(
            id=f"depth-{mask}",
            mask=mask,
            split="development",
            session="legacy-walking",
            contract=CONTRACT,
            simulator=revision(),
            controller="fixed",
            arm=policy["mode"],
            policy=deepcopy(policy),
            world=dict(kind="single", scene=dict(case="approach_close", distance=3.05, duration=15)),
            sensor=dict(depth_bias_m=0.12 if mask & 1 else 0.0),
            timing=dict(
                depth_hz=5 if mask & 2 else SENSOR_HZ,
                rgb_delay_ms=60 if mask & 4 else 0,
                inference_ms=120 if mask & 8 else 0,
            ),
        )
        for mask in range(16)
    ]


def trials(policy):
    """Recompute camera observations from the actual pose in each condition."""
    for job in jobs(policy):
        yield execute(job)


def _panel(runs):
    """Accept a complete panel from a single simulator revision, in any order."""
    by_mask = {}
    for run in runs:
        mask = run["job"]["mask"]
        if type(mask) is not int or not 0 <= mask < 16 or mask in by_mask:
            raise ValueError("expected one run for each depth mask from 0 through 15")
        by_mask[mask] = run
    if len(by_mask) != 16:
        raise ValueError("incomplete depth panel")
    clean = by_mask[0]["job"]
    simulator = clean["simulator"]
    if not isinstance(simulator, str) or not SHA.fullmatch(simulator):
        raise ValueError("invalid depth simulator revision")
    for job in jobs(clean["policy"]):
        run = by_mask[job["mask"]]
        if run["key"] != digest(dict(job, simulator=simulator)):
            raise ValueError("depth job differs from the common path, policy or assigned factors")
        yield run


def summarize(runs):
    """Compare each trace with the clean trace through their last common observation."""
    panel = list(_panel(runs))
    clean = panel[0]["frames"]
    rows = []
    for run in panel:
        job = run["job"]
        score, _ = analyze(run)
        Index().add_run(run, "depth")
        frames = run["frames"]

        def first(key):
            return next((i for i, (a, b) in enumerate(zip(clean, frames)) if key(a) != key(b)), None)

        rows.append(
            dict(
                mask=job["mask"],
                bias_m=job["sensor"]["depth_bias_m"],
                **job["timing"],
                outcome=score["outcome"],
                min_gap_m=round(score["min_gap_m"], 6),
                frames=len(frames),
                common_frames=min(len(clean), len(frames)),
                first_public_frame=first(lambda f: (f["view_sha256"], f["state"])),
                first_proposal_frame=first(lambda f: f["proposal"]),
                first_action_frame=first(lambda f: f["action"]),
                first_pose_frame=first(lambda f: tuple(f["pose"])),
            )
        )
    return rows
