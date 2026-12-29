"""Reanalyze the frozen development pilot without replaying it as a test cohort."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from .batch_store import SHA, digest
from .bench_engine import unpack
from .bench_probe import CONDITIONS, PLAN, record
from .bench_score import evaluate
from .mining_runs import read
from .pair_observe import EarlyDifference, compare

# SHA-256 of the original 360 portable records. Runtime-specific trace keys can change.
RECORDS = "eb079d5b0925439bef55627bf891ec7544512fc6a00352d293f1db6e271d938e"


def _trace(root, episode, row, models):
    key = episode["key"]
    if not isinstance(key, str) or not SHA.fullmatch(key):
        raise ValueError("invalid pilot trace key")
    raw = (root / "traces" / "probe" / (key + ".json.gz")).read_bytes()
    if sha256(raw).hexdigest() != episode["trace_sha256"]:
        raise ValueError("pilot trace checksum mismatch")
    run = unpack(raw, key)
    job = run["job"]
    arm = "candidate" if row["arm"] == "Corrected" else "baseline"
    schedule = "extended" if row["condition"] == "return" else "departure"
    session = f"probe-{row['distance']}"
    if (
        episode["plan"] != PLAN
        or episode["split"] != "development"
        or job["split"] != "development"
        or job["session"] != session
        or episode["session"] != session
        or job["world"]["schedule"] != schedule
        or episode["arm"] != row["arm"]
        or episode["seed"] != row["seed"]
        or job["policy"] != models[arm, row["seed"]]
        or record(run, evaluate(run)) != row
    ):
        raise ValueError("pilot trace does not match the recorded development role")
    return run


def _group(runs):
    """Compare matched futures, then vary only the screen for the same departure."""
    observations = []
    for seconds, clear, call in ((4.4, 66, 75), (6.4, 96, 105)):
        row = compare(runs["return", seconds], runs["departure", seconds], clear)
        if row["private_frame"] != 30 or (
            not row["censored"] and (row["public_frame"], row["decision_frame"]) != (clear, call)
        ):
            raise ValueError("unexpected first difference in the development pilot")
        observations.append(row)
    try:
        compare(runs["departure", 4.4], runs["departure", 2.8], 66)
    except EarlyDifference as cue:
        if (cue.field, cue.frame, cue.earliest) != ("image", 42, 66):
            raise
    else:
        raise ValueError("the shorter screen escaped the early cue check")
    return observations


def pilot(directory):
    """Read a verified v3.1 audit. Keep at most one five-episode block in memory."""
    root = Path(directory)
    rows = read(root / "probes.json")
    if digest(rows) != RECORDS:
        raise ValueError("expected the original 360 development records")
    plan = read(root / "sources.json")["reference"]["plan"]
    if digest(plan) != PLAN:
        raise ValueError("unexpected pilot checkpoint catalog")
    models = {(a, m["seed"]): m for a, p in plan["policies"].items() for m in p["models"]}
    episodes = [e for e in read(root / "episodes.json") if e["dataset"] == "probe"]
    if len(episodes) != len(rows) or len({e["key"] for e in episodes}) != len(rows):
        raise ValueError("missing or repeated pilot episode")

    observations = {66: [], 96: []}
    controls = 0
    # The pinned records place all five conditions for a distance, side, seed and arm together.
    runs = {}
    for entry, row in zip(episodes, rows):
        runs[row["condition"], row["clear_s"]] = _trace(root, entry, row, models)
        if len(runs) == len(CONDITIONS):
            for result in _group(runs):
                observations[result["clear_frame"]].append(result)
            controls += 1
            runs.clear()

    conditions = []
    for clear, pairs in observations.items():
        visible = [p for p in pairs if not p["censored"]]
        if len(visible) != {66: 72, 96: 57}[clear]:
            raise ValueError("unexpected observable pair count in the development pilot")
        conditions.append(
            dict(
                clear_frame=clear,
                pairs=len(pairs),
                observable=len(visible),
                censored=len(pairs) - len(visible),
                public_frame=visible[0]["public_frame"],
                decision_frame=visible[0]["decision_frame"],
            )
        )
    return dict(
        episodes=len(rows),
        records=RECORDS,
        matched_pairs=sum(len(p) for p in observations.values()),
        conditions=conditions,
        controls=controls,
        rejected=controls,
        cue_frame=42,
    )
