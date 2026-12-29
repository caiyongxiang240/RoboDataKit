"""Reconstruct the released search panel and predeclare a separate paired comparison."""

from __future__ import annotations

from pathlib import Path

from . import pair_plan, search_plan
from .batch_store import digest
from .bench_plan import _fields, load_plan
from .bench_probe import PLAN
from .pair_plan import read
from .search_plan import TRAINING_SEEDS

FORMAT = "robodatakit.active/1"
SEARCH = "140d4e4f4a6844c891f41eb23fd0aa2c539d5a9ccb9248aee510d5981b22b958"
CONDITIONS = tuple((c, d) for c in ("fixed", "pursuit") for d in ("zero", "profile", "stress"))


def _local(path, value):
    if not isinstance(value, str) or Path(value).name != value or not value.endswith(".json"):
        raise ValueError("use a JSON file next to the study design")
    location = path.parent / value
    if location.is_symlink():
        raise ValueError("expected a local input file")
    return location


def load(path):
    path = Path(path)
    config = read(path)
    _fields(config, ("format", "search", "benchmark", "seed", "clear_frames", "sessions"))
    search = read(_local(path, config["search"]))
    catalog = load_plan(_local(path, config["benchmark"]), all_seeds=True)
    record = dict(config=config, search=search, benchmark=catalog)
    panels(record)
    return record


def panels(record):
    _fields(record, ("config", "search", "benchmark"))
    config, search = record["config"], record["search"]
    _fields(config, ("format", "search", "benchmark", "seed", "clear_frames", "sessions"))
    if (
        config["format"] != FORMAT
        or search_plan.protocol(search) != SEARCH
        or digest(record["benchmark"]) != PLAN
    ):
        raise ValueError("expected the original v3.3 search protocol and policy catalog")
    previous = search["design"]
    development = search_plan.panel(pair_plan.public(previous)["cases"], "development")
    sessions = config["sessions"]
    if (
        not isinstance(sessions, list)
        or len(sessions) != 4
        or not isinstance(config["clear_frames"], list)
    ):
        raise ValueError("provide four new validation sessions and screen times")
    sources = []
    for entry in sessions:
        _fields(entry, ("session", "distance", "delay_ms", "turn", "shirt"))
        if (
            type(entry["delay_ms"]) is not int
            or entry["delay_ms"] not in (0, 60)
            or type(entry["turn"]) is not int
            or entry["turn"] not in (-1, 1)
            or entry["shirt"] not in ("blue", "orange")
        ):
            raise ValueError("invalid validation condition")
        sources.append(dict(session=entry["session"], family="pause", distance=entry["distance"]))
    # Apply the same disjointness checks across the old and new sessions, including distances.
    pair_plan._validate_sources(previous["sources"] + sources)
    if (
        len({(r["delay_ms"], r["turn"]) for r in sessions}) != 4
        or sum(r["shirt"] == "blue" for r in sessions) != 2
    ):
        raise ValueError("balance the delay, default turn and shirt conditions")
    design = dict(previous, sources=sources, seed=config["seed"], clear_frames=config["clear_frames"])
    cases = pair_plan.public(design)["cases"]
    settings = {r["session"]: r for r in sessions}
    validation = []
    for case in cases:
        condition = settings[case["session"]]
        if all(case[k] == condition[k] for k in ("delay_ms", "turn", "shirt")):
            validation.extend((case, seed) for seed in TRAINING_SEEDS)
    return development, validation


def diagnostic(panel):
    """Keep both crossing directions at the longest obstruction and a single checkpoint."""
    last = max(c["clear_frame"] for c, _ in panel)
    return [(c, seed) for c, seed in panel if c["clear_frame"] == last and seed == 29]


def latency(delay, profile, arm):
    return {"zero": 0, "profile": profile[arm], "stress": 80}[delay]
