"""Freeze panel assignments, checkpoint identities and proposal budgets before search."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from . import pair_plan
from .batch_store import SHA, digest
from .bench_plan import _fields, load_plan, revision
from .bench_probe import PLAN
from .mining_runs import publish, write
from .pair_plan import read, separate

FORMAT = "robodatakit.search/1"
# Frame, delay, initial side, shirt and search turn. Both futures share all five.
BLOCKS = (
    (66, 0, 1, "blue", -1),
    (96, 60, -1, "orange", -1),
    (96, 0, 1, "orange", 1),
    (66, 60, -1, "blue", 1),
)
TRAINING_SEEDS = (28, 29, 30)


def validate(config):
    _fields(config, ("format", "design", "seeds", "slots"))
    seeds = config["seeds"]
    if config["format"] != FORMAT or type(config["slots"]) is not int or not 1 <= config["slots"] <= 12:
        raise ValueError("expected a search protocol with 1 to 12 slots")
    if (
        not isinstance(seeds, list)
        or not 1 <= len(seeds) <= 16
        or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("provide distinct unsigned 32-bit proposal seeds")
    design = config["design"]
    pair_plan.validate(design)
    families = [s["family"] for s in sorted(design["sources"], key=lambda x: x["session"])]
    if (
        families.count("linear") != 2
        or families.count("smooth") != 2
        or "pause" not in families
        or design["clear_frames"] != [66, 96]
        or design["delays_ms"] != [0, 60]
        or design["omit"]
    ):
        raise ValueError(
            "expected the complete timing grid and two linear and two smooth sessions plus validation"
        )


def panel(cases, split):
    """Balance clearance and delay in four development sessions. Cross both in later panels."""
    groups = {}
    for case in cases:
        if case["split"] == split:
            key = (case["family"], case["session"])
            cell = tuple(case[k] for k in pair_plan.AXES)
            entries = groups.setdefault(key, {})
            if cell in entries:
                raise ValueError("duplicate panel cell")
            entries[cell] = case
    if (
        split not in ("development", "validation", "test")
        or not groups
        or (split == "development" and len(groups) != 4)
    ):
        raise ValueError("unexpected search partition")
    selected = []
    for i, key in enumerate(sorted(groups)):
        for block in [BLOCKS[i]] if split == "development" else BLOCKS:
            if block not in groups[key]:
                raise ValueError("incomplete search panel")
            selected.extend((groups[key][block], seed) for seed in TRAINING_SEEDS)
    return selected


def protocol(config):
    from .search_proposals import INSTRUCTIONS, domain, grid

    validate(config)
    return digest(
        dict(
            config=config,
            benchmark=PLAN,
            blocks=BLOCKS,
            seeds=TRAINING_SEEDS,
            domain=domain(),
            grid=grid(),
            instructions=INSTRUCTIONS,
            objective="paired-clean-arrivals/1",
            sweep_rad=0.05,
            deadline_s=6,
        )
    )


def runtime():
    """Changing the simulator, scoring or proposal implementation requires a fresh ledger."""
    names = (
        "pair_plan",
        "pair_world",
        "pair_observe",
        "bench_events",
        "bench_score",
        "bench_probe",
        "bench_overlap",
        "search_plan",
        "search_policy",
        "search_proposals",
        "search_traces",
        "search_ledger",
        "search_runs",
    )
    return digest(
        dict(
            simulator=revision(),
            files={
                n: sha256(Path(__file__).with_name(n + ".py").read_bytes()).hexdigest() for n in names
            },
        )
    )


def prepare(path, benchmark, output, *, reserve=None):
    config = read(path)
    identity = protocol(config)
    catalog = load_plan(benchmark, all_seeds=True)
    if digest(catalog) != PLAN:
        raise ValueError("use the released three-seed mobile benchmark")
    for source in (path, benchmark):
        separate(source, output)
        if reserve is not None:
            separate(source, reserve)
    if reserve is not None:
        separate(output, reserve)
    with publish(output) as root:
        write(root / "design.json", config["design"])
        info = pair_plan.generate(root / "design.json", root / "pairs", reserve=reserve)
        commitment = info.get("commitment")
        record = dict(config=config, benchmark=catalog, protocol=identity, reservation=commitment)
        write(root / "plan.json", record)
    return dict(
        protocol=identity,
        commitment=pin(record),
        episodes_per_slot=24,
        slots=config["slots"],
        candidate_episodes=config["slots"] * 24 * (1 + 2 * len(config["seeds"])),
    )


def pin(record):
    return digest([record["protocol"], record["reservation"]]) if record["reservation"] else None


def check(record):
    _fields(record, ("config", "benchmark", "protocol", "reservation"))
    if protocol(record["config"]) != record["protocol"] or digest(record["benchmark"]) != PLAN:
        raise ValueError("changed search protocol or checkpoint catalog")
    if record["reservation"] is not None and (
        not isinstance(record["reservation"], str) or not SHA.fullmatch(record["reservation"])
    ):
        raise ValueError("invalid reservation digest")
    return record


def load(folder):
    folder = Path(folder)
    record = check(read(folder / "plan.json"))
    pairs = pair_plan.load(folder / "pairs")
    if (
        digest(pairs["design"]) != digest(record["config"]["design"])
        or read(folder / "design.json") != pairs["design"]
    ):
        raise ValueError("inconsistent search and paired designs")
    path = folder / "pairs/commitment.json"
    expected = dict(design=digest(pairs["design"]), commitment=record["reservation"])
    if (read(path) if path.exists() else None) != (expected if record["reservation"] else None):
        raise ValueError("inconsistent reservation")
    return record
