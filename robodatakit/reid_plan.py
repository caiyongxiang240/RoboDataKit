"""Balance starting side and appearance independently of the concealed outcome."""

from __future__ import annotations

from itertools import product
from pathlib import Path

from . import active_engine, active_memory, active_plan, active_policy, pair_plan
from .batch_store import digest
from .bench_plan import _fields
from .pair_world import HIDE_FRAME
from .reid_scene import APPEARANCES, CLEAR_FRAME, GEOMETRIES, OFFSETS

FORMAT = "robodatakit.reid/1"
ACTIVE = "88d69e9fd3733dc8eb4f6fa0a325d00056407f7690dfe41ec1c4bf2b409a9633"
POLICIES = ("History", "Active")
METHODS = {
    "Nearest": "nearest",
    "Motion": "motion",
    "Appearance": "appearance",
    "Fused": "fused",
    "Abstain": "abstain",
    "Policy search": "abstain",
    "Observe": "abstain",
    "Motion decay": "decay",
    "No depth": "no_depth",
    "No motion": "no_motion",
    "No appearance": "no_appearance",
    "One frame": "abstain",
    "Never": "never",
}
HIDE, CLEAR = HIDE_FRAME, CLEAR_FRAME


def load(path):
    path = Path(path)
    design = pair_plan.read(path)
    if not isinstance(design, dict):
        raise ValueError("expected an identity study design")
    active = active_plan.load(active_plan._local(path, design.get("active")))
    plan = dict(design=design, active=active)
    validate(plan)
    return plan


def _fraction(value):
    return type(value) in (int, float) and 0 < value < 1


def validate(plan):
    _fields(plan, ("design", "active"))
    cfg, active = plan["design"], plan["active"]
    _fields(
        cfg,
        (
            "format",
            "active",
            "seed",
            "checkpoint",
            "threshold",
            "thresholds",
            "confirmations",
            "coverage_floor",
            "sessions",
        ),
    )
    if cfg["format"] != FORMAT or digest(active) != ACTIVE:
        raise ValueError("expected the released v3.4 panel and checkpoints")
    pair_plan._integer(cfg["seed"], 0, 2**32 - 1)
    pair_plan._integer(cfg["checkpoint"], 28, 30)
    pair_plan._integer(cfg["confirmations"], 2, 10)
    levels = cfg["thresholds"]
    if (
        not isinstance(levels, list)
        or not 2 <= len(levels) <= 10
        or not all(_fraction(x) for x in levels)
        or levels != sorted(set(levels))
        or not _fraction(cfg["threshold"])
        or cfg["threshold"] not in levels
        or not _fraction(cfg["coverage_floor"])
    ):
        raise ValueError("choose a coverage floor and ordered thresholds including the primary value")
    sessions = cfg["sessions"]
    if not isinstance(sessions, list) or len(sessions) != 4:
        raise ValueError("expected four new validation sessions")
    for row in sessions:
        _fields(row, ("session", "distance", "turn"))
        if type(row["turn"]) is not int or row["turn"] not in (-1, 1):
            raise ValueError("expected a signed default turn")
    if sum(row["turn"] for row in sessions):
        raise ValueError("balance both directions of the default turn")
    sources = active["search"]["design"]["sources"]
    pair_plan._validate_sources(
        sources
        + [
            dict(session=r["session"], family="pause", distance=r["distance"])
            for r in active["config"]["sessions"] + sessions
        ]
    )

    if any(r["distance"] - max(OFFSETS) <= 2.95 for r in sessions):
        raise ValueError("the stress panel needs both people behind the screen")


def _primary(plan):
    """Each block changes only one hidden outcome. The last block swaps the two identities."""
    validate(plan)
    cfg = plan["design"]
    cells = list(product((-1, 1), ("blue", "orange")))
    for geometry in GEOMETRIES:
        # Shuffle the entire factorial block. Keep the same views for every clothing intervention.
        order = sorted(cells, key=lambda c: digest([cfg["seed"], geometry, c]))
        for session, (side, shirt) in zip(cfg["sessions"], order):
            twin = geometry == "symmetric"
            for appearance in ("equal",) if twin else APPEARANCES:
                case = dict(
                    session,
                    side=side,
                    shirt=shirt,
                    geometry=geometry,
                    appearance=appearance,
                    clear_frame=CLEAR,
                    assignment=1,
                )
                second = (dict(case, assignment=-1), "return") if twin else (case, "departure")
                yield (case, "return"), second


def pairs(plan):
    """Keep the depth stress experiment separate from the initial four geometries."""
    primary = list(_primary(plan))
    yield from primary
    for (case, _), _ in primary:
        if case["geometry"] == "intercept":
            for offset in OFFSETS:
                stress = dict(case, geometry="decoy", offset_m=offset)
                yield (stress, "return"), (stress, "departure")


def settings(design):
    """Use one threshold for every ablation. Sweep only the active observation treatment."""
    for policy in POLICIES:
        for arm, method in METHODS.items():
            levels = design["thresholds"] if arm == "Observe" else [design["threshold"]]
            for threshold in levels:
                yield dict(
                    policy=policy,
                    arm=arm,
                    method=method,
                    threshold=threshold,
                    confirmations=1 if arm == "One frame" else design["confirmations"],
                    observe=arm
                    in (
                        "Observe",
                        "Motion decay",
                        "One frame",
                        "No depth",
                        "No motion",
                        "No appearance",
                    ),
                )


def freeze(plan):
    """Rebuild the v3.4 motion prior from the original 24 development histories only."""
    validate(plan)
    development, _ = active_plan.panels(plan["active"])
    models = plan["active"]["benchmark"]["policies"]

    def histories():
        for case, seed in development:
            for future in ("return", "departure"):
                spec, policy = active_policy.build("History", models, seed)
                run = active_engine.simulate(case, future, spec, policy)
                yield dict(
                    active_engine.inputs(run),
                    session=case["session"],
                    split=case["split"],
                    future=future,
                )

    return dict(
        protocol=digest(plan),
        model=active_memory.fit(histories()),
        checkpoint=plan["design"]["checkpoint"],
        timers=dict(revised=dict(wait_calls=0, scan_calls=1, pause_calls=3)),
    )


def policies(plan, frozen):
    for name in POLICIES:
        yield (
            name,
            active_policy.build(
                name,
                plan["active"]["benchmark"]["policies"],
                frozen["checkpoint"],
                model=frozen["model"],
                timers=frozen["timers"],
            )[1],
        )
