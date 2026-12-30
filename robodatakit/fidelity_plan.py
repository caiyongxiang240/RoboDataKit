"""Freeze the previous study before varying sensors and evaluating two new paths."""

from __future__ import annotations

from itertools import product
from math import isfinite
from pathlib import Path

from . import active_plan, active_policy, fidelity_depth, fidelity_detector, fidelity_motion
from . import pair_plan, reid_plan
from .batch_store import digest
from .bench_plan import _fields
from .fidelity_camera import NEW, SENSORS

FORMAT = "robodatakit.fidelity/1"
BASELINE = "6f3d4a5a8aa9146f84b8178c09d11c3380bc748ec0b1c85181af0832a60ab5f6"
ARMS = ("Abstain", "Observe", "No motion", "Motion decay")
PANELS = ("Familiar paths", "New paths", "Symmetric pairs")
PROFILES = {
    "motion": ("robodatakit.motion-profile/1", fidelity_motion),
    "detector": ("robodatakit.fidelity.camera/1", fidelity_detector),
    "depth": (fidelity_depth.FORMAT, fidelity_depth),
}


def load(path, profiles):
    path = Path(path)
    cfg = pair_plan.read(path)
    if not isinstance(cfg, dict):
        raise ValueError("expected a sensor study design")
    identity = reid_plan.load(active_plan._local(path, cfg.get("identity")))
    data = {k: pair_plan.read(Path(profiles) / f"fidelity-{k}.json") for k in PROFILES}
    plan = dict(design=cfg, identity=identity, profiles=data)
    validate(plan)
    return plan


def models(plan):
    """Only fitted parameters cross the boundary into the camera process."""
    return {key: plan["profiles"][key]["model"] for key in PROFILES}


def validate(plan):
    _fields(plan, ("design", "identity", "profiles"))
    cfg = plan["design"]
    _fields(cfg, ("format", "identity", "seeds", "sessions"))
    if cfg["format"] != FORMAT or digest(plan["identity"]) != BASELINE:
        raise ValueError("expected the published v3.5 design and model")
    seeds = cfg["seeds"]
    if not isinstance(seeds, list) or len(seeds) != 2:
        raise ValueError("expected two noise seeds")
    for v in seeds:
        pair_plan._integer(v, 0, 2**32 - 1)
    if seeds[0] == seeds[1]:
        raise ValueError("expected different noise seeds")
    identity = plan["identity"]
    new = cfg["sessions"]
    # Reuse all historical exclusions, then check against the v3.5 sessions too.
    reid_plan.validate(dict(identity, design=dict(identity["design"], sessions=new)))
    pair_plan._validate_sources(
        [
            dict(session=s["session"], family="pause", distance=s["distance"])
            for s in identity["design"]["sessions"] + new
        ]
    )
    _fields(plan["profiles"], PROFILES)
    for key, (version, module) in PROFILES.items():
        profile = plan["profiles"][key]
        if (
            not isinstance(profile, dict)
            or profile.get("format") != version
            or not isinstance(profile.get("model"), dict)
            or not isinstance(profile.get("evaluation"), dict)
        ):
            raise ValueError("each calibration needs fitted parameters and an evaluation")
        module.validate(profile["model"])
        rows = profile["evaluation"].get("rows")
        if not isinstance(rows, list) or not rows:
            raise ValueError("expected held-out sensor measurements")
        values = ["observed", "ideal", "simulated"]
        if key == "detector":
            values.append("independent")
        for row in rows:
            _fields(row, ("metric", "unit", *values))
            if not all(
                isinstance(row[k], str) and row[k].strip() for k in ("metric", "unit")
            ) or not all(type(row[k]) in (float, int) and isfinite(row[k]) for k in values):
                raise ValueError("expected finite held-out sensor measurements and units")


def pairs(plan):
    for left, right in reid_plan.pairs(plan["identity"]):
        geometry = left[0]["geometry"]
        if geometry != "decoy":
            yield PANELS[2 if geometry == "symmetric" else 0], (left, right)
    cells = list(product((-1, 1), ("blue", "orange")))
    for session, (side, shirt) in zip(plan["design"]["sessions"], cells):
        for path, appearance in product(NEW, ("similar", "equal")):
            case = dict(
                session,
                side=side,
                shirt=shirt,
                appearance=appearance,
                geometry=path,
                assignment=1,
                clear_frame=reid_plan.CLEAR,
            )
            if path == "swerve":
                case["offset_m"] = 0.21
            yield PANELS[1], ((case, "return"), (case, "departure"))


def conditions(plan, case):
    """Noise streams do not depend on shirt, future, identity assignment or policy."""
    yield "Rigid", 0, 0
    for repeat, seed in enumerate(plan["design"]["seeds"]):
        trial = int(digest([case["session"], case["geometry"], seed])[:12], 16)
        for sensor in SENSORS[1:]:
            yield sensor, repeat, trial


def settings(plan):
    design = plan["identity"]["design"]
    chosen = {
        s["arm"]: s
        for s in reid_plan.settings(design)
        if s["policy"] == "History" and s["threshold"] == design["threshold"]
    }
    return [chosen[k] for k in ARMS]


def policy(plan):
    identity = plan["identity"]
    return active_policy.build(
        "History", identity["active"]["benchmark"]["policies"], identity["design"]["checkpoint"]
    )[1]
