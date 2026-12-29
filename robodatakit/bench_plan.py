"""Resolve the public benchmark manifest into complete, portable simulation jobs."""

from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from .batch_store import SHA, digest
from .bench_sensor import Sensor
from .mining_scene import restore, revision as simulator_revision
from .scenario import SENSOR_HZ
from .scenario_timing import Timing

FORMAT = "robodatakit.benchmark/1"
CONTRACT = "robodatakit.activity/1"
ARMS = ("baseline", "candidate")
SPLITS = ("development", "validation", "test")


def _unique(items):
    if len(dict(items)) != len(items):
        raise ValueError("duplicate JSON field")
    return dict(items)


def _fields(obj, required, optional=()):
    if not isinstance(obj, dict) or not set(required) <= obj.keys() <= set(required) | set(optional):
        raise ValueError(f"expected fields {required} with optional fields {optional}")


def _text(s):
    if not isinstance(s, str) or not s.strip() or len(s) > 100:
        raise ValueError("expected a short, nonempty identifier")


def _load_file(parent, ref):
    """Only resolve explicit, digest-pinned files relative to the manifest."""
    _fields(ref, ("file", "sha256"))
    location = Path(ref["file"])
    path = (parent / location).resolve()
    if location.is_absolute() or not path.is_relative_to(parent.resolve()):
        raise ValueError("assets must stay in the manifest directory")
    data = path.read_bytes()
    if sha256(data).hexdigest() != ref["sha256"]:
        raise ValueError(f"asset digest mismatch for {location}")
    return data.decode("utf-8")


def load_plan(path, *, all_seeds=False):
    path = Path(path)
    plan = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    if not isinstance(plan, dict):
        raise ValueError("expected a benchmark object")
    if isinstance(plan.get("policies"), dict) and "file" in plan["policies"]:
        plan["policies"] = json.loads(
            _load_file(path.parent, plan["policies"]), object_pairs_hook=_unique
        )
    if not isinstance(plan.get("cases"), list):
        raise ValueError("expected an array of cases")
    for case in plan["cases"]:
        sensor = case.get("sensor", {}) if isinstance(case, dict) else {}
        if isinstance(sensor, dict) and isinstance(sensor.get("gait_csv"), dict):
            sensor["gait_csv"] = _load_file(path.parent, sensor["gait_csv"])
    validate(plan)
    if all_seeds:
        plan["seeds"] = [p["seed"] for p in plan["policies"]["baseline"]["models"]]
    return plan


def timing_for(case):
    options = case.get("timing", {})
    _fields(
        options,
        (),
        (
            "rgb_hz",
            "depth_hz",
            "rgb_delay_ms",
            "depth_delay_ms",
            "max_age_ms",
            "max_skew_ms",
            "inference_ms",
            "command_ms",
            "deadline_ms",
            "arrival_overrides",
        ),
    )
    t = Timing(**{"deadline_ms": 1500, **options})
    if SENSOR_HZ % t.rgb_hz or SENSOR_HZ % t.depth_hz:
        raise ValueError("capture rates must divide the 15 Hz observation clock")
    period = t.hz // SENSOR_HZ
    enrollment_tick = (t.ticks(t.rgb_delay_ms) + period - 1) // period * period
    if case["world"]["kind"] == "crossing" and (
        t.rgb_hz != t.depth_hz
        or t.rgb_delay_ms != t.depth_delay_ms
        or t.arrival_overrides
        or enrollment_tick > t.ticks(t.max_age_ms)
    ):
        raise ValueError("crossing detection requires synchronized delivery and valid enrollment")
    return t


def _models(arm):
    _fields(arm, ("name", "models"))
    _text(arm["name"])
    if not isinstance(arm["models"], list) or not arm["models"]:
        raise ValueError("expected at least one model")
    seeds = []
    for spec in arm["models"]:
        _fields(spec, ("mode", "seed"), ("weights", "corpus"))
        seed = spec["seed"]
        if type(seed) is not int or not 0 <= seed < 2**63 or seed in seeds:
            raise ValueError("use distinct nonnegative training seeds")
        seeds.append(seed)
        if spec["mode"] in ("rule", "idle"):
            _fields(spec, ("mode", "seed"))
        else:
            _fields(spec, ("mode", "seed", "weights", "corpus"))
            if (
                not isinstance(spec["weights"], dict)
                or not isinstance(spec["corpus"], str)
                or not SHA.fullmatch(spec["corpus"])
            ):
                raise ValueError("expected trained weights and corpus digest")
            restore(spec)
    return seeds


def validate(plan):
    _fields(plan, ("format", "name", "seeds", "recovery_s", "policies", "cases"))
    _text(plan["name"])
    if plan["format"] != FORMAT:
        raise ValueError("unknown benchmark version")
    seconds = plan["recovery_s"]
    if type(seconds) not in (int, float) or not isfinite(seconds) or seconds <= 0:
        raise ValueError("invalid recovery deadline")
    policies = plan["policies"]
    _fields(policies, ARMS)
    seeds = plan["seeds"]
    available, matched = [_models(policies[a]) for a in ARMS]
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(type(s) is not int for s in seeds)
        or len(set(seeds)) != len(seeds)
        or not set(seeds) <= set(available)
        or set(matched) != set(available)
    ):
        raise ValueError("pair every requested seed exactly once in both policies")
    if not isinstance(plan["cases"], list) or not plan["cases"]:
        raise ValueError("provide a nonempty case list")
    ids, sources, conditions = set(), {}, set()
    for case in plan["cases"]:
        _fields(case, ("id", "session", "split", "world", "controller"), ("timing", "sensor"))
        for key in ("id", "session"):
            _text(case[key])
        if (
            case["id"] in ids
            or case["split"] not in SPLITS
            or case["controller"] not in ("fixed", "pursuit")
        ):
            raise ValueError("expected unique case IDs, valid splits and a supported controller")
        ids.add(case["id"])
        rig = Sensor(case["world"], case.get("sensor", {}))
        clock = timing_for(case)
        if rig.spec.duration * SENSOR_HZ < 1:
            raise ValueError("a case must span at least one observation interval")
        for channel, index, _ in clock.arrival_overrides:
            if index * SENSOR_HZ // getattr(clock, channel + "_hz") >= int(
                rig.spec.duration * SENSOR_HZ
            ):
                raise ValueError("delivery override exceeds the episode")
        keys = [("path", digest(rig.world)), ("session", case["session"])]
        if rig.motion_id:
            keys.append(("gait", rig.motion_id))
        for source in keys:
            if sources.setdefault(source, case["split"]) != case["split"]:
                raise ValueError("sessions, paths and gait recordings cannot cross partitions")
        condition = digest({k: case.get(k, {}) for k in ("world", "controller", "timing", "sensor")})
        if condition in conditions:
            raise ValueError("duplicate physical condition")
        conditions.add(condition)
    digest(plan)


@lru_cache(maxsize=1)
def revision():
    files = ["bench_plan", "bench_sensor", "bench_engine"]
    return digest(
        dict(
            simulator=simulator_revision(),
            modules={
                name: sha256(Path(__file__).with_name(name + ".py").read_bytes()).hexdigest()
                for name in files
            },
        )
    )


def jobs_for(plan, *, splits=SPLITS, arms=ARMS):
    """Emit adjacent baseline and candidate jobs in manifest order for each path and seed."""
    validate(plan)
    if not splits or not arms or set(splits) - set(SPLITS) or set(arms) - set(ARMS):
        raise ValueError("unknown benchmark partition or arm")
    models = {a: {p["seed"]: p for p in plan["policies"][a]["models"]} for a in arms}
    return [
        dict(
            **deepcopy(case),
            simulator=revision(),
            contract=CONTRACT,
            arm=a,
            policy=deepcopy(models[a][seed]),
        )
        for case in plan["cases"]
        if case["split"] in splits
        for seed in plan["seeds"]
        for a in arms
    ]
