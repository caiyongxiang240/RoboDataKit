"""Dimensionless risks, explicit evidence coverage, and length-aware pooling."""

from collections import Counter
from copy import deepcopy
import hashlib
import json
import math

from .audit import finite, natural

VERSION = "robodatakit.quality/1"
LABELS = dict(
    integrity="Data integrity",
    motion="Motion smoothness",
    action="Action continuity",
    video="Video quality",
    sync="Synchronization",
    redundancy="Redundancy",
    review="Human review",
)
WEIGHTS = dict(zip(LABELS, (20, 15, 10, 15, 15, 10, 15)))

# Key -> (display label, within-dimension weight, full-score anchor, zero-score anchor).
# These are example risk tolerances, not hardware limits or a LeRobot standard.
SPECS = {
    "invalid": ("Invalid frame slots", 75, 0, 0.05),
    "jitter": ("Irregular sampling intervals", 25, 0, 0.10),
    "speed": ("Speed violations", 20, 0, 0.10),
    "acceleration": ("Acceleration violations", 35, 0, 0.10),
    "jerk": ("Jerk violations", 45, 0, 0.10),
    "action": ("Action jumps", 100, 0, 0.10),
    "exposure": ("Extreme brightness", 35, 0, 0.10),
    "blur": ("Low sharpness", 35, 0.01, 0.25),
    "freeze": ("Suspected freezes", 30, 0.02, 0.30),
    "missing": ("Unmatched frames", 60, 0, 0.05),
    "skew": ("Time skew (95th percentile)", 40, 0.10, 1.0),
    "idle": ("Stationary time", 70, 0.15, 0.65),
    "duplicate": ("Within-group redundancy", 30, 0, 1.0),
    "confirmed": ("Frames with confirmed anomalies", 100, 0, 0.10),
}
DEFAULTS = dict(
    trajectory={},
    weights=WEIGHTS,
    tolerance=0.2,
    anchors={k: [g, b] for k, (_, _, g, b) in SPECS.items()},
    video=dict(
        width=160,
        dark=8,
        bright=247,
        clipped_fraction=0.95,
        min_laplacian=12.0,
        freeze_mad=0.3,
        freeze_seconds=0.5,
    ),
    gates=dict(min_score=80, min_dimension=60, min_coverage=0.80, block_missing=0.02, review_skew=0.75),
)


def resolve_profile(profile):
    if not isinstance(profile, dict) or profile.keys() - DEFAULTS.keys():
        raise ValueError("unknown quality profile fields")
    p = deepcopy(DEFAULTS)
    for k, v in profile.items():
        if k == "tolerance":
            p[k] = v
        elif not isinstance(v, dict) or (k != "trajectory" and v.keys() - p[k].keys()):
            raise ValueError(f"invalid profile section {k}")
        else:
            p[k].update(deepcopy(v))
    if not finite(p["tolerance"]) or not 0 <= p["tolerance"] <= 1:
        raise ValueError("sampling tolerance must be between 0 and 1")
    weights = p["weights"]
    if not all(finite(w) and 0 <= w <= 10000 for w in weights.values()) or sum(weights.values()) == 0:
        raise ValueError("weights must be nonnegative, finite and not all zero")
    for k, a in p["anchors"].items():
        if (
            not isinstance(a, list)
            or len(a) != 2
            or not all(map(finite, a))
            or not 0 <= a[0] < a[1] <= 1
        ):
            raise ValueError(f"{k}: expected 0 <= good < bad <= 1")
    v = p["video"]
    if not (
        all(finite(x) for x in v.values())
        and natural(v["width"])
        and 3 <= v["width"] <= 2048
        and 0 <= v["dark"] < v["bright"] <= 255
        and 0 < v["clipped_fraction"] <= 1
        and v["min_laplacian"] >= 0
        and v["freeze_seconds"] > 0
        and 0 <= v["freeze_mad"] <= 255
    ):
        raise ValueError("invalid video thresholds")
    g = p["gates"]
    if not (
        all(finite(x) for x in g.values())
        and 0 <= g["min_score"] <= 100
        and 0 <= g["min_dimension"] <= 100
        and 0 <= g["min_coverage"] <= 1
        and 0 <= g["block_missing"] <= 1
        and 0 <= g["review_skew"] <= 1
    ):
        raise ValueError("invalid gates")
    return p


def profile_id(config):
    raw = json.dumps([VERSION, SPECS, config], allow_nan=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def risk_score(value, good, bad):
    """Lower risk is better. Unknown measurements never become 100 or 0."""
    if not (finite(good) and finite(bad) and good < bad):
        raise ValueError("expected finite good < bad")
    if value is None:
        return None
    if not finite(value) or value < 0:
        raise ValueError("expected nonnegative finite risk")
    return 100.0 * (1.0 - min(1.0, max(0.0, (value - good) / (bad - good))))


def metric(profile, key, value, coverage, detail):
    label, weight, _, _ = SPECS[key]
    good, bad = profile["anchors"][key]
    if not finite(coverage) or not 0 <= coverage <= 1:
        raise ValueError("coverage must be in [0,1]")
    if value is None or coverage == 0:
        value, coverage = None, 0.0
    return dict(
        key=key,
        label=label,
        value=value,
        unit="half_frame" if key == "skew" else "ratio",
        good=good,
        bad=bad,
        score=risk_score(value, good, bad),
        weight=weight,
        coverage=coverage,
        detail=detail,
    )


def combine(items):
    """Pool (nominal weight, coverage fraction, observed score). Return score, coverage."""
    mass, observed, points = [], [], []
    for w, c, score in items:
        if not finite(w) or w < 0 or not finite(c) or not 0 <= c <= 1:
            raise ValueError("invalid weight or coverage")
        mass.append(w)
        if c == 0:
            continue
        if not finite(score) or not 0 <= score <= 100:
            raise ValueError("invalid available score")
        observed.append(w * c)
        points.append(w * c * score)
    effective = math.fsum(observed)
    if not effective:
        return None, 0.0
    return min(100.0, math.fsum(points) / effective), min(1.0, effective / math.fsum(mass))


def dimension(*metrics):
    score, c = combine((m["weight"], m["coverage"], m["score"]) for m in metrics)
    return dict(score=score, coverage=c, metrics=list(metrics))


def pooled_scores(dims, weights):
    def mix(names):
        return combine((weights[k], dims[k]["coverage"], dims[k]["score"]) for k in names)

    score, coverage = mix(LABELS)
    auto, auto_c = mix(k for k in LABELS if k != "review")
    return dict(score=score, coverage=coverage, auto_score=auto, auto_coverage=auto_c)


def summarize(episodes, weights):
    """Pool each dimension first. The final score equals pooling by N_ep * coverage_ep."""
    if not episodes:
        raise ValueError("no episodes selected")
    dims = {}
    for k in LABELS:
        score, c = combine(
            (e["frames"], e["dimensions"][k]["coverage"], e["dimensions"][k]["score"]) for e in episodes
        )
        dims[k] = dict(score=score, coverage=c)
    counts = Counter(e["status"] for e in episodes)
    return dict(
        **pooled_scores(dims, weights),
        dimensions=dims,
        frames=sum(e["frames"] for e in episodes),
        episodes=len(episodes),
        counts={k: counts[k] for k in ("blocked", "review", "ok")},
    )
