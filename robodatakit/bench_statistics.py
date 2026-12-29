"""Compare matched policies while keeping related scene variants and training seeds together."""

from __future__ import annotations

from collections import Counter, defaultdict
from math import comb
from statistics import mean

import numpy as np

from .bench_analysis import contrast
from .bench_plan import ARMS
from .scenario import SENSOR_HZ


def components(episodes, *, families=False):
    """Link sessions transitively through normalized paths or source recordings."""
    parent = {r["session"]: r["session"] for r in episodes}

    def root(s):
        while s != parent[s]:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s

    owners = {}
    keys = ("path", "recording", "family") if families else ("path", "recording")
    for row in episodes:
        for key in keys:
            if row[key] is None:
                continue
            other = owners.setdefault((key, row[key]), row["session"])
            a, b = root(other), root(row["session"])
            parent[max(a, b)] = min(a, b)
    return {session: root(session) for session in parent}


def grouped(pairs, field="verified", *, members=None):
    """Estimate the mean within-group difference. Resample whole groups in pairs."""
    if members is None:
        members = components(pairs)
    blocks = defaultdict(list)
    for pair in pairs:
        blocks[members[pair["session"]]].append(pair)
    rows = []
    for key, block in sorted(blocks.items()):
        rates = {
            a: mean(
                p[a]["outcome"] == "verified" if field == "verified" else p[a][field] is not None
                for p in block
            )
            for a in ARMS
        }
        rows.append(
            dict(
                session=key,
                sessions=sorted({p["session"] for p in block}),
                pairs=len(block),
                **rates,
                delta=rates["candidate"] - rates["baseline"],
            )
        )
    n = len(rows)
    deltas = [r["delta"] for r in rows]
    wins, losses = sum(d > 0 for d in deltas), sum(d < 0 for d in deltas)
    # Conditional on a non-tie, each direction has probability 1/2 under sign symmetry.
    m = wins + losses
    probability = (
        min(1.0, 2 * sum(comb(m, i) for i in range(min(wins, losses) + 1)) / 2**m) if m else None
    )
    interval = None
    if n >= 8:
        rng = np.random.default_rng(31)
        samples = [rng.choice(deltas, (100, n)).mean(axis=1) for _ in range(100)]
        interval = np.quantile(np.concatenate(samples), [0.025, 0.975]).tolist()
    for row in rows:
        row["without"] = (sum(deltas) - row["delta"]) / (n - 1) if n > 1 else None
    return dict(
        count=n,
        mean=mean(deltas) if n else None,
        interval=interval,
        gains=wins,
        regressions=losses,
        ties=n - m,
        sign_p=probability,
        rows=rows,
    )


def _totals(scores):
    departures = [s for s in scores if s["departure"]]
    present = [s for s in scores if not s["departure"]]
    return dict(
        applied=sum(s["applied_frame"] is not None for s in departures),
        swept=sum(s["swept_frame"] is not None for s in departures),
        swept_by_6s=sum(
            s["swept_frame"] is not None and s["swept_frame"] <= 6 * SENSOR_HZ for s in departures
        ),
        verified_without_error=sum(not s["failed"] for s in present),
        wrong_episodes=sum(s["wrong_episode"] for s in scores),
        wrong_intervals=sum(s["wrong_intervals"] for s in scores),
        wrong_seconds=round(sum(s["wrong_seconds"] for s in scores), 6),
        min_gap_m=min(
            (round(s["min_gap_m"], 6) for s in scores if s["min_gap_m"] is not None), default=None
        ),
        **{
            k: sum(s[k] for s in present)
            for k in (
                "complete_losses",
                "complete_recovered",
                "late_recovered",
                "unresolved_losses",
                "censored_losses",
            )
        },
    )


def _cohort(label, pairs, excluded):
    selected = [p for p in pairs if p["session"] not in excluded]
    result = contrast(selected)
    for arm in ARMS:
        result[arm].update(_totals([p[arm] for p in selected]))
    return dict(label=label, excluded=sorted(excluded), **result)


def compare(episodes, decisions, published):
    """Separate all overlapping calls from the narrower first-search sensitivity analysis."""
    calls = defaultdict(Counter)
    lookup = {}
    for row in decisions:
        if row["dataset"] == "reference":
            calls[row["split"]][row["window"]] += 1
            lookup[row["trace_key"], row["frame"]] = row["window"]
    test = calls["test"]
    windows = dict(test_calls=sum(test.values()), distinct_test_windows=len(test))
    for split in ("development", "validation"):
        common = test.keys() & calls[split].keys()
        windows[split] = dict(unique_shared_windows=len(common), test_calls=sum(test[k] for k in common))
    first, paired = [], defaultdict(dict)
    for r in episodes:
        if r["dataset"] != "reference":
            continue
        if type(r.get("seed")) is not int:
            raise ValueError("reference episodes require an integer training seed")
        i = r["requested_frame"]
        if r["arm"] == "baseline" and r["failed"] and i is not None:
            first.append(
                dict(
                    split=r["split"],
                    case=r["id"],
                    session=r["session"],
                    seed=r["seed"],
                    frame=i,
                    window=lookup[r["key"], i],
                )
            )
        if r["split"] == "test":
            entry = paired[r["id"], r["seed"]]
            if r["arm"] in entry:
                raise ValueError("duplicate policy in matched pair")
            entry[r["arm"]] = r
    matches = []
    for r in first:
        if r["split"] == "test":
            sources = {
                (s["split"], s["case"])
                for s in first
                if s["split"] != "test" and s["window"] == r["window"]
            }
            matches.extend(dict(**r, source_split=a, source_case=b) for a, b in sorted(sources))
    pairs = []
    for pair in paired.values():
        keys = ("session", "path", "recording", "family", "departure", "seed")
        if set(pair) != set(ARMS) or any(pair["baseline"][k] != pair["candidate"][k] for k in keys):
            raise ValueError("unmatched benchmark condition")
        pairs.append(dict(**pair, **{k: pair["baseline"][k] for k in keys}))
    # A departure variant can link two arrival trials through a shared path or recording.
    # Fix membership before selecting the trials eligible for each endpoint.
    members = components(pairs)
    affected = {members[r["session"]] for r in matches}
    excluded = {s for s, k in members.items() if k in affected}
    cohorts = [_cohort("Original test", pairs, [])]
    if published:
        cohorts.append(_cohort("Development review", pairs, published))
    if excluded and excluded != set(published):
        cohorts.append(_cohort("Failed baseline searches", pairs, excluded))
    positive = [p for p in pairs if not p["departure"]]
    departures = [p for p in pairs if p["departure"]]
    return dict(
        windows=windows,
        matches=matches,
        sensitivities=cohorts,
        groups=grouped(positive, members=members),
        families=grouped(positive, members=components(pairs, families=True)),
        departures=grouped(departures, "swept_frame", members=members),
        by_seed=[
            _cohort(f"Seed {seed}", [p for p in pairs if p["seed"] == seed], [])
            for seed in sorted({p["seed"] for p in pairs})
        ],
    )
