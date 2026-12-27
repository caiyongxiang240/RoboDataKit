"""Quality-gated group holdout, then training-only selection and LeRobot v3 export."""

from copy import deepcopy
from pathlib import Path
import re

import numpy as np

from .audit import finite, natural
from .curate_select import METHODS, fixed_vectors, deduplicate, fit_pool, select_subset
from .curate_split import group_and_split, audit_split
from .distribution import _read, settings
from .quality import score_dataset
from .quality_data import manifest
from .quality_score import LABELS, dimension, pooled_scores, resolve_profile
from .reports import write_standalone


DEFAULT = dict(
    method="hybrid",
    min_score=80.0,
    min_coverage=0.80,
    validation_fraction=0.2,
    seed=42,
    near_threshold=0.0,
    require_review=False,
    weights=[0.2, 0.45, 0.35],
)
REQUIRED = {"budget", "state_scale", "action_scale"}


def _policy(config):
    if (
        not isinstance(config, dict)
        or not REQUIRED <= config.keys()
        or config.keys() - DEFAULT.keys() - REQUIRED - {"dimension_minima"}
    ):
        raise ValueError("curation requires budget, state_scale, action_scale and valid options")
    c = deepcopy({**DEFAULT, **config})
    if (
        not natural(c["budget"])
        or c["budget"] == 0
        or c["method"] not in METHODS
        or not natural(c["seed"])
        or c["seed"] >= 2**32
        or type(c["require_review"]) is not bool
        or not isinstance(c["weights"], list)
        or len(c["weights"]) != 3
        or not all(finite(a) and 0 <= a <= 1 for a in c["weights"])
        or not sum(c["weights"])
    ):
        raise ValueError("invalid budget, method, seed, review flag or hybrid weights")
    for key, high in (
        ("min_score", 100),
        ("min_coverage", 1),
        ("near_threshold", float("inf")),
        ("validation_fraction", 1),
    ):
        if not finite(c[key]) or not 0 <= c[key] <= high:
            raise ValueError(f"invalid {key}")
    minima = c.get("dimension_minima", {})
    if (
        not isinstance(minima, dict)
        or minima.keys() - LABELS.keys()
        or not all(finite(v) and 0 <= v <= 100 for v in minima.values())
    ):
        raise ValueError("expected per-dimension score thresholds in [0,100]")
    if not 0 < c["validation_fraction"] < 1:
        raise ValueError("validation_fraction must be strictly between 0 and 1")
    return c


def _scope(info, validation_ids):
    """Respect a declared validation set. Never repurpose an official test split."""
    n = info["total_episodes"]
    ranges = info.get("splits") or {"train": f"0:{n}"}
    if not isinstance(ranges, dict) or "train" not in ranges:
        raise ValueError("expected a source training split")
    assigned, used = {}, set()
    for name, spec in ranges.items():
        if name not in ("train", "validation", "val", "test") or not isinstance(spec, str):
            raise ValueError("only train, val/validation and test episode intervals are supported")
        tag = "validation" if name == "val" else name
        match = re.fullmatch(r"(\d+):(\d+)", spec)
        if not match or tag in assigned:
            raise ValueError("expected one start:stop interval per source split")
        lo, hi = map(int, match.groups())
        if not 0 <= lo < hi <= n or used.intersection(range(lo, hi)):
            raise ValueError("invalid or overlapping source splits")
        assigned[tag] = set(range(lo, hi))
        used.update(assigned[tag])
    if len(used) != n:
        raise ValueError("some episodes have no declared partition")
    val = assigned.get("validation")
    if validation_ids is not None:
        ids = list(validation_ids)
        if (
            not ids
            or not all(natural(i) for i in ids)
            or len(ids) != len(set(ids))
            or (val is not None and set(ids) != val)
            or not set(ids) <= used - assigned.get("test", set())
        ):
            raise ValueError("invalid holdout or conflict with a declared validation/test set")
        val = set(ids)
    return sorted(used - assigned.get("test", set())), sorted(val) if val is not None else None


def quality_gate(row, weights, policy):
    """Re-pool v0.6 evidence using episode-local measurements only."""
    evidence = row["evidence"]
    dims = row["dimensions"].copy()
    # The v0.6 duplicate fraction depends on the rest of the cohort. Handle copies in
    # the grouping/dedup stages instead. Preserve idle measurements within this episode.
    dims["redundancy"] = dimension(*(m for m in dims["redundancy"]["metrics"] if m["key"] == "idle"))
    result = pooled_scores(dims, weights)
    score, coverage = result["score"], result["coverage"]
    review = evidence["review"]
    why = []
    if row["status"] == "blocked":
        why.append("Structural or video check failed")
    if any(v.get("missing", 0) for v in evidence["cameras"]):
        why.append("Unmatched video frames")
    if review is not None and review["confirmed_frames"]:
        why.append("Confirmed anomalies")
    if review is not None and review["decided"] < review["total"]:
        why.append("Review incomplete")
    if policy["require_review"] and review is None:
        why.append("Missing review snapshot")
    if score is None or score < policy["min_score"]:
        why.append("Quality score below threshold")
    if coverage < policy["min_coverage"]:
        why.append("Insufficient scoring evidence")
    for key, minimum in policy.get("dimension_minima", {}).items():
        observed = dims[key]["score"]
        if observed is None or observed < minimum:
            why.append(f"{LABELS[key]} lacks evidence or falls below its threshold")
    return score, coverage, why


def _eligible(root, info, meta, ids, quality, cfg, policy):
    _, catalog, data, exclusions = _read(root, ids, cfg)
    by_id = {e["episode"]: e for e in data}
    errors = {e["episode"]: e["reason"] for e in exclusions}
    scores = {row["episode"]: row for row in quality["episodes"]}
    rows, eligible = {}, []
    for i in sorted(meta):
        item = dict(
            episode=i,
            frames=meta[i]["length"],
            task="—",
            score=None,
            coverage=0.0,
            cluster=None,
            pca=None,
            group=None,
            status="rejected",
            rank=None,
            duplicate_of=None,
            reason="Original test split excluded from scoring and selection",
        )
        rows[i] = item
        if i not in scores:
            continue
        row = scores[i]
        score, cov, why = quality_gate(row, quality["weights"], policy)
        item.update(
            score=score,
            coverage=cov,
            original_score=row["score"],
            quality_status=row["status"],
            review=row["evidence"]["review"],
            flags=row["reasons"],
        )
        if i in errors:
            why.append(errors[i])
        else:
            e = by_id[i]
            item.update(task=catalog[e["primary"]], task_id=e["primary"])
            # Same local-clock contract as clean_tables.make_piece.
            ideal = np.arange(len(e["t"])) / info["fps"]
            if np.max(np.abs(e["t"] - e["t"][0] - ideal)) > min(0.001, 0.05 / info["fps"]):
                why.append("Local timestamps cannot be exported at the original frame rate")
        if why:
            item["reason"] = " · ".join(why)
        else:
            eligible.append(by_id[i])
    return rows, eligible


def curate_dataset(
    root,
    profile,
    config,
    *,
    analysis=None,
    reviews=None,
    groups=None,
    validation_ids=None,
    output=None,
    title=None,
    note="",
    review_options=None,
):
    """Plan only when output=None. The only export path uses the freshly computed audit."""
    root = Path(root).resolve()
    policy = _policy(config)
    profile = resolve_profile(profile)
    cfg = settings(deepcopy(analysis))
    cfg.update(umap=False, seed=policy["seed"], tolerance=profile["tolerance"])
    info, meta, _ = manifest(root, cfg["tolerance"])
    ids, fixed = _scope(info, validation_ids)
    if policy["method"] == "workspace" and cfg["workspace"] is None:
        raise ValueError("workspace selection requires calibrated positions and a reference grid")
    quality = score_dataset(root, profile, episodes=ids, reviews=reviews, **(review_options or {}))
    records, eligible = _eligible(root, info, meta, ids, quality, cfg, policy)
    if len(eligible) < 2:
        raise ValueError("fewer than two eligible episodes after integrity, quality and review checks")
    id_map = {e["episode"]: e for e in eligible}
    if fixed is not None and set(fixed) - id_map.keys():
        raise ValueError("locked validation IDs did not pass the gate; refusing to change the holdout")
    vectors = fixed_vectors(eligible, cfg["length_steps"], policy["state_scale"], policy["action_scale"])
    threshold = policy["near_threshold"]
    split = group_and_split(
        root,
        info,
        eligible,
        vectors,
        threshold,
        policy["validation_fraction"],
        policy["seed"],
        groups=groups,
        validation_ids=fixed,
    )
    train_pool, val = split["train_ids"], split["validation_ids"]
    audit = audit_split(split, train_pool, val, eligible, vectors, threshold)
    if not audit["passed"]:
        raise ValueError("training-pool leakage check failed")
    for ep, group in split["group_of"].items():
        records[ep].update(
            group=group, origin=split["origin_of"][ep], session=split["session_of"].get(ep)
        )
    for ep in val:
        records[ep].update(
            status="validation", reason="Group held out from feature fitting and selection"
        )
    candidates, removed = deduplicate(eligible, split, records)
    for ep, item in removed.items():
        desc = "Exact numeric duplicate" if item["kind"] == "exact" else "Near duplicate"
        records[ep].update(
            item, status="duplicate", reason=f"{desc} · retained EP {item['duplicate_of']}"
        )
    if policy["budget"] > len(candidates):
        raise ValueError(
            f"budget {policy['budget']} exceeds {len(candidates)} distinct training candidates"
        )
    pool = [id_map[i] for i in candidates]
    Z, plot, labels, cells, features = fit_pool(pool, cfg)
    for j, ep in enumerate(candidates):
        records[ep].update(
            cluster=labels[j],
            pca=plot[j].tolist(),
            status="reserve",
            reason="Eligible but outside the current budget",
        )
    runs = [
        select_subset(
            candidates,
            Z,
            [records[i]["score"] for i in candidates],
            labels,
            [e["primary"] for e in pool],
            policy["budget"],
            method,
            cells=cells,
            capacity=features["workspace_eligible"],
            weights=policy["weights"],
        )
        for method in METHODS
        if method != "workspace" or cells is not None
    ]
    chosen = next(m for m in runs if m["method"] == policy["method"])
    for item in chosen["curve"]:
        rank = item["step"]
        records[item["episode"]].update(status="train", reason=f"Selected at step {rank}", rank=rank)
    train = sorted(chosen["ids"])
    final = audit_split(split, train, val, eligible, vectors, threshold)
    if not final["passed"]:
        raise ValueError("final train/validation leakage check failed")
    summary = dict(
        source=len(meta),
        eligible=len(eligible),
        rejected=len(meta) - len(eligible),
        held_out_test=len(meta) - len(ids),
        train_pool=len(train_pool),
        deduplicated=len(removed),
        candidates=len(pool),
        train=len(train),
        validation=len(val),
        groups=split["group_count"],
        train_frames=sum(records[i]["frames"] for i in train),
        validation_frames=sum(records[i]["frames"] for i in val),
        clusters=features["k"],
    )
    kept_val = set(val)
    inside = sorted(
        {
            (e["a"], e["b"])
            for e in split["near_edges"] + split["exact_edges"]
            if e["a"] in kept_val and e["b"] in kept_val
        }
    )
    report = dict(
        schema="robodatakit.curation/1",
        title=title or "Training subset selection",
        note=note,
        summary=summary,
        config=policy,
        analysis=cfg,
        profile=profile,
        profile_id=quality["profile_id"],
        train_ids=train,
        validation_ids=val,
        train_pool_ids=train_pool,
        leakage=final,
        partition=dict(
            fixed=split["fixed"],
            target=len(val) if split["fixed"] else split["target_validation"],
            audit=audit,
            internal_validation_pairs=[list(pair) for pair in inside],
            near_edges=split["near_edges"],
            exact_edges=split["exact_edges"],
            sessions_provided=groups is not None,
        ),
        features=features,
        methods=runs,
        episodes=list(records.values()),
    )
    if output is not None:
        from .curate_export import export_subsets

        report["export"] = export_subsets(root, output, report)
    return report


def write_curation(report, root, *, json_path=None, html_path=None):
    write_standalone(report, root, json_path, html_path, "curation.html", "___CURATION_JSON___")
