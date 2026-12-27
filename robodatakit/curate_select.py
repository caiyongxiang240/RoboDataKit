"""Training-pool features and deterministic episode-budget selection."""

from collections import Counter

import numpy as np

from .audit import finite, natural
from .diversity import _clusters, resample, trajectory_matrix
from .workspace import workspace_summary

METHODS = ("quality", "balanced", "kcenter", "fps", "workspace", "hybrid")


def fixed_vectors(episodes, steps, state_scale, action_scale):
    """No corpus statistics. Distance = RMS of channel-scaled state + command differences."""
    scales = []
    for field, value in (("q", state_scale), ("u", action_scale)):
        if (
            not isinstance(value, list)
            or len(value) != episodes[0][field].shape[1]
            or not all(finite(v) and v > 0 for v in value)
        ):
            raise ValueError(f"supply one fixed positive scale per {field} channel")
        scales.append(np.asarray(value, dtype=float))
    rows = []
    for ep in episodes:
        parts = resample(ep, steps)
        rows.append(np.concatenate([(a / s).ravel() for a, s in zip(parts, scales)]))
    X = np.stack(rows)
    return X / np.sqrt(X.shape[1])


def deduplicate(episodes, plan, records):
    """Quality-ordered independent set. Only direct similarity suppresses a candidate.

    Shared sessions or lineage alone do not imply duplicates. Conflicting task
    annotations are grouped across the split but not silently collapsed here.
    """
    task_keys = {e["episode"]: (e["primary"], tuple(sorted(e["counts"]))) for e in episodes}
    links = {i: {} for i in plan["train_ids"]}
    for kind in ("near", "exact"):
        for edge in plan[kind + "_edges"]:
            a, b = edge["a"], edge["b"]
            if a in links and b in links and task_keys[a] == task_keys[b]:
                links[a][b] = links[b][a] = kind
    retained, removed = [], {}
    order = sorted(links, key=lambda i: (-records[i]["score"], -records[i]["coverage"], i))
    for i in order:
        if i in removed:
            continue
        retained.append(i)
        for j, kind in links[i].items():
            removed.setdefault(j, dict(duplicate_of=i, kind=kind))
    return sorted(retained), removed


def fit_pool(data, cfg):
    """Fit once *after* partition and train-only deduplication. Never fit on validation."""
    ids = np.array([e["episode"] for e in data])
    X, scaling = trajectory_matrix(data, cfg["length_steps"])
    info = dict(scaling=scaling, features=X.shape[1], fit_ids=ids.tolist())
    if len(X) == 1 or not X.shape[1] or np.max(np.ptp(X, axis=0)) < 1e-10:
        Z, plot = np.zeros((len(data), 1)), np.zeros((len(data), 2))
        labels = [0] * len(data)
        info.update(
            pca_ratio=[],
            pca_dims=0,
            retained=None,
            k=1,
            silhouette=None,
            note="Training candidates have identical features and form a single cluster.",
        )
    else:
        from sklearn.decomposition import PCA

        model = PCA(svd_solver="full")
        all_pc = model.fit_transform(X)
        ratio = model.explained_variance_ratio_
        rank = int(
            np.sum(
                model.singular_values_ > model.singular_values_[0] * np.finfo(float).eps * max(X.shape)
            )
        )
        d = min(rank, int(np.searchsorted(ratio.cumsum(), cfg["pca_variance"])) + 1)
        Z = all_pc[:, :d]
        plot = np.zeros((len(X), 2))
        plot[:, : min(2, rank)] = all_pc[:, : min(2, rank)]
        details, labels, _ = _clusters(Z, ids, cfg)
        info.update(
            pca_ratio=ratio.tolist(),
            pca_dims=d,
            retained=float(min(1.0, ratio[:d].sum())),
            k=details["k"],
            silhouette=details["silhouette"],
            candidates=details["candidates"],
            stability_ari=details["stability_ari"],
        )
    cells, capacity = None, None
    if cfg["workspace"] is not None:
        cells = []
        for e in data:
            # Same coordinate conversion, bounds, mask and endpoint policy as v0.7.
            w = workspace_summary([e], cfg["workspace"])
            cells.append({tuple(v[:3]) for v in w["voxels"]})
            capacity = w["eligible"]
        info.update(workspace_pool_occupied=len(set().union(*cells)))
    info["workspace_eligible"] = capacity
    return Z, plot, labels, cells, info


def select_subset(
    ids,
    Z,
    scores,
    labels,
    tasks,
    budget,
    method,
    *,
    cells=None,
    capacity=None,
    weights=(0.20, 0.45, 0.35),
):
    """One pass over candidates per step. Tie breaks are deterministic.

    weights = (quality, max-min distance, marginal voxel gain).
    The curve is always evaluated over the same complete training candidate pool.
    """
    n = len(ids)
    Z = np.asarray(Z, dtype=float)
    if (
        method not in METHODS
        or not natural(budget)
        or not 1 <= budget <= n
        or len(set(ids)) != n
        or not all(natural(i) for i in ids)
        or Z.ndim != 2
        or not Z.shape[1]
        or not np.isfinite(Z).all()
        or not all(len(x) == n for x in (Z, scores, labels, tasks))
        or not all(finite(s) and 0 <= s <= 100 for s in scores)
    ):
        raise ValueError("invalid selector inputs or budget larger than the candidate count")
    if (cells is None and method == "workspace") or (
        cells is not None and (len(cells) != n or not natural(capacity) or not capacity)
    ):
        raise ValueError("workspace selection requires per-episode voxels and a positive denominator")
    if (
        len(weights) != 3
        or not all(finite(v) and 0 <= v <= 1 for v in weights)
        or not sum(weights[:2] if cells is None else weights)
    ):
        raise ValueError("invalid hybrid weights")
    wq, wd, wg = weights
    if cells is None:
        wg = 0.0
    counts, covered, seen_tasks = Counter(), set(), set()
    distances = np.full(n, np.inf)
    selected, curve = [], []
    remaining = set(range(n))
    mean_distances = np.linalg.norm(Z - Z.mean(0), axis=1)
    for step in range(1, budget + 1):
        allowed = remaining
        if method == "hybrid":
            # Cover each primary task at least once when budget allows.
            fresh = {i for i in remaining if tasks[i] not in seen_tasks}
            allowed = fresh or remaining
        if method in ("balanced", "hybrid"):
            low = min(counts[labels[i]] for i in allowed)
            allowed = {i for i in allowed if counts[labels[i]] == low}
        gains = {i: len(cells[i] - covered) if cells is not None else 0 for i in allowed}
        max_gain = max(gains.values()) or 1
        max_d = max(distances[i] for i in allowed) if selected else 0.0
        max_d = max_d or 1.0

        def priority(i):
            if method in ("quality", "balanced"):
                value = scores[i]
            elif method in ("fps", "kcenter"):
                # Same farthest-first recurrence. Only their first seed differs.
                value = (
                    distances[i] if selected else (mean_distances[i] if method == "fps" else scores[i])
                )
            elif method == "workspace":
                value = gains[i]
            else:
                diversity = distances[i] / max_d if selected else 0.0
                value = (wq * scores[i] / 100 + wd * diversity + wg * gains[i] / max_gain) / (
                    wq + wd + wg
                )
            return float(value), scores[i], -ids[i]

        i = max(allowed, key=priority)
        value = priority(i)[0]
        nearest = float(distances[i]) if selected else None
        selected.append(i)
        remaining.remove(i)
        counts[labels[i]] += 1
        seen_tasks.add(tasks[i])
        distances = np.minimum(distances, np.linalg.norm(Z - Z[i], axis=1))
        if cells is not None:
            covered.update(cells[i])
        curve.append(
            dict(
                step=step,
                episode=ids[i],
                radius=float(distances.max()),
                priority=value,
                distance_before=nearest,
                gain=gains[i] if cells is not None else None,
                occupied=len(covered) if cells is not None else None,
                coverage=len(covered) / capacity if cells is not None else None,
            )
        )
    return dict(
        method=method,
        ids=[ids[i] for i in selected],
        mean_quality=float(np.mean([scores[i] for i in selected])),
        radius=curve[-1]["radius"],
        occupied=curve[-1]["occupied"],
        coverage=curve[-1]["coverage"],
        tasks=len(seen_tasks),
        clusters=[dict(id=int(k), size=counts[k]) for k in sorted(set(labels))],
        curve=curve,
    )
