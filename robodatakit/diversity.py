"""Compare complete trajectories at equal progress. Labels are never input features."""

import numpy as np


def resample(episode, steps):
    """Continuous state via linear interpolation; commands via last observation carried forward."""
    t = episode["t"]
    progress = (t - t[0]) / (t[-1] - t[0])
    grid = np.linspace(0.0, 1.0, steps)
    q = np.column_stack([np.interp(grid, progress, axis) for axis in episode["q"].T])
    # float32 frame times can be slightly later than their ideal grid ticks.
    # Cap the snapping tolerance so that it can never skip a full source interval.
    eps = min(1e-7, 0.25 * np.diff(progress).min())
    u = episode["u"][np.searchsorted(progress, grid + eps, side="right") - 1]
    return q, u


def trajectory_matrix(episodes, steps):
    """One row per episode. Channel scaling shared across episodes *and* phases."""
    sampled = [resample(ep, steps) for ep in episodes]
    blocks, scaling = [], {}
    for name, group in zip(("state", "action"), zip(*sampled)):
        data = np.stack(group)
        mean, std = data.mean((0, 1)), data.std((0, 1))
        active = std > 1e-10 * np.maximum(1, np.max(np.abs(data), axis=(0, 1)))
        scaling[name] = dict(mean=mean.tolist(), std=std.tolist(), active=active.tolist())
        if active.any():
            z = (data[..., active] - mean[active]) / std[active]
            blocks.append(z.reshape(len(episodes), -1) / np.sqrt(steps * active.sum()))
    X = np.hstack(blocks) if blocks else np.empty((len(episodes), 0))
    return X, scaling


def _subset(n, seed, labels=None):
    """Limit pairwise distance memory for diagnostic metrics."""
    if n <= 1500:
        return np.arange(n)
    order = np.random.default_rng(seed).permutation(n)
    if labels is None:
        return np.sort(order[:1500])
    # Preserve at least two rows from each cluster. Keep all other draws in seeded order.
    required = np.zeros(n, dtype=bool)
    for label in np.unique(labels):
        required[order[labels[order] == label][:2]] = True
    required[order[~required[order]][: 1500 - required.sum()]] = True
    return np.flatnonzero(required)


def _clusters(Z, ids, cfg):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score, adjusted_rand_score

    n, seed = len(Z), cfg["seed"]
    # Distinct rows only limit candidate count; repeated demonstrations still carry weight.
    limit = min(cfg["k_max"], n // 2, len(np.unique(Z.round(12), axis=0)))
    best, candidates = None, []
    for k in range(2, limit + 1):
        model = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(Z)
        y = model.labels_
        if np.bincount(y, minlength=k).min() < 2:
            continue
        idx = _subset(n, seed, y)
        score = float(silhouette_score(Z[idx], y[idx]))
        candidates.append(dict(k=k, score=score))
        if best is None or score > best[0]:
            best = (score, model)
    stability, score = None, None
    if best is None or best[0] < cfg["min_silhouette"]:
        centers = Z.mean(axis=0, keepdims=True)
        y = np.zeros(n, dtype=int)
    else:
        score, model = best
        centers, y = model.cluster_centers_, model.labels_
        # Repeat at the selected k. This diagnoses initialization, not sample uncertainty.
        stability = float(
            np.mean(
                [
                    adjusted_rand_score(
                        y,
                        KMeans(
                            n_clusters=len(centers), n_init=20, random_state=(seed + i) % (2**32)
                        ).fit_predict(Z),
                    )
                    for i in (1, 2, 3)
                ]
            )
        )
    distances = np.linalg.norm(Z - centers[y], axis=1)
    labels, clusters = np.empty(n, dtype=int), []
    # Canonical IDs by smallest episode index; no dependency on sklearn's label ordering.
    for j, raw in enumerate(sorted(range(len(centers)), key=lambda r: ids[y == r].min())):
        members = np.flatnonzero(y == raw)
        labels[members] = j
        rep = members[distances[members].argmin()]
        clusters.append(
            dict(id=j, size=len(members), share=len(members) / n, representative=int(ids[rep]))
        )
    p = np.array([c["share"] for c in clusters])
    result = dict(
        k=len(clusters),
        candidates=candidates,
        silhouette=score,
        clusters=clusters,
        effective_clusters=float(np.exp(-p @ np.log(p))),
        stability_ari=stability,
        diagnostic_sample_size=min(n, 1500),
    )
    return result, labels.tolist(), distances.tolist()


def _umap(Z, X, cfg):
    default = dict(available=False, neighbors=None, trustworthiness=None)
    if not cfg["umap"]:
        return dict(default, reason="UMAP is disabled"), None
    if len(X) < 5 or len(np.unique(Z.round(12), axis=0)) < 3:
        return dict(
            default, reason="Requires at least five episodes and three distinct PCA feature vectors"
        ), None
    from scipy.spatial.distance import cdist
    from sklearn.manifold import trustworthiness
    from umap import UMAP

    k = min(cfg["neighbors"], len(Z) - 1)
    U = UMAP(
        n_components=2,
        n_neighbors=k,
        min_dist=cfg["min_dist"],
        init="random",
        random_state=cfg["seed"],
        n_jobs=1,
        metric="euclidean",
    ).fit_transform(Z)
    if not np.isfinite(U).all():
        return dict(default, reason="The projection contains invalid coordinates"), None
    idx = _subset(len(X), cfg["seed"])
    h = min(5, (len(idx) - 1) // 2)
    # An explicit distance matrix also avoids cancellation when two rows almost coincide.
    D = cdist(X[idx], X[idx])
    trust = trustworthiness(D, U[idx], metric="precomputed", n_neighbors=h)
    return dict(available=True, neighbors=k, trust_k=h, trustworthiness=float(trust)), U


def analyze_diversity(episodes, records, cfg):
    """Annotate the per-episode public records. PCA/UMAP coordinates are only for display."""
    X, scaling = trajectory_matrix(episodes, cfg["length_steps"])
    base = dict(features=X.shape[1], scaling=scaling)
    if len(X) < 2 or not X.shape[1] or np.max(np.ptp(X, axis=0)) < 1e-10:
        return dict(
            base,
            available=False,
            reason="Fewer than two valid episodes or no variation among aligned trajectories",
        )
    from sklearn.decomposition import PCA

    pca = PCA(svd_solver="full")
    scores = pca.fit_transform(X)
    rank = int(
        np.sum(pca.singular_values_ > pca.singular_values_[0] * np.finfo(float).eps * max(X.shape))
    )
    ratio = pca.explained_variance_ratio_
    dims = min(rank, int(np.searchsorted(np.cumsum(ratio), cfg["pca_variance"])) + 1)
    Z = scores[:, :dims]
    details, labels, distances = _clusters(Z, np.array([e["episode"] for e in episodes]), cfg)
    projection, U = _umap(Z, X, cfg)
    for i, row in enumerate(records):
        row.update(
            cluster=labels[i],
            distance=distances[i],
            pca=[float(scores[i, 0]), float(scores[i, 1]) if rank > 1 else 0.0],
            umap=None if U is None else U[i].tolist(),
        )
    # Return physical/raw state medians at 5 phases, independent of the display embedding.
    keyframes = np.stack([resample(e, 5)[0] for e in episodes])
    durations = np.array([e["t"][-1] - e["t"][0] for e in episodes])
    for c in details["clusters"]:
        in_cluster = np.array(labels) == c["id"]
        members = [r for r in records if r["cluster"] == c["id"]]
        c["seconds_p50"] = float(np.median(durations[in_cluster]))
        c["phases"] = np.linspace(0, 1, 5).tolist()
        c["state_p50"] = np.median(keyframes[in_cluster], axis=0).tolist()
        c["primary_tasks"] = {
            str(key): sum(r["task_id"] == key for r in members)
            for key in sorted({r["task_id"] for r in members})
        }
    return dict(
        base,
        **details,
        available=True,
        rank=rank,
        pca_ratio=ratio.tolist(),
        pca_dims=dims,
        retained=float(min(1.0, ratio[:dims].sum())),
        umap=projection,
    )
