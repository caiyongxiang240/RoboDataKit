"""Frame-level marginals and episode-balanced task frequencies."""

from collections import Counter

import numpy as np

from .audit import finite


def statistics(data, bins):
    x = np.asarray(data, dtype=float)
    counts, edges = np.histogram(x, bins=bins)
    p05, p50, p95 = np.percentile(x, [5, 50, 95])
    return dict(
        n=len(x),
        min=float(x.min()),
        max=float(x.max()),
        mean=float(x.mean()),
        std=float(x.std()),
        p05=float(p05),
        p50=float(p50),
        p95=float(p95),
        hist=dict(edges=edges.tolist(), counts=counts.tolist()),
    )


def task_summary(episodes, catalog):
    frames, present, balanced = Counter(), Counter(), Counter()
    for ep in episodes:
        counts = ep["counts"]
        frames.update(counts)
        present.update(counts.keys())
        balanced.update({i: count / len(ep["t"]) for i, count in counts.items()})
    total = sum(frames.values())
    items = [
        dict(
            id=i,
            name=catalog.get(i, f"Task {i}"),
            episodes=present[i],
            frames=frames[i],
            share=frames[i] / total,
            episode_share=balanced[i] / len(episodes),
        )
        for i in sorted(set(catalog) | set(frames))
    ]
    p = np.array([v / total for v in frames.values()])
    H = float(max(0.0, -p @ np.log(p)))
    return dict(
        items=items,
        entropy=H,
        effective=float(np.exp(H)),
        normalized_entropy=float(min(1.0, H / np.log(len(items)))) if len(items) > 1 else None,
    )


def channel_summary(episodes, key, feature, cfg):
    data = np.concatenate([e[key] for e in episodes])
    # Do not treat resetting the robot between episodes as a control command.
    steps = np.concatenate([np.abs(np.diff(e[key], axis=0)) for e in episodes])
    d = data.shape[1]
    prefix = "joint" if key == "q" else "action"
    units = cfg.get(prefix + "_units", ["native units"] * d)
    limits = cfg.get(prefix + "_limits", [None] * d)
    if not all(isinstance(x, list) and len(x) == d for x in [units, limits]):
        raise ValueError(f"{prefix} units and limits must each have {d} entries")
    names = feature.get("names")
    if not isinstance(names, list) or len(names) != d:
        names = [f"{prefix}_{i}" for i in range(d)]
    axes = []
    for i, x in enumerate(data.T):
        if not isinstance(units[i], str) or not units[i].strip():
            raise ValueError("missing axis unit")
        bounds = limits[i]
        sat = outside = None
        if bounds is not None:
            if (
                not isinstance(bounds, list)
                or len(bounds) != 2
                or not all(finite(b) for b in bounds)
                or bounds[0] >= bounds[1]
            ):
                raise ValueError(f"invalid bounds for {prefix} {i}")
            lo, hi = bounds
            margin = cfg["saturation_margin"] * (hi - lo)
            valid = (lo <= x) & (x <= hi)
            outside = float((~valid).mean())
            sat = float((valid & ((x <= lo + margin) | (x >= hi - margin))).mean())
        axes.append(
            dict(
                name=str(names[i]),
                unit=units[i],
                stats=statistics(x, cfg["bins"]),
                step=statistics(steps[:, i], cfg["bins"]),
                limits=bounds,
                saturation=sat,
                outside=outside,
            )
        )
    return axes


def action_geometry(episodes):
    """Effective rank of the active axes' correlation matrix, not a volume estimate."""
    u = np.concatenate([e["u"] for e in episodes])
    std = u.std(0)
    active = std > 1e-10 * np.maximum(1.0, np.abs(u).max(0))
    if not active.any():
        return dict(active=[], correlation=[], effective_rank=0.0)
    z = (u[:, active] - u[:, active].mean(0)) / std[active]
    corr = z.T @ z / len(u)
    lam = np.linalg.eigvalsh(corr)
    lam = lam[lam > 1e-12]
    p = lam / lam.sum()
    return dict(
        active=np.flatnonzero(active).tolist(),
        correlation=corr.tolist(),
        effective_rank=float(np.exp(-p @ np.log(p))),
    )
