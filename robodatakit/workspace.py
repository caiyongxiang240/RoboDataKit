"""Sampled tool-point occupancy in a fixed, metric, axis-aligned reference grid.

Supply either measured XYZ columns or calibrated standard revolute DH links.
No assumption about units, encoder zero or joint order is inferred from names.
"""

from collections import Counter
import math

import numpy as np

from .audit import finite, natural


def _triple(value, name, valid=finite):
    if not isinstance(value, (list, tuple)) or len(value) != 3 or not all(map(valid, value)):
        raise ValueError(f"workspace.{name} must have three valid components")
    return value


def _source(config):
    if not isinstance(config, dict) or config.get("source") not in ("xyz", "dh"):
        raise ValueError("workspace.source must be xyz or dh")
    fields = {"source", "frame", "lower", "upper", "bins", "mask"}
    if config["source"] == "xyz":
        fields.update(("columns", "scale"))
        cols = _triple(config.get("columns"), "columns", natural)
        if len(set(cols)) != 3 or not finite(config.get("scale")) or config["scale"] <= 0:
            raise ValueError("xyz needs distinct columns and a positive scale in metres per unit")
        axes = list(cols)
    else:
        fields.update(("links", "tool"))
        links = config.get("links")
        if not isinstance(links, list) or not links:
            raise ValueError("workspace.links requires a calibrated DH chain")
        axes = []
        for link in links:
            if (
                not isinstance(link, dict)
                or set(link) != {"axis", "scale", "offset", "a", "d", "alpha"}
                or not natural(link["axis"])
                or not all(map(finite, link.values()))
                or link["scale"] == 0
                or link["axis"] in axes
            ):
                raise ValueError(
                    "DH links need a unique state axis, nonzero scale, offset, a, d and alpha"
                )
            axes.append(link["axis"])
        _triple(config.get("tool", [0, 0, 0]), "tool")
    if config.keys() - fields:
        raise ValueError("unexpected workspace options")
    return axes


def _forward_kinematics(q, links, tool):
    """Standard DH: Rz(theta) Tz(d) Tx(a) Rx(alpha), then local tool translation."""
    transform = np.broadcast_to(np.eye(4), (len(q), 4, 4))
    for link in links:
        theta = link["scale"] * q[:, link["axis"]] + link["offset"]
        c, s = np.cos(theta), np.sin(theta)
        ca, sa = math.cos(link["alpha"]), math.sin(link["alpha"])
        a = link["a"]
        joint = np.zeros_like(transform)
        joint[:, 0, 0], joint[:, 0, 1], joint[:, 0, 2], joint[:, 0, 3] = c, -s * ca, s * sa, a * c
        joint[:, 1, 0], joint[:, 1, 1], joint[:, 1, 2], joint[:, 1, 3] = s, c * ca, -c * sa, a * s
        joint[:, 2, :] = (0.0, sa, ca, link["d"])
        joint[:, 3, 3] = 1.0
        transform = transform @ joint
    return transform[:, :3, :3] @ np.asarray(tool, dtype=np.float64) + transform[:, :3, 3]


def positions(q, config):
    """Return one XYZ point (metres) per row, in the configured reference frame."""
    axes = _source(config)
    q = np.asarray(q)
    if q.ndim != 2 or max(axes) >= q.shape[1] or q.dtype.kind not in "iuf" or not np.isfinite(q).all():
        raise ValueError("expected a finite state matrix with the configured workspace axes")
    q = q.astype(np.float64, copy=False)
    with np.errstate(over="ignore", invalid="ignore"):
        if config["source"] == "xyz":
            xyz = q[:, axes] * config["scale"]
        else:
            xyz = _forward_kinematics(q, config["links"], config.get("tool", [0.0, 0.0, 0.0]))
    if not np.isfinite(xyz).all():
        raise ValueError("non-finite workspace positions")
    return xyz


def _grid(config):
    if not isinstance(config.get("frame"), str) or not config["frame"].strip():
        raise ValueError("workspace.frame must identify the metric coordinate frame")
    lo, hi = [np.asarray(_triple(config.get(k), k), dtype=np.float64) for k in ("lower", "upper")]
    bins = _triple(config.get("bins"), "bins", natural)
    with np.errstate(over="ignore"):
        span = hi - lo
    if not np.isfinite(span).all() or np.any(span <= 0) or min(bins) < 1 or math.prod(bins) > 2**53 - 1:
        raise ValueError(
            "workspace needs increasing bounds and positive, exactly representable bin counts"
        )
    mask = None
    if config.get("mask") is not None:
        if not isinstance(config["mask"], list) or not config["mask"]:
            raise ValueError("workspace.mask must contain at least one reachable voxel")
        mask = set()
        for point in config["mask"]:
            idx = tuple(_triple(point, "mask entry", natural))
            if idx in mask or any(v >= bound for v, bound in zip(idx, bins)):
                raise ValueError("workspace.mask entries must be distinct and in bounds")
            mask.add(idx)
    return lo, hi, list(bins), mask


def workspace_summary(episodes, config=None):
    """Count unique occupied voxels across all samples. Keep outliers separate.

    All interior bins are [left, right). The box's exact maximum is included.
    With a mask, 'inside' counts accepted hits only. The three point counts
    inside, outside and outside_mask partition every sampled trajectory.
    """
    if config is None:
        return dict(
            available=False,
            reason="Define a reference grid and supply end-effector coordinates or calibrated forward kinematics.",
        )
    _source(config)
    lo, hi, bins, mask = _grid(config)
    eligible = math.prod(bins) if mask is None else len(mask)
    episodes_out, occupied, ids = [], Counter(), set()
    for episode in episodes:
        ep = episode["episode"]
        if not natural(ep) or ep in ids:
            raise ValueError("expected distinct nonnegative episode IDs")
        ids.add(ep)
        xyz = positions(episode["q"], config)
        if not len(xyz):
            raise ValueError("empty trajectory in workspace input")
        in_box = ((xyz >= lo) & (xyz <= hi)).all(axis=1)
        scaled = (xyz[in_box] - lo) / (hi - lo) * bins
        index = np.minimum(np.floor(scaled).astype(np.int64), np.asarray(bins) - 1)
        hits = Counter(map(tuple, index.tolist()))
        if mask is not None:
            hits = Counter({k: v for k, v in hits.items() if k in mask})
        inside = sum(hits.values())
        occupied.update(hits)
        # Only the path preview is sampled. Counts always use the entire sequence.
        preview = np.linspace(0, len(xyz) - 1, min(80, len(xyz)), dtype=int)
        episodes_out.append(
            dict(
                episode=ep,
                occupied=len(hits),
                coverage=len(hits) / eligible,
                inside=inside,
                outside=len(xyz) - len(index),
                outside_mask=len(index) - inside,
                path=xyz[preview].tolist(),
            )
        )
    if not episodes_out:
        return dict(available=False, reason="No valid episodes for workspace analysis.")
    counts = {k: sum(row[k] for row in episodes_out) for k in ("inside", "outside", "outside_mask")}
    return dict(
        available=True,
        source=config["source"],
        frame=config["frame"],
        lower=lo.tolist(),
        upper=hi.tolist(),
        bins=bins,
        mask=None if mask is None else list(map(list, sorted(mask))),
        occupied=len(occupied),
        eligible=eligible,
        coverage=len(occupied) / eligible,
        voxels=[[*key, hits] for key, hits in sorted(occupied.items())],
        by_episode=episodes_out,
        **counts,
    )
