"""Dataset distribution and trajectory diversity, independent of video decoding."""

from collections import Counter
from pathlib import Path

import numpy as np

from .audit import finite, natural
from .clean_tables import source_tasks
from .distribution_stats import action_geometry, channel_summary, statistics, task_summary
from .diversity import analyze_diversity
from .quality_data import inspect_rows, manifest, read_shards
from .reports import write_standalone
from .workspace import workspace_summary

DEFAULTS = dict(
    bins=24,
    saturation_margin=0.02,
    length_steps=32,
    pca_variance=0.95,
    umap=True,
    neighbors=10,
    min_dist=0.15,
    k_max=8,
    min_silhouette=0.2,
    seed=42,
    tolerance=0.2,
    workspace=None,
)


def settings(config):
    if config is None:
        config = {}
    if not isinstance(config, dict):
        raise ValueError("analysis config must be a JSON object")
    unknown = (
        set(config) - set(DEFAULTS) - {"joint_units", "joint_limits", "action_units", "action_limits"}
    )
    if unknown:
        raise ValueError(f"unknown analysis settings {sorted(unknown)}")
    cfg = {**DEFAULTS, **config}
    for k, lo, hi in [
        ("bins", 2, 512),
        ("length_steps", 2, 2048),
        ("k_max", 2, 50),
        ("neighbors", 2, 500),
        ("seed", 0, 2**32 - 1),
    ]:
        if not natural(cfg[k]) or not lo <= cfg[k] <= hi:
            raise ValueError(f"{k} must be an integer in [{lo},{hi}]")
    for k, hi in [
        ("saturation_margin", 0.5),
        ("pca_variance", 1),
        ("min_dist", 1),
        ("min_silhouette", 1),
        ("tolerance", 1),
    ]:
        if not finite(cfg[k]) or not 0 <= cfg[k] <= hi:
            raise ValueError(f"{k} must be between 0 and {hi}")
    if cfg["pca_variance"] == 0 or cfg["saturation_margin"] == 0.5 or not isinstance(cfg["umap"], bool):
        raise ValueError("expected pca_variance > 0, saturation_margin < 0.5 and boolean umap")
    return cfg


def _read(root, selected, cfg):
    tol = cfg["tolerance"]
    info, meta, files = manifest(root, tol)
    ids = sorted(meta) if selected is None else list(selected)
    if not ids or not all(natural(i) and i in meta for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("choose distinct, existing episodes")
    catalog = source_tasks(root)
    total = info.get("total_tasks")
    if total is not None and (
        not natural(total) or not total or (catalog and set(catalog) != set(range(total)))
    ):
        raise ValueError("task dictionary conflicts with total_tasks")
    episodes, excluded = [], []
    for i, rows, error in read_shards(root, info, files, sorted(ids)):
        valid, times, _, audit = inspect_rows(rows, info, meta[i], tol, error)
        if error or audit["invalid"] or audit["extra"] or audit["jitter"] or len(times) < 2:
            excluded.append(
                dict(
                    episode=i,
                    reason=error
                    or (
                        "Fewer than two frames" if len(times) < 2 else "Incomplete frames or timestamps"
                    ),
                    audit=audit,
                )
            )
            continue
        counts = Counter(r["task_index"] for r in valid)
        if catalog and set(counts) - catalog.keys():
            raise ValueError(f"episode {i} has unmapped task indices")
        primary = min(counts, key=lambda k: (-counts[k], k))
        episodes.append(
            dict(
                episode=i,
                counts=counts,
                primary=primary,
                t=np.asarray(times, float),
                q=np.array([r["observation.state"] for r in valid], dtype=float),
                u=np.array([r["action"] for r in valid], dtype=float),
            )
        )
    if not episodes:
        raise ValueError("no analyzable episodes; run 'check' and verify the sampling clock")
    if not catalog:
        observed = {t for ep in episodes for t in ep["counts"]}
        keys = range(total) if total else sorted(observed)
        catalog = {t: f"Task {t}" for t in keys}
        if len(catalog) == 1:
            labels = {
                t
                for ep in episodes
                for t in (meta[ep["episode"]].get("tasks") or [])
                if isinstance(t, str)
            }
            if len(labels) == 1:
                catalog[next(iter(catalog))] = next(iter(labels))
    return info, catalog, sorted(episodes, key=lambda x: x["episode"]), excluded


def analyze_dataset(root, config=None, *, episodes=None, title=None, note=""):
    cfg = settings(config)
    info, catalog, data, excluded = _read(Path(root), episodes, cfg)
    records = [
        dict(
            episode=e["episode"],
            frames=len(e["t"]),
            seconds=float(e["t"][-1] - e["t"][0]),
            task_id=e["primary"],
            task=catalog[e["primary"]],
            task_frames={str(k): v for k, v in sorted(e["counts"].items())},
            cluster=None,
            pca=None,
            umap=None,
            distance=None,
        )
        for e in data
    ]
    joints = channel_summary(data, "q", info["features"]["observation.state"], cfg)
    actions = channel_summary(data, "u", info["features"]["action"], cfg)
    length = {k: statistics([r[k] for r in records], cfg["bins"]) for k in ("frames", "seconds")}
    summary = dict(
        episodes=len(data),
        frames=sum(r["frames"] for r in records),
        excluded=len(excluded),
        axes=len(joints),
        actions=len(actions),
    )
    return dict(
        version="0.7.0",
        title=title or "Distributions and diversity",
        note=note,
        fps=info["fps"],
        summary=summary,
        excluded=excluded,
        config=cfg,
        tasks=task_summary(data, catalog),
        length=length,
        joints=joints,
        actions=actions,
        action_geometry=action_geometry(data),
        workspace=workspace_summary(data, cfg["workspace"]),
        diversity=analyze_diversity(data, records, cfg),
        episodes=records,
    )


def write_distribution(report, root, *, json_path=None, html_path=None):
    write_standalone(report, root, json_path, html_path, "distribution.html", "___DISTRIBUTION_JSON___")
