"""Paired perturbations on training copies of the fixed-horizon grasp demonstrations."""

import hashlib

import numpy as np

from .audit import natural
from .curate_select import select_subset
from .grasp import HORIZON
from .study_stats import VARIANTS
from .vision_corpus import Corpus

CLOSE = (10, 11, 12)  # Commands closing the jaw in GraspEnv.expert(), zero based.
CHUNK = 4
SPIKE_M = 0.075
THRESHOLD_M = 0.050


def validate_plan(plan, data=None):
    keys = {
        "title",
        "models",
        "seeds",
        "trials",
        "trial_seed",
        "budget",
        "steps",
        "batch_size",
        "warmup",
        "lag",
        "label_shift",
    }
    if not isinstance(plan, dict) or plan.keys() != keys:
        raise ValueError(f"study plan requires exactly {sorted(keys)}")
    if not isinstance(plan["title"], str) or not plan["title"].strip():
        raise ValueError("provide a study title")
    models, seeds = plan["models"], plan["seeds"]
    if (
        not isinstance(models, list)
        or not models
        or any(m not in ("act", "diffusion") for m in models)
        or len(set(models)) != len(models)
    ):
        raise ValueError("unique models from act and diffusion required")
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(not natural(s) or s >= 2**31 for s in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("unique training seeds in [0, 2**31) required")
    if any(not natural(plan[k]) or not 0 < plan[k] < 2**31 for k in keys - {"title", "models", "seeds"}):
        raise ValueError("counts, perturbations and scene seeds must be positive integers")
    if (
        plan["trial_seed"] < 1_000_000
        or plan["batch_size"] % 2
        or (data is not None and plan["budget"] >= len(data.train))
        or plan["lag"] >= HORIZON
        or CLOSE[-1] + plan["label_shift"] + CHUNK > HORIZON
    ):
        raise ValueError(
            "check held-out scenes, even batch, budget below pool size, lag and label shift"
        )
    if data is None:
        return plan
    if data.meta["kind"] != "grasp" or any(
        ep["u"].shape != (HORIZON, 4) for ep in data.train + data.validation
    ):
        raise ValueError("use a complete grasp-demo corpus")
    if any(
        not natural(i) or i >= 1_000_000 for i in data.meta["train_ids"] + data.meta["validation_ids"]
    ):
        raise ValueError("demonstration seeds must be below 1000000")
    from .grasp import LOW, HIGH

    if not np.allclose(data.meta["scale"], HIGH - LOW):
        raise ValueError("use the original grasp command ranges")
    for ep in data.train:
        starts = np.flatnonzero(np.diff(ep["u"][:, 3]) < -1e-5) + 1
        if starts.tolist() != list(CLOSE):
            raise ValueError("training jaw commands do not match the scripted closure annotations")
    return plan


def repair_spikes(q):
    """Interpolate a one-frame X glitch using only its measured neighbours."""
    result = q.copy()
    x = q[:, 0]
    left = x[1:-1] - x[:-2]
    right = x[1:-1] - x[2:]
    hits = (
        np.flatnonzero((np.abs(left) > THRESHOLD_M) & (np.abs(right) > THRESHOLD_M) & (left * right > 0))
        + 1
    )
    result[hits, 0] = (x[hits - 1] + x[hits + 1]) / 2
    return result, hits.tolist()


def _subset(data, budget, seed, random):
    ids = data.meta["train_ids"]
    xy = np.asarray([e["u"][CLOSE[0], :2] for e in data.train], dtype=float)
    if random:
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(14,)))
        selected = sorted(rng.choice(len(ids), budget, replace=False).tolist())
    else:
        # With constant quality the existing farthest-first selector starts at the lowest ID.
        flat = [0] * len(ids)
        chosen = set(select_subset(ids, xy, flat, flat, flat, budget, "kcenter")["ids"])
        selected = [i for i, source in enumerate(ids) if source in chosen]
    nearest = np.full(len(ids), np.inf)
    for i in selected:
        nearest = np.minimum(nearest, np.linalg.norm(xy - xy[i], axis=1))
    return selected, float(nearest.max())


def camera_rows(lag, corrected):
    """Capture and record clocks in integer ticks. Front pad only inside this episode."""
    tick = np.arange(HORIZON)
    recorded = tick + lag
    clock = recorded - lag if corrected else recorded
    return np.maximum(0, np.searchsorted(clock, tick, side="right") - 1)


def treatment(data, plan, seed, variant):
    if variant not in VARIANTS:
        raise ValueError("unknown ablation")
    dirty = variant in ("unclean", "raw")
    lagged = variant in ("lagged", "raw")
    noisy = variant in ("noisy", "raw")
    random = variant in ("random", "raw")
    rows = camera_rows(plan["lag"], not lagged)
    selected, radius = _subset(data, plan["budget"], seed, random)
    ids = [data.meta["train_ids"][i] for i in selected]
    episodes = []
    spikes = []
    for i, source in zip(selected, ids):
        ep = data.train[i]
        # Fixed per source, independent of selection order, optimizer and treatment.
        rng = np.random.default_rng(np.random.SeedSequence(source, spawn_key=(140,)))
        frame = int(rng.integers(6, 18))
        q = ep["q"].copy()
        q[frame, 0] += float(rng.choice([-SPIKE_M, SPIKE_M]))
        repaired, hits = repair_spikes(q)
        new_q = q if dirty else repaired
        spikes.append(
            dict(
                episode=source,
                frame=frame,
                hits=hits,
                residual_m=float(np.abs(new_q[:, 0] - ep["q"][:, 0]).max()),
            )
        )
        episodes.append(dict(q=new_q, u=ep["u"].copy()))
    indices = (np.asarray(selected)[:, None] * HORIZON + rows).ravel()
    subset = Corpus(
        dict(data.meta, train_ids=ids), episodes, data.validation, data.images[indices], data.val_images
    )
    subset.validate()
    shift = plan["label_shift"] if noisy else 0
    # These are phase labels for sampling, separate from the controller's elapsed time.
    priority = [i + shift for i in CLOSE]

    def fingerprint(array):
        return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()

    info = dict(
        variant=variant,
        train_ids=ids,
        radius_m=radius,
        spikes=spikes,
        camera_rows=rows.tolist(),
        priority=priority,
        state_sha256=fingerprint(np.concatenate([e["q"] for e in episodes])),
        images_sha256=fingerprint(subset.images),
        action_sha256=fingerprint(np.concatenate([e["u"] for e in episodes])),
    )
    return subset, info
