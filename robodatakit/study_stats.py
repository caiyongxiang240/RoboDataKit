"""Paired policy comparisons conditional on a fixed validation set and fixed scenes.

One independent replicate is a training seed. The sign-flip null requires
exchangeability of the two conditions within each independent seed pair.
The marginal bootstrap intervals do not adjust for the number of contrasts.
"""

from statistics import fmean

import numpy as np

from .audit import finite, natural

VARIANTS = ("full", "unclean", "lagged", "noisy", "random", "raw")
DOMAINS = ("in_domain", "shifted")
BOOTSTRAP_DRAWS = 10_000
MC_DRAWS = 100_000
RESAMPLING_SEED = 1400


def _batches(draws, n):
    # Keep the temporary index/sign matrices bounded for large studies.
    size = max(1, min(draws, 1_000_000 // n))
    for start in range(0, draws, size):
        yield min(draws - start, size)


def _interval(gaps, trials):
    """Resample complete training-seed pairs, keeping all their matched scenes."""
    n = len(gaps)
    rng = np.random.default_rng(RESAMPLING_SEED)
    means = []
    for batch in _batches(BOOTSTRAP_DRAWS, n):
        indices = rng.integers(n, size=(batch, n))
        means.append(gaps[indices].mean(axis=1) / trials)
    return np.quantile(np.concatenate(means), [0.025, 0.975]).tolist()


def _sign_flip(gaps):
    """Two-sided test using integer success-count differences to include exact ties."""
    n = len(gaps)
    observed = abs(gaps.sum())
    if n <= 16:
        sums = np.zeros(1, dtype=np.int64)
        for gap in gaps:
            sums = np.concatenate((sums + gap, sums - gap))
        return float(np.mean(np.abs(sums) >= observed)), "exact"

    rng = np.random.default_rng(np.random.SeedSequence(RESAMPLING_SEED, spawn_key=(1,)))
    extreme = 0
    for batch in _batches(MC_DRAWS, n):
        signs = 2 * rng.integers(2, size=(batch, n), dtype=np.int8) - 1
        extreme += int(np.count_nonzero(np.abs(signs @ gaps) >= observed))
    return (1 + extreme) / (1 + MC_DRAWS), "monte_carlo"


def _holm(values):
    """Step-down familywise adjustment, returned in the original contrast order."""
    adjusted = [None] * len(values)
    bound = 0.0
    for rank, index in enumerate(sorted(range(len(values)), key=values.__getitem__)):
        bound = max(bound, (len(values) - rank) * values[index])
        adjusted[index] = min(1.0, bound)
    return adjusted


def _scenes(records, scene_ids):
    if not isinstance(records, list) or len(records) != len(scene_ids):
        raise ValueError("expected one rollout per planned scene")
    outcomes = {}
    for record in records:
        scene = record.get("seed") if isinstance(record, dict) else None
        if not natural(scene) or scene not in scene_ids or scene in outcomes:
            raise ValueError("unexpected or repeated scene seed")
        if type(record.get("success")) is not bool:
            raise ValueError("expected a boolean success per scene")
        outcomes[scene] = record["success"]
    return np.array([outcomes[scene] for scene in scene_ids], dtype=bool)


def _index(runs, models, seeds, scene_ids):
    expected = {(m, v, s) for m in models for v in VARIANTS for s in seeds}
    lookup = {}
    for run in runs:
        if not isinstance(run, dict):
            raise ValueError("expected one record per training run")
        model, variant, seed = (run.get(k) for k in ("model", "variant", "seed"))
        key = (model, variant, seed)
        if model not in models or variant not in VARIANTS or not natural(seed) or key not in expected:
            raise ValueError("unexpected or repeated training run")
        expected.remove(key)
        metrics, rollout = run.get("metrics"), run.get("rollout")
        error = metrics.get("nmae") if isinstance(metrics, dict) else None
        if not finite(error) or error < 0:
            raise ValueError("expected nonnegative finite validation nmae")
        if not isinstance(rollout, dict) or set(rollout) != set(DOMAINS):
            raise ValueError("expected in_domain and shifted rollouts")
        lookup[key] = dict(nmae=error, **{d: _scenes(rollout[d], scene_ids) for d in DOMAINS})
    if expected:
        raise ValueError(f"missing {len(expected)} planned training runs")
    return lookup


def _pair(seed, reference, variant, domain):
    a, b = reference[domain], variant[domain]
    wins = int(np.count_nonzero(a & ~b))
    losses = int(np.count_nonzero(b & ~a))
    return dict(
        seed=seed,
        reference_rate=float(a.mean()),
        variant_rate=float(b.mean()),
        delta=(wins - losses) / len(a),
        wins=wins,
        losses=losses,
        ties=len(a) - wins - losses,
        reference_nmae=reference["nmae"],
        variant_nmae=variant["nmae"],
    )


def _compare(lookup, model, variant, domain, seeds, trials):
    paired = [_pair(s, lookup[model, "full", s], lookup[model, variant, s], domain) for s in seeds]
    primary = domain == "in_domain" and variant != "raw"
    # One common denominator permits exact sign flips on integer numerators.
    gaps = np.array([p["wins"] - p["losses"] for p in paired], dtype=np.int64)
    n = len(paired)
    p, method = _sign_flip(gaps) if primary and n > 1 else (None, None)
    summary = dict(
        model=model,
        variant=variant,
        domain=domain,
        primary=primary,
        n=n,
        delta=float(gaps.mean()) / trials,
        ci95=_interval(gaps, trials) if n > 1 else None,
        p=p,
        p_holm=None,
        method=method,
        per_seed=paired,
    )
    for field in ("wins", "losses", "ties"):
        summary[field] = sum(row[field] for row in paired)
    for field in ("reference_rate", "variant_rate", "reference_nmae", "variant_nmae"):
        summary[field] = fmean(row[field] for row in paired)
    return summary


def summarize(runs, plan):
    """Compare full minus each variant on the complete predeclared training grid.

    All rates, differences and interval bounds are fractions. Wins and losses
    count paired scene outcomes for descriptive inspection only. Inferential
    fields are null with one seed. Only the four single-factor comparisons per
    model on in-domain scenes belong to the planned family of primary tests.
    """
    if not isinstance(plan, dict):
        raise ValueError("expected a study plan")
    models, seeds, trials, first = (plan.get(k) for k in ("models", "seeds", "trials", "trial_seed"))
    if (
        not isinstance(models, (tuple, list))
        or not models
        or any(m not in ("act", "diffusion") for m in models)
        or len(set(models)) != len(models)
        or not isinstance(seeds, (tuple, list))
        or not seeds
        or not all(natural(s) for s in seeds)
        or len(set(seeds)) != len(seeds)
        or not natural(first)
        or not natural(trials)
        or not trials
    ):
        raise ValueError("expected distinct models and training seeds and a nonempty scene suite")
    lookup = _index(runs, models, seeds, range(first, first + trials))
    comparisons = [
        _compare(lookup, model, variant, domain, seeds, trials)
        for model in models
        for domain in DOMAINS
        for variant in VARIANTS[1:]
    ]
    primary = [row for row in comparisons if row["primary"]]
    if len(seeds) > 1:
        for row, p in zip(primary, _holm([row["p"] for row in primary])):
            row["p_holm"] = p
    return dict(
        seed_count=len(seeds),
        scene_count=trials,
        family_size=len(primary),
        bootstrap_draws=BOOTSTRAP_DRAWS,
        mc_draws=MC_DRAWS,
        resampling_seed=RESAMPLING_SEED,
        comparisons=comparisons,
    )
