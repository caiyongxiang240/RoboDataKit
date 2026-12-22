"""Paired MuJoCo trials. Policies receive RGB and measured joints with phase, never simulator truth."""

from __future__ import annotations

from base64 import b64encode
from io import BytesIO
from math import sqrt
from statistics import NormalDist

import numpy as np

from .grasp import HIGH, HORIZON, LOW, START, GraspEnv
from .vision_corpus import timed_state


def wilson(k, n):
    """Two-sided 95% Wilson score interval for one policy and one suite."""
    if type(k) is not int or type(n) is not int or not 0 <= k <= n or n < 1:
        raise ValueError("expected 0 <= integer successes <= positive integer trials")
    z = NormalDist().inv_cdf(0.975)
    p = k / n
    denominator = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denominator
    half = z * sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    return [0.0 if k == 0 else center - half, 1.0 if k == n else center + half]


def _png(rgb):
    from PIL import Image

    buf = BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return "data:image/png;base64," + b64encode(buf.getvalue()).decode("ascii")


def _episode(env, policy, seed, shifted, capture):
    q = env.reset(seed, shifted=shifted)
    learned = not isinstance(policy, str)
    if learned:
        policy.reset()
    example = None
    if capture:
        example = dict(
            seed=seed, images=[], heights=[], bilateral=[], held=[], actions=[], raw_actions=[]
        )
    # The first observation precedes the first action. A recorded image at
    # index t shows the *result* of action t, also used as input at t+1.
    rgb = env.observe() if learned else None
    max_height = -float("inf")
    ever_bilateral = False
    for t in range(HORIZON):
        if learned:
            action = policy(timed_state(q, t), rgb)
        else:
            action = env.expert()
            if policy == "open":
                action[3] = START[3]
        q, info = env.step(action)
        max_height = max(max_height, info["height"])
        # A brief two-pad contact can be lost within one 100 ms control interval.
        ever_bilateral |= info["bilateral"] or info["lost"]
        if capture or (learned and t + 1 < HORIZON):
            rgb = env.observe()
        if capture:
            example["images"].append([_png(view) for view in rgb])
            example["heights"].append(info["height"])
            example["bilateral"].append(info["bilateral"])
            example["held"].append(info["held"])
            example["actions"].append(np.clip(action, LOW, HIGH).tolist())
            example["raw_actions"].append(np.asarray(action, dtype=float).tolist())
    if capture:
        example["success"] = info["success"]
    return dict(
        seed=seed,
        success=info["success"],
        max_height=max_height,
        final_height=info["height"],
        held=info["held"],
        lost=info["lost"],
        ever_bilateral=ever_bilateral,
    ), example


def evaluate_grasp(policy, *, size=64, trials=20, seed=2_000_000):
    """Evaluate fresh scenes with fixed IDs, independently in each object-placement domain.

    Pass a callable with reset() and __call__(state_with_phase, rgb_views), or
    'expert' or 'open'. Each captures exactly the first trial for inspection.
    Reported actions are the clipped targets, with raw proposals saved alongside.
    Wilson intervals quantify scene variation for this fixed policy.
    """
    if type(seed) is not int or seed < 1_000_000:
        raise ValueError("use a held-out seed >= 1000000 to avoid demonstration overlap")
    if type(trials) is not int or trials < 1:
        raise ValueError("trials must be a positive integer per suite")
    if isinstance(policy, str):
        if policy not in ("expert", "open"):
            raise ValueError("control must be 'expert' or 'open'")
    elif not callable(policy) or not callable(getattr(policy, "reset", None)):
        raise ValueError("expected a callable visual policy with reset()")
    results = {}
    with GraspEnv(size) as env:
        for domain, shifted in (("in_domain", False), ("shifted", True)):
            records = []
            for i in range(trials):
                record, example = _episode(env, policy, seed + i, shifted, capture=i == 0)
                records.append(record)
                if i == 0:
                    first = example
            k = sum(r["success"] for r in records)
            results[domain] = dict(
                successes=k,
                trials=trials,
                rate=k / trials,
                ci95=wilson(k, trials),
                records=records,
                example=first,
            )
    return results
