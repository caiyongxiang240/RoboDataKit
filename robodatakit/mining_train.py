"""Isolate sample choice, target correction and exposure in paired continuation runs."""

from __future__ import annotations

from itertools import product
import numpy as np

from .batch_store import digest
from .memory_cpu import Activity, _BATCH, _LR, _examples, _train
from .mining_review import example
from .mining_scene import SCENES, encode_policy, sessions
from .scenario import ACTIONS
from .vision_corpus import _digest

ARMS = ("random", "hard", "corrected", "resampled")
POOL = 256
UPDATES = 64
QUOTA = 16


def _one_hot(label):
    return np.array([int(label == a) for a in ACTIONS], dtype=np.float32)


def reviewed(batch, traces, accepted):
    """Only the reviewer can supply a new target. Images and states come from the source."""
    rows = []
    for item in batch["events"]:
        if item["id"] not in accepted:
            continue
        run = traces[item["key"]]
        index = item["frame"]
        if run["key"] != item["key"] or run["frames"][index]["proposal"] != item["proposal"]:
            raise ValueError("decision does not match its source")
        rows.append(
            dict(
                id=item["id"],
                x=example(run, index),
                original=item["proposal"],
                label=accepted[item["id"]],
            )
        )
    if not 1 <= len(rows) <= POOL:
        raise ValueError("retain between one and 256 distinct examples")
    return rows


def continue_training(base, train, hard):
    """Use one draw plan for all four arms. Every arm starts with fresh optimizer moments."""
    x, y = train
    if len(x) < POOL or not 1 <= len(hard) <= POOL:
        raise ValueError("expected at least 256 training windows and a nonempty review")
    seed = base.report["seed"]
    rng = np.random.default_rng([seed, 29])
    sample = rng.choice(len(x), POOL, replace=False)
    uniform = rng.integers(POOL, size=(UPDATES, _BATCH), dtype=np.int64)
    concentrated = uniform.copy()
    n = len(hard)
    concentrated[:, :QUOTA] = rng.integers(n, size=(UPDATES, QUOTA))
    for arm in ARMS:
        inputs, labels = x[sample].copy(), y[sample].copy()
        if arm != "random":
            inputs[:n] = np.stack([r["x"] for r in hard])
            field = "original" if arm == "hard" else "label"
            labels[:n] = np.stack([_one_hot(r[field]) for r in hard])
        batches = concentrated if arm == "resampled" else uniform
        weights = {k: v.copy() for k, v in base.weights.items()}
        initial = _digest(weights)
        _train(inputs, labels, weights, batches)
        record = dict(
            arm=arm,
            seed=seed,
            corpus=base.report["corpus"],
            steps=UPDATES,
            lr=_LR,
            batch_size=_BATCH,
            pool_size=POOL,
            initial=initial,
            weights_sha256=_digest(weights),
            inputs_sha256=_digest({"x": inputs}),
            labels_sha256=_digest({"y": labels}),
            batches_sha256=_digest({"draws": batches}),
            hard_draws=int((batches < n).sum()) if arm != "random" else 0,
            events=[r["id"] for r in hard] if arm != "random" else [],
            background=sample[n if arm != "random" else 0 :].tolist(),
        )
        yield arm, Activity("history", weights, record)


def candidates(corpus, models, hard):
    train = _examples(corpus, "train", "history")
    return models + [pair for _, base in models for pair in continue_training(base, train, hard)]


def counts(rows):
    """Pool correct returns over loss events and score departures independently."""
    groups = {}
    for row in rows:
        groups.setdefault((row["arm"], row["seed"]), []).append(row["score"])
    totals = []
    for (arm, seed), group in groups.items():
        positive = [r for r in group if not r["departure"]]
        negative = [r for r in group if r["departure"]]
        totals.append(
            dict(
                arm=arm,
                seed=seed,
                trials=len(positive),
                verified=sum(r["outcome"] == "verified" for r in positive),
                timeouts=sum(r["outcome"] == "timeout" for r in positive),
                wrong_person=sum(r["outcome"] == "wrong_person" for r in positive),
                false_stop=sum(r["outcome"] == "false_stop" for r in positive),
                wrong_commands=sum(r["wrong_commands"] for r in group),
                losses=sum(r["losses"] for r in positive),
                recovered=sum(r["recovered"] for r in positive),
                departures=len(negative),
                departure_stops=sum(r["outcome"] != "timeout" for r in negative),
                departure_searches=sum(r["first_search"] is not None for r in negative),
            )
        )
    return totals


def select(rows):
    """Rank training conditions on validation only, without selecting a favorable seed."""
    expected = set(
        product(
            {r["seed"] for r in rows},
            ("baseline", *ARMS),
            [s["session"] for s in sessions("validation")],
            SCENES,
        )
    )
    keys = {(r["seed"], r["arm"], r["session"], r["scene"]) for r in rows}
    if not rows or keys != expected or len(keys) != len(rows):
        raise ValueError("selection requires the complete validation split")
    groups = counts(rows)

    def priority(arm):
        group = [g for g in groups if g["arm"] == arm]
        return (
            sum(
                g["wrong_commands"] + g["departure_stops"] + g["false_stop"] + g["wrong_person"]
                for g in group
            ),
            -sum(g["verified"] for g in group),
            -sum(g["departure_searches"] for g in group),
        )

    return min(ARMS, key=priority)


def lock(models, validation):
    chosen = select(validation)
    finalists = [(arm, p) for arm, p in models if arm in ("baseline", chosen)]
    decision = dict(
        selected=chosen,
        validation=digest(validation),
        order=list(ARMS),
        checkpoints=[
            dict(arm=arm, seed=p.report["seed"], model=digest(encode_policy(p))) for arm, p in finalists
        ],
    )
    return decision, finalists


def paired(rows, selected):
    """Flip signs for entire path groups so repeated seeds never inflate the sample size."""

    def outcomes(arm):
        return {
            (r["session"], r["scene"], r["seed"]): int(r["score"]["outcome"] == "verified")
            for r in rows
            if r["arm"] == arm and not r["score"]["departure"]
        }

    before, after = outcomes("baseline"), outcomes(selected)
    if (
        not before
        or before.keys() != after.keys()
        or len(before) * 2 != sum(not r["score"]["departure"] for r in rows)
    ):
        raise ValueError("incomplete or repeated evaluation pairs")
    groups = {}
    for k in before:
        groups[k[0]] = groups.get(k[0], 0) + after[k] - before[k]
    nonzero = [d for d in groups.values() if d]
    extreme = sum(abs(sum(x)) >= abs(sum(nonzero)) for x in product(*[(d, -d) for d in nonzero]))
    return dict(
        pairs=len(before),
        gains=sum(after[k] > before[k] for k in before),
        regressions=sum(after[k] < before[k] for k in before),
        group_deltas=groups,
        delta_pp=round(100 * sum(nonzero) / len(before), 3),
        sign_flip_p=extreme / 2 ** len(nonzero),
    )
