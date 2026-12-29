"""Refit a history classifier from development evidence and freeze a challenger on validation."""

from __future__ import annotations

from copy import deepcopy

from .batch_store import digest
from .bench_analysis import tally
from .bench_engine import score, simulate
from .bench_plan import jobs_for, validate
from .bench_runs import audit, schedule
from .mining_review import simulation_review, validate as validate_review
from .mining_runs import publish, read, write
from .mining_scene import encode_policy, restore
from .mining_train import ARMS, candidates, reviewed
from .vision_corpus import read_corpus


def _rank(result):
    return (
        result["wrong_commands"]
        + result["departure_stops"]
        + result["wrong_person"]
        + result["false_stops"],
        -result["verified"],
        -result["departure_searches"],
    )


def fit(dataset, collection, output, *, review=None, simulate_review=False, **backend):
    """Publish the selected weights and a complete manifest. No test job enters this operation."""
    if (review is None) != simulate_review:
        raise ValueError("choose one review source")
    plan, artifacts, traces = audit(collection, replay=True, development=True)
    if not any(case["split"] == "validation" for case in plan["cases"]):
        raise ValueError("selection requires a validation partition")
    batch = artifacts["batch"]
    decisions = simulation_review(batch) if simulate_review else read(review)
    accepted = validate_review(batch, decisions, simulated=simulate_review)
    hard = reviewed(batch, traces, accepted)
    corpus = read_corpus(dataset)
    baseline = plan["policies"]["baseline"]
    checkpoints = {m["seed"]: m for m in baseline["models"]}
    active = [checkpoints[s] for s in plan["seeds"]]
    if any(spec["mode"] != "history" or spec["corpus"] != corpus.digest for spec in active):
        raise ValueError("training requires history checkpoints from the supplied corpus")
    initial = [("baseline", restore(spec)) for spec in active]
    with publish(output) as root:
        write(root / "review.json", decisions)
        models = candidates(corpus, initial, hard)
        training = [model.report for arm, model in models if arm != "baseline"]
        write(root / "training.json", training)
        options = {}
        for arm in ARMS:
            proposed = deepcopy(plan)
            proposed["policies"] = dict(
                baseline=dict(name=baseline["name"], models=active),
                candidate=dict(
                    name=arm.capitalize(),
                    models=[encode_policy(m) for label, m in models if label == arm],
                ),
            )
            validate(proposed)
            options[arm] = proposed
        jobs = []
        for arm, proposed in options.items():
            jobs.extend(
                dict(job, arm=arm)
                for job in jobs_for(proposed, splits=("validation",), arms=("candidate",))
            )
        seconds = plan["recovery_s"]
        remote, metrics = schedule(jobs, seconds, **backend)
        rows = []
        for i, job in enumerate(jobs):
            stats = score(simulate(job), seconds) if remote is None else remote[i]["score"]
            rows.append(
                dict(
                    arm=job["arm"],
                    id=job["id"],
                    seed=job["policy"]["seed"],
                    key=digest(job),
                    score=stats,
                )
            )
        write(root / "validation.json", rows)
        write(root / "metrics.json", metrics)
        results = {arm: tally([r["score"] for r in rows if r["arm"] == arm]) for arm in ARMS}
        best = min(ARMS, key=lambda a: _rank(results[a]))
        selection = dict(
            format="robodatakit.benchmark.selection/1",
            selected=best,
            origin=decisions["origin"],
            batch=batch["batch"],
            review=digest(decisions),
            training=digest(training),
            validation=digest(rows),
            retained=len(hard),
            results=results,
            manifest=digest(options[best]),
        )
        write(root / "selection.json", selection)
        write(root / "benchmark.json", options[best])
    return selection
