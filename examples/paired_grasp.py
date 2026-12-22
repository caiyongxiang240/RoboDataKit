"""Compare state, top-view and two-view ACT on the same simulated trials.

Run python examples/paired_grasp.py lab-grasp > paired.json. The snapshot,
visual encoder seed and evaluation scenes are fixed. Each training seed
changes the policy initialization and replay RNG. Summaries use training
seeds as replicates, never counting a repeated scene as a new scene.
"""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

from robodatakit.visual import run_visual

SEEDS = (42, 43, 44)
LABELS = ("state", "single", "dual")
DOMAINS = ("in_domain", "shifted")
PAIRS = (("single", "state"), ("dual", "state"), ("dual", "single"))


def _stats(values):
    return dict(mean=mean(values), sd=stdev(values))


def _paired(runs, scene_ids, domain):
    outcomes = {}
    for label in LABELS:
        records = runs[label]["rollout"][domain]["records"]
        if [r["seed"] for r in records] != scene_ids:
            raise ValueError("scene IDs differ, cannot compute paired outcomes")
        outcomes[label] = [r["success"] for r in records]
    scenes = [
        dict(seed=scene, **{label: outcomes[label][i] for label in LABELS})
        for i, scene in enumerate(scene_ids)
    ]
    rates = {label: mean(results) for label, results in outcomes.items()}
    comparisons = {}
    for a, b in PAIRS:
        wins = sum(row[a] and not row[b] for row in scenes)
        losses = sum(row[b] and not row[a] for row in scenes)
        comparisons[f"{a}_vs_{b}"] = dict(
            wins=wins,
            losses=losses,
            ties=len(scenes) - wins - losses,
            rate_difference=(wins - losses) / len(scenes),
        )
    return dict(scenes=scenes, rates=rates, comparisons=comparisons)


def study(root):
    plan = json.loads(Path(__file__).with_name("vision_grasp.json").read_text(encoding="utf-8"))
    # Group by variant for reuse of frozen features across the three policy seeds.
    plan["cases"] = [
        {**case, "seed": seed, "encoder_seed": 13} for case in plan["cases"][:3] for seed in SEEDS
    ]
    with TemporaryDirectory() as tmp:
        report = run_visual(root, Path(tmp) / "runs", plan)
    scene_ids = list(range(report["trial_seed"], report["trial_seed"] + report["trials"]))
    per_seed = []
    for i, seed in enumerate(SEEDS):
        runs = dict(zip(LABELS, report["runs"][i :: len(SEEDS)]))
        if any(r["config"]["seed"] != seed or r["config"]["model"] != "act" for r in runs.values()):
            raise ValueError("expected grouped ACT runs")
        if [r["config"]["views"] for r in runs.values()] != [[], [0], [0, 1]]:
            raise ValueError("first three cases must be state, top and two-view")
        per_seed.append(
            dict(
                seed=seed,
                offline={k: r["metrics"] for k, r in runs.items()},
                **{domain: _paired(runs, scene_ids, domain) for domain in DOMAINS},
            )
        )
    summary = {}
    for domain in DOMAINS:
        summary[domain] = dict(
            rates={k: _stats([row[domain]["rates"][k] for row in per_seed]) for k in LABELS},
            rate_differences={
                k: _stats([row[domain]["comparisons"][k]["rate_difference"] for row in per_seed])
                for k in per_seed[0][domain]["comparisons"]
            },
        )
    return dict(
        seeds=SEEDS,
        encoder_seed=13,
        scene_ids=scene_ids,
        trials=report["trials"],
        digest=report["digest"],
        cameras=report["meta"]["cameras"],
        environment=report["environment"],
        plan=plan,
        summary=summary,
        per_seed=per_seed,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    print(json.dumps(study(parser.parse_args().dataset), ensure_ascii=False, allow_nan=False, indent=2))
