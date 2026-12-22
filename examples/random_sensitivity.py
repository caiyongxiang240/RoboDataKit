"""Vary the random subset while holding optimization and rollout seeds paired."""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import mean, stdev
import tempfile

from robodatakit.training import benchmark


def study(dataset):
    records = []
    with tempfile.TemporaryDirectory() as tmp:
        for seed in range(100, 110):
            plan = dict(
                common=dict(selection_seed=seed, rollout=True, budget=8),
                cases=[dict(method="random")],
                seeds=[42, 43, 44],
            )
            runs = benchmark(dataset, Path(tmp) / str(seed), plan)["runs"]
            if not all(r["train_ids"] == runs[0]["train_ids"] for r in runs):
                raise ValueError("expected a fixed subset within each block")
            rates = [r["rollout"]["shifted"]["rate"] for r in runs]
            records.append(
                dict(
                    selection_seed=seed,
                    train_ids=runs[0]["train_ids"],
                    seeds=[r["seed"] for r in runs],
                    rates=rates,
                    mean_rate=mean(rates),
                )
            )
    values = [row["mean_rate"] for row in records]
    return dict(
        mean=mean(values),
        sd_between_subsets=stdev(values),
        minimum=min(values),
        maximum=max(values),
        records=records,
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("dataset", type=Path)
    print(json.dumps(study(cli.parse_args().dataset), indent=2, allow_nan=False))
