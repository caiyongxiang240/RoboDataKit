"""Collect development failures, consume decisions and audit the held-out comparison."""

import json
from pathlib import Path

COMMANDS = ("mining-collect", "mining-train", "mining-verify")


def register(commands):
    collect = commands.add_parser("mining-collect", help="Locate failed decisions on development paths")
    train = commands.add_parser(
        "mining-train", help="Compare paired continuation runs and evaluate one candidate"
    )
    for cmd in (collect, train):
        cmd.add_argument("dataset", type=Path, help="v2.8 mobile demonstration corpus")
        cmd.add_argument("--output", type=Path, required=True, help="New report directory")
        cmd.add_argument("--store", help="Shared s3://bucket/prefix for Ray simulation tasks")
        cmd.add_argument("--address", help="Existing Ray cluster address")
        cmd.add_argument("--workers", type=int, default=2, help="Maximum concurrent Ray tasks")
    collect.add_argument("--seeds", nargs="+", type=int, default=[28, 29, 30])
    train.add_argument("collection", type=Path, help="Directory written by mining-collect")
    source = train.add_mutually_exclusive_group(required=True)
    source.add_argument("--review", type=Path, help="Human decisions exported by review.html")
    source.add_argument(
        "--simulate-review", action="store_true", help="Use verified one-action interventions as labels"
    )
    verify = commands.add_parser(
        "mining-verify", help="Audit a saved training comparison without running test episodes"
    )
    verify.add_argument("study", type=Path)


def dispatch(args):
    if args.command == "mining-verify":
        from .mining_study import verify

        result = verify(args.study)
    else:
        from .mining_runs import collect
        from .mining_study import train

        if args.workers < 1:
            raise ValueError("choose a positive Ray worker limit")
        options = dict(store=args.store, address=args.address, workers=args.workers)
        if args.command == "mining-collect":
            result = collect(args.dataset, args.output, seeds=args.seeds, **options)
        else:
            result = train(
                args.dataset,
                args.collection,
                args.output,
                review=args.review,
                simulate_review=args.simulate_review,
                **options,
            )
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0
