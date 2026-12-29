"""Expose the benchmark without importing robotics or learning extras at CLI startup."""

import json
from pathlib import Path

COMMANDS = (
    "benchmark-run",
    "benchmark-verify",
    "benchmark-fit",
    "benchmark-audit",
    "benchmark-audit-verify",
)


def register(commands):
    run = commands.add_parser(
        "benchmark-run", help="Evaluate paired mobile policies and publish a synchronized replay"
    )
    run.add_argument("plan", type=Path)
    run.add_argument(
        "--all-seeds", action="store_true", help="Use every paired seed in the policy catalog"
    )
    run.add_argument("--scope", choices=("all", "development", "test"), default="all")
    verify = commands.add_parser(
        "benchmark-verify", help="Audit trace evidence and check for regressions"
    )
    verify.add_argument("directory", type=Path)
    verify.add_argument(
        "--replay", action="store_true", help="Execute every episode and diagnostic intervention again"
    )
    checks = verify.add_mutually_exclusive_group()
    checks.add_argument("--reference", type=Path, help="Require an exact reference scorecard")
    checks.add_argument("--gate", type=Path, help="Check a challenger against a previous scorecard")
    fit = commands.add_parser(
        "benchmark-fit", help="Refit reviewed decisions and select a policy on validation paths"
    )
    fit.add_argument("dataset", type=Path)
    fit.add_argument("collection", type=Path, help="Output of benchmark-run --scope development")
    labels = fit.add_mutually_exclusive_group(required=True)
    labels.add_argument(
        "--simulate-review", action="store_true", help="Use verified single-decision interventions"
    )
    labels.add_argument("--review", type=Path, help="Import the human review exported by review.html")
    integrity = commands.add_parser(
        "benchmark-audit", help="Trace repeated inputs and verify executed behavior"
    )
    integrity.add_argument("directory", type=Path, help="Saved benchmark to audit")
    integrity.add_argument("--output", type=Path, required=True, help="New audit directory")
    integrity.add_argument("--compare", type=Path, help="Additional benchmark to index separately")
    integrity.add_argument("--corpus", type=Path, help="Mobile activity archive extracted for training")
    integrity.add_argument(
        "--probes", action="store_true", help="Reproduce the fixed development study and expiry control"
    )
    evidence = commands.add_parser("benchmark-audit-verify", help="Check a saved integrity report")
    evidence.add_argument("directory", type=Path)
    for command in (integrity, evidence):
        command.add_argument("--reference", type=Path, help="Require a matching integrity scorecard")
    for command in (run, fit):
        command.add_argument("--output", required=True, type=Path, help="New output directory")
        command.add_argument("--store", help="Ray worker storage under s3://bucket/prefix")
        command.add_argument("--address", help="Existing Ray cluster address")
        command.add_argument("--workers", type=int, default=2, help="Maximum concurrent Ray tasks")


def dispatch(args):
    from .batch_store import digest
    from .bench_analysis import regression
    from .bench_fit import fit
    from .bench_plan import load_plan
    from .bench_runs import audit, run
    from .mining_runs import read

    if args.command == "benchmark-audit":
        from .bench_audit import build

        result = build(
            args.directory,
            args.output,
            corpus=args.corpus,
            compare_run=args.compare,
            probes=args.probes,
            reference=args.reference,
        )
    elif args.command == "benchmark-audit-verify":
        from .bench_audit import verify

        result = verify(args.directory, args.reference)
    elif args.command == "benchmark-verify":
        _, artifacts, _ = audit(args.directory, replay=args.replay)
        summary = artifacts["summary"]
        if args.reference and digest(read(args.reference)) != digest(summary):
            raise ValueError("results differ from the locked reference")
        if args.gate:
            regression(summary, read(args.gate))
        result = dict(verified=True, episodes=summary["episodes"], replayed=args.replay)
    else:
        options = dict(store=args.store, workers=args.workers, address=args.address)
        if args.command == "benchmark-run":
            plan = load_plan(args.plan, all_seeds=args.all_seeds)
            summary = run(plan, args.output, scope=args.scope, **options)
            result = dict(
                episodes=summary["episodes"],
                test=summary["partitions"].get("test"),
                report=str(args.output / "report.html"),
            )
        else:
            record = fit(
                args.dataset,
                args.collection,
                args.output,
                review=args.review,
                simulate_review=args.simulate_review,
                **options,
            )
            result = dict(
                selected=record["selected"],
                origin=record["origin"],
                retained=record["retained"],
                manifest=str(args.output / "benchmark.json"),
            )
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0
