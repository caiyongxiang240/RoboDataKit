"""Expose paired development studies separately from evaluator confirmation."""

import json
from pathlib import Path

COMMANDS = ("pair-plan", "pair-run", "pair-verify", "pair-confirm")


def register(commands):
    plan = commands.add_parser("pair-plan", help="Expand a matched design into research partitions")
    plan.add_argument("design", type=Path)
    plan.add_argument("--output", type=Path, required=True)
    plan.add_argument("--reserve", type=Path, help="Create a separate evaluator directory for one test")
    run = commands.add_parser("pair-run", help="Record matched futures and compare observable histories")
    run.add_argument("plan", type=Path)
    run.add_argument(
        "--benchmark", type=Path, required=True, help="Benchmark with the selected policies"
    )
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--split", choices=("development", "validation"), default="development")
    run.add_argument("--arm", choices=("baseline", "candidate"), default="baseline")
    run.add_argument("--seed", type=int, default=29)
    run.add_argument(
        "--audit", type=Path, help="Index v3.1 decisions and reproduce the development pilot"
    )
    run.add_argument("--depth", action="store_true", help="Run the 16 development depth conditions")
    check = commands.add_parser("pair-verify", help="Reconstruct first differences and coverage")
    check.add_argument("directory", type=Path)
    check.add_argument("--reference", type=Path, help="Check the portable observability scorecard")
    check.add_argument(
        "--replay", action="store_true", help="Reexecute each job in the original environment"
    )
    check.add_argument("--audit", type=Path, help="Check saved historical inputs against the v3.1 audit")
    confirm = commands.add_parser("pair-confirm", help="Evaluate one frozen policy on a reserved family")
    confirm.add_argument("vault", type=Path)
    confirm.add_argument(
        "--commitment", required=True, help="Reservation digest pinned before selection"
    )
    confirm.add_argument("--development", type=Path, required=True)
    confirm.add_argument("--validation", type=Path, required=True)
    confirm.add_argument(
        "--audit",
        type=Path,
        help="Evaluator's v3.1 archive for learned policies or historical comparisons",
    )


def dispatch(args):
    from .pair_plan import generate
    from .pair_runs import run, verify

    if args.command == "pair-plan":
        result = generate(args.design, args.output, reserve=args.reserve)
    elif args.command == "pair-run":
        result = run(
            args.plan,
            args.benchmark,
            args.output,
            split=args.split,
            arm=args.arm,
            seed=args.seed,
            depth=args.depth,
            audit=args.audit,
        )
    elif args.command == "pair-verify":
        result = verify(args.directory, replay=args.replay, reference=args.reference, audit=args.audit)
    else:
        from .pair_confirm import confirm

        result = confirm(
            args.vault, args.commitment, args.development, args.validation, audit=args.audit
        )
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result.get("eligible", True) else 1
