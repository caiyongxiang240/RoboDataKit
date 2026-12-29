"""Expose the development, validation and evaluator roles as separate commands."""

import json
from pathlib import Path

COMMANDS = ("search-plan", "search-run", "search-validate", "search-verify", "search-confirm")


def register(commands):
    plan = commands.add_parser("search-plan", help="Fix a search budget and paired panels")
    plan.add_argument("design", type=Path)
    plan.add_argument("--benchmark", type=Path, required=True)
    plan.add_argument("--output", type=Path, required=True)
    plan.add_argument("--reserve", type=Path, help="Reserve a separate, single-use test panel")
    run = commands.add_parser("search-run", help="Start or resume budgeted recovery timer searches")
    run.add_argument("plan", type=Path)
    run.add_argument("--output", type=Path, required=True)
    group = run.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--recording", type=Path, help="Replay a transcript bound to development feedback"
    )
    group.add_argument("--exchange", type=Path, help="Exchange JSON requests with an external proposer")
    group.add_argument("--local-port", type=int, help="Use a local chat completions server on 127.0.0.1")
    run.add_argument("--model", help="Identify the model and revision for a live proposer")
    run.add_argument("--timeout", type=int, default=60, help="Local inference socket timeout in seconds")
    run.add_argument(
        "--wait-seconds", type=int, default=0, help="Wait for each file reply before pausing"
    )
    run.add_argument("--max-slots", type=int, help="Pause after this many additional proposal slots")
    validate = commands.add_parser(
        "search-validate", help="Compare all frozen finalists on the validation panel"
    )
    validate.add_argument("directory", type=Path)
    verify = commands.add_parser(
        "search-verify", help="Reconstruct the ledger without contacting the model"
    )
    verify.add_argument("directory", type=Path)
    verify.add_argument("--reference", type=Path, help="Compare the portable study summary")
    verify.add_argument("--replay", action="store_true", help="Reexecute each distinct simulation")
    confirm = commands.add_parser("search-confirm", help="Evaluate the registered comparison once")
    confirm.add_argument("directory", type=Path)
    confirm.add_argument("--vault", type=Path, required=True)
    confirm.add_argument("--commitment", required=True, help="Digest pinned before search")
    confirm.add_argument("--selection", required=True, help="Digest pinned after validation")
    confirm.add_argument("--audit", type=Path, required=True, help="Evaluator's v3.1 audit archive")


def dispatch(args):
    from . import search_plan, search_runs

    if args.command == "search-plan":
        result = search_plan.prepare(args.design, args.benchmark, args.output, reserve=args.reserve)
    elif args.command == "search-run":
        result = search_runs.run(
            args.plan,
            args.output,
            recording=args.recording,
            exchange=args.exchange,
            port=args.local_port,
            model=args.model,
            timeout=args.timeout,
            wait=args.wait_seconds,
            maximum=args.max_slots,
        )
    elif args.command == "search-validate":
        result = search_runs.validate(args.directory)
    elif args.command == "search-verify":
        result = search_runs.verify(args.directory, reference=args.reference, replay=args.replay)
    else:
        from .search_confirm import confirm

        result = confirm(
            args.directory,
            args.vault,
            commitment=args.commitment,
            selection=args.selection,
            audit=args.audit,
        )
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result.get("eligible", True) else 1
