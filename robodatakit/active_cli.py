"""Run and verify a matched comparison of active perception policies."""

import json
from pathlib import Path

COMMANDS = ("active-study", "active-verify")


def register(commands):
    study = commands.add_parser("active-study", help="Compare memory, timing and search direction")
    study.add_argument("design", type=Path)
    study.add_argument("--output", type=Path, required=True)
    verify = commands.add_parser("active-verify", help="Reconstruct active perception evidence")
    verify.add_argument("directory", type=Path)
    verify.add_argument("--reference", type=Path, help="Compare the portable study summary")
    verify.add_argument("--replay", action="store_true", help="Repeat every live simulation")
    for parser in (study, verify):
        parser.add_argument("--workers", type=int, default=1, help="Parallel processes (1 to 8)")


def dispatch(args):
    from . import active_runs

    if args.command == "active-study":
        result = active_runs.run(args.design, args.output, workers=args.workers)
    else:
        result = active_runs.verify(
            args.directory, workers=args.workers, reference=args.reference, replay=args.replay
        )
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0
