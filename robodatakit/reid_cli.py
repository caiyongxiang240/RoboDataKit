"""Run and verify an identity study without requiring model training packages."""

import json
from pathlib import Path

COMMANDS = ("reid-study", "reid-verify")


def register(commands):
    study = commands.add_parser("reid-study", help="Compare target selection and active observation")
    study.add_argument("design", type=Path)
    study.add_argument("--output", type=Path, required=True)
    verify = commands.add_parser(
        "reid-verify", help="Replay every identity challenge and verify the results"
    )
    verify.add_argument("directory", type=Path)
    verify.add_argument("--reference", type=Path, help="Compare the portable identity summary")
    for parser in (study, verify):
        parser.add_argument("--workers", type=int, default=1, help="Parallel processes (1 to 8)")


def dispatch(args):
    from . import reid_runs

    if args.command == "reid-study":
        result = reid_runs.run(args.design, args.output, workers=args.workers)
    else:
        result = reid_runs.verify(args.directory, workers=args.workers, reference=args.reference)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0
