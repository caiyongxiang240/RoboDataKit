"""Run a sensor study, verify its outcomes or reconstruct observations on a fixed path."""

import json
from pathlib import Path

COMMANDS = ("fidelity-study", "fidelity-verify", "fidelity-render")


def register(commands):
    study = commands.add_parser(
        COMMANDS[0], help="Compare identity decisions under measured sensor errors"
    )
    study.add_argument("design", type=Path)
    study.add_argument("--profiles", type=Path, required=True, help="Directory of calibration reports")
    study.add_argument("--output", type=Path, required=True)
    verify = commands.add_parser(
        COMMANDS[1], help="Repeat each sensor experiment and check the recorded outcomes"
    )
    verify.add_argument("directory", type=Path)
    verify.add_argument("--reference", type=Path)
    for command in (study, verify):
        command.add_argument("--workers", type=int, default=1, help="Parallel processes (1 to 8)")
    replay = commands.add_parser(COMMANDS[2], help="Render an archived route with fixed robot poses")
    replay.add_argument("directory", type=Path)
    replay.add_argument("--episode", type=int, required=True)
    replay.add_argument("--sensor", help="Override the original camera intervention")
    replay.add_argument("--output", type=Path, required=True)


def dispatch(args):
    from . import fidelity_runs

    if args.command == COMMANDS[0]:
        result = fidelity_runs.run(args.design, args.profiles, args.output, workers=args.workers)
    elif args.command == COMMANDS[1]:
        result = fidelity_runs.verify(args.directory, workers=args.workers, reference=args.reference)
    else:
        from .fidelity_report import export

        result = export(args.directory, args.episode, args.output, sensor=args.sensor)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0
