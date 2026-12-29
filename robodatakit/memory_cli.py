"""Expose policy ablations without importing optional model dependencies at startup."""

import json
from pathlib import Path

COMMANDS = ("memory-study", "memory-verify")


def register(commands):
    lab = commands.add_parser(
        "memory-study", help="Separate policy history, steering and inference delay"
    )
    lab.add_argument("dataset", type=Path, help="Mobile corpus from vla-scenario-demo")
    lab.add_argument("--output", required=True, type=Path)
    lab.add_argument("--seeds", nargs="+", type=int, default=[28, 29, 30])
    lab.add_argument("--adapter", type=Path, help="Trained mobile SmolVLA adapter")
    lab.add_argument("--recording", type=Path, help="Replay recorded SmolVLA proposals without weights")
    lab.add_argument("--source", type=Path, help="Matching local base model")
    lab.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    check = commands.add_parser(
        "memory-verify", help="Reconstruct motion from recorded policy proposals"
    )
    check.add_argument("trace", type=Path)
    check.add_argument("--source-trace", type=Path, help="Original activity source for a frozen replay")


def dispatch(args):
    if args.command == "memory-verify":
        from .memory_trace import verify

        result = verify(args.trace, source=args.source_trace)
    else:
        from .memory_study import study

        result = study(
            args.dataset,
            args.output,
            seeds=args.seeds,
            adapter=args.adapter,
            source=args.source,
            device=args.device,
            recording=args.recording,
        )
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0
