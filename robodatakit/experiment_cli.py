"""Opt in to tracking at training time or verify a completed run offline."""

import json
from pathlib import Path

COMMANDS = ("experiment-compare", "experiment-reproduce")
FIELDS = ("experiment", "name", "mlflow", "wandb", "entity", "registry", "model_name")


def register_tracking(train):
    group = train.add_argument_group("Experiment tracking")
    group.add_argument("--experiment", help="Create a local experiment record under this project name")
    group.add_argument("--run-name", dest="name", help="Human-readable label for this execution")
    group.add_argument("--mlflow", help="Local folder for the MLflow database and artifacts")
    group.add_argument(
        "--wandb", choices=["offline", "online"], help="Online mode uploads the run and checkpoint"
    )
    group.add_argument("--wandb-entity", dest="entity", help="Online team or workspace")
    group.add_argument("--wandb-registry", dest="registry", help="Link to this online registry")
    group.add_argument("--model-name", help="Register an MLflow model or name the W&B model artifact")


def extract_tracking(options):
    from .experiment import tracking_options

    return tracking_options(**{k: options.pop(k) for k in FIELDS})


def register(commands):
    compare = commands.add_parser("experiment-compare", help="Compare verified stream training runs")
    compare.add_argument("runs", type=Path, nargs="+", help="Two or more completed experiment folders")
    compare.add_argument("--output", type=Path, required=True, help="New comparison directory")
    replay = commands.add_parser(
        "experiment-reproduce", help="Repeat an experiment and verify its weights"
    )
    replay.add_argument("run", type=Path, help="Original experiment folder")
    replay.add_argument(
        "--stream", required=True, help="Local directory or S3 prefix for the original stream"
    )
    replay.add_argument("--output", required=True, help="New local training directory")
    replay.add_argument("--resume", type=Path, help="Original parent checkpoint for a resumed run")
    replay.add_argument("--cache", help="Local cache directory")
    replay.add_argument("--cache-bytes", type=int, default=0)


def dispatch(args):
    from .experiment_record import load_experiment, reproduce_experiment

    if args.command == "experiment-compare":
        from .experiment_compare import compare_experiments

        records = [load_experiment(path) for path in args.runs]
        compare_experiments(records, args.output)
        print(args.output / "index.html")
        return 0
    result = reproduce_experiment(
        args.run,
        args.stream,
        args.output,
        resume=args.resume,
        cache=args.cache,
        cache_bytes=args.cache_bytes,
    )
    if result is not None:
        print(json.dumps(result, indent=2))
        return int(not result["matched"])
    return 0
