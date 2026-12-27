"""Register optional vision, language and action commands without loading a model."""

import json
from pathlib import Path

COMMANDS = ("vla-train", "vla-predict", "vla-grasp", "vla-scenario-demo", "vla-scenario")


def register(commands):
    train = commands.add_parser("vla-train", help="Fit a low-rank adapter to visual demonstrations")
    train.add_argument("dataset", type=Path)
    train.add_argument("--output", required=True, type=Path)
    train.add_argument("--backend", required=True, choices=["reference", "openvla", "smolvla"])
    group = train.add_mutually_exclusive_group()
    group.add_argument("--instruction", help="One instruction shared by all episodes")
    group.add_argument(
        "--instructions", type=Path, help="JSON mapping of original episode IDs to instructions"
    )
    train.add_argument("--camera", dest="cameras", action="append", help="Repeat in model input order")
    for name, default in (("horizon", 1), ("rank", 4), ("steps", 100), ("batch-size", 4), ("seed", 17)):
        train.add_argument("--" + name, type=int, default=default)
    train.add_argument("--alpha", type=float, default=4.0)
    train.add_argument("--lr", type=float, default=0.001)
    train.add_argument(
        "--validation-limit", type=int, help="Evaluate evenly spaced complete validation windows"
    )
    predict = commands.add_parser(
        "vla-predict", help="Replay a held-out observation with an optional new instruction"
    )
    predict.add_argument("dataset", type=Path)
    predict.add_argument("--episode", type=int, default=0, help="Zero-based validation episode position")
    predict.add_argument("--frame", type=int, default=0)
    predict.add_argument("--instruction")
    grasp = commands.add_parser("vla-grasp", help="Measure pickup and retention in fresh MuJoCo scenes")
    grasp.add_argument("--seed", type=int, default=2_000_000)
    grasp.add_argument("--trials", type=int, default=20, help="Scenes per suite")
    demo = commands.add_parser(
        "vla-scenario-demo", help="Record paired search and survey demonstrations"
    )
    demo.add_argument("--size", type=int, default=48)
    demo.add_argument("--output", required=True, type=Path)
    mobile = commands.add_parser(
        "vla-scenario", help="Run an activity adapter in a new closed-loop scenario"
    )
    from .scenario_cli import scene_arguments

    scene_arguments(mobile)
    mobile.add_argument("--decision-stride", type=int, default=1, help="Sensor readings per policy call")
    for parser in (mobile, grasp):
        parser.add_argument("--instruction", required=True)
        parser.add_argument("--output", type=Path, required=True)
    for parser in (train, predict, grasp, mobile):
        if parser != train:
            parser.add_argument("adapter", type=Path)
        parser.add_argument("--source", type=Path, help="Local OpenVLA or SmolVLA checkpoint directory")
        parser.add_argument("--device", default="cpu")
        parser.add_argument(
            "--trust-remote-code",
            action="store_true",
            help="Allow reviewed OpenVLA checkpoint Python to execute",
        )


def _unique(items):
    if len(items) != len(dict(items)):
        raise ValueError("duplicate instruction key")
    return dict(items)


def dispatch(args):
    options = vars(args).copy()
    cmd = options.pop("command")
    if cmd == "vla-scenario-demo":
        from .vla_scenario import scenario_demo

        result = scenario_demo(**options)
    else:
        from .vla import grasp_trials, load_policy, replay, train

        if cmd == "vla-train":
            path = options.pop("instructions")
            prompts = options.pop("instruction")
            if path:
                prompts = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
                if not isinstance(prompts, dict):
                    raise ValueError("supply a JSON object keyed by original episode ID")
            report = train(prompts=prompts, **options)
            result = {key: report[key] for key in ("version", "trainable", "total", "before", "after")}
        else:
            output = options.pop("output", None)
            if output and (output.exists() or output.is_symlink()):
                raise FileExistsError("choose a new evaluation file")
            if (
                output
                and options["source"]
                and output.resolve().is_relative_to(options["source"].resolve())
            ):
                raise ValueError("store evaluation results outside the base checkpoint")
            policy = load_policy(
                **{k: options.pop(k) for k in ("adapter", "source", "device", "trust_remote_code")}
            )
            if cmd == "vla-predict":
                result = replay(policy, **options)
            else:
                if cmd == "vla-grasp":
                    report = grasp_trials(policy, **options)
                    result = {
                        k: {f: v[f] for f in ("successes", "trials", "rate", "ci95")}
                        for k, v in report["suites"].items()
                    }
                else:
                    from .scenario_cli import scene_inputs
                    from .vla_scenario import run_mobile

                    report = run_mobile(
                        policy,
                        args.instruction,
                        decision_stride=args.decision_stride,
                        **scene_inputs(args),
                    )
                    result = report["summary"]
                output.parent.mkdir(parents=True, exist_ok=True)
                with output.open("x", encoding="utf-8") as stream:
                    json.dump(report, stream, indent=2, allow_nan=False)
                    stream.write("\n")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0
