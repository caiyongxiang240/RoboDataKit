"""Simulate a search policy or render a previously recorded trajectory."""

import json
from pathlib import Path

COMMANDS = ("scenario", "scenario-replay", "scenario-eval", "scenario-report")


def scene_arguments(run):
    from .scenario import CASES

    run.add_argument("case", choices=tuple(CASES))
    run.add_argument("--parameters", type=Path, help="JSON object of scenario overrides")
    run.add_argument("--controller", choices=("fixed", "pursuit"), default="fixed")
    run.add_argument("--tuning", type=Path, help="Pursuit settings in JSON")
    sensor_arguments(run)


def sensor_arguments(run):
    run.add_argument("--camera", type=Path, help="JSON camera calibration")
    run.add_argument(
        "--motion", type=Path, help="Gravity and neck motion CSV at 50 Hz or with timestamps in seconds"
    )


def sensors(args):
    from .scenario_sensor import Camera, motion_csv

    return dict(
        motion=motion_csv(args.motion) if args.motion else None,
        camera=Camera(**_read(args.camera)),
    )


def scene_inputs(args):
    from .scenario import Scenario
    from .scenario_control import PursuitConfig

    return dict(
        scenario=Scenario(case=args.case, **_read(args.parameters)),
        controller=args.controller,
        tuning=PursuitConfig(**_read(args.tuning)) if args.tuning else None,
        **sensors(args),
    )


def register(commands):
    run = commands.add_parser("scenario", help="Simulate a mobile robot searching for a person")
    scene_arguments(run)
    run.add_argument(
        "--policy", choices=("recover", "survey"), help="Override the scenario's default policy"
    )
    replay = commands.add_parser("scenario-replay", help="Render a stored camera trajectory at 15 Hz")
    replay.add_argument("trace", type=Path)
    replay.add_argument(
        "--overview", action="store_true", help="Show a map and tracking diagnostics beside the camera"
    )
    test = commands.add_parser(
        "scenario-eval", help="Compare fixed and dynamic steering under matched conditions"
    )
    test.add_argument("plan", type=Path, help="JSON list of named scenes under the scenes key")
    sensor_arguments(test)
    test.add_argument(
        "--adapter", type=Path, help="Also compare two instructions using this mobile adapter"
    )
    test.add_argument("--source", type=Path, help="Local base checkpoint for the adapter")
    test.add_argument("--device", default="cpu")
    test.add_argument(
        "--trust-remote-code", action="store_true", help="Allow reviewed OpenVLA checkpoint code"
    )
    test.add_argument("--decision-stride", type=int, default=1, help="Sensor readings per policy call")
    compare = commands.add_parser(
        "scenario-report", help="Compare saved camera views and tracking events offline"
    )
    compare.add_argument("traces", nargs="+", type=Path, help="Trace files with distinct names")
    for command in (run, replay, test, compare):
        command.add_argument("--output", type=Path, required=True)


def _read(path):
    if path is None:
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return value


def dispatch(args):
    from functools import partial

    from .scenario import recover, run_scenario, survey

    if args.command == "scenario":
        inputs = scene_inputs(args)
        spec = inputs.pop("scenario")
        policy = {None: None, "survey": survey, "recover": partial(recover, hold=spec.hold)}[args.policy]
        trace = run_scenario(spec, policy, **inputs)
        data = json.dumps(trace, allow_nan=False)
        with args.output.open("x", encoding="utf-8") as target:
            target.write(data + "\n")
        result = trace["summary"]
    elif args.command == "scenario-eval":
        from .scenario_eval import evaluate

        policy = None
        if args.adapter:
            from .vla import load_policy

            if args.source and args.output.resolve().is_relative_to(args.source.resolve()):
                raise ValueError("store evaluation results outside the base checkpoint")
            policy = load_policy(
                args.adapter,
                source=args.source,
                device=args.device,
                trust_remote_code=args.trust_remote_code,
            )
        elif args.source or args.trust_remote_code or args.device != "cpu":
            raise ValueError("provide --adapter to configure a VLA backend")
        report = evaluate(
            _read(args.plan),
            args.output,
            policy=policy,
            decision_stride=args.decision_stride,
            **sensors(args),
        )
        result = {k: report[k] for k in ("rule", "approach", "instruction_control") if k in report}
        result["report"] = str(args.output / "report.json")
    elif args.command == "scenario-report":
        from .scenario_report import write_trace_report

        if len({p.stem for p in args.traces}) != len(args.traces):
            raise ValueError("choose distinct trace names")
        result = dict(
            viewer=str(write_trace_report({p.stem: _read(p) for p in args.traces}, args.output))
        )
    else:
        from .scenario_replay import export_video

        result = export_video(_read(args.trace), args.output, overview=args.overview)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0
