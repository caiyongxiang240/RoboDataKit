"""Simulate a search policy or render a previously recorded trajectory."""

import json
from pathlib import Path

COMMANDS = ("scenario", "scenario-replay")


def scene_arguments(run):
    from .scenario import CASES

    run.add_argument("case", choices=tuple(CASES))
    run.add_argument("--parameters", type=Path, help="JSON object of scenario overrides")
    run.add_argument("--camera", type=Path, help="JSON camera calibration")
    run.add_argument("--motion", type=Path, help="50 Hz gravity and neck motion CSV")


def scene_inputs(args):
    from .scenario import Scenario
    from .scenario_sensor import Camera, motion_csv

    return dict(
        scenario=Scenario(case=args.case, **_read(args.parameters)),
        motion=motion_csv(args.motion) if args.motion else None,
        camera=Camera(**_read(args.camera)),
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
    for command in (run, replay):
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
    else:
        from .scenario_replay import export_video

        result = export_video(_read(args.trace), args.output, overview=args.overview)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0
