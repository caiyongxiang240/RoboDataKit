"""Simulate, replay and compare mobile search policies."""

import json
from pathlib import Path

COMMANDS = (
    "scenario",
    "scenario-replay",
    "scenario-eval",
    "scenario-report",
    "scenario-verify",
    "scenario-diff",
    "failure-study",
    "latency-run",
    "latency-verify",
    "latency-study",
    "trajectory-build",
    "trajectory-verify",
)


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
    run.add_argument("--mask-frames", type=int, nargs="+", help="Zero-based indices at 15 Hz")
    run.add_argument(
        "--sensor", choices=("rgb", "depth", "both"), help="Mask these channels (default both)"
    )
    run.add_argument("--miss-limit", type=int, default=3, help="Consecutive misses that end a track")
    run.add_argument(
        "--retain-heading", action="store_true", help="Keep fixed heading across track loss"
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
    verify = commands.add_parser("scenario-verify", help="Recompute and check every frame of a trace")
    verify.add_argument("trace", type=Path)
    verify.add_argument(
        "--policy", choices=("recover", "survey"), help="Recompute decisions with this rule"
    )
    diff = commands.add_parser(
        "scenario-diff", help="Locate the first difference at each stage of two verified runs"
    )
    diff.add_argument("left", type=Path)
    diff.add_argument("right", type=Path)
    for command in (verify, diff):
        command.add_argument("--motion", type=Path, help="Original motion CSV for recorded gait")
    study = commands.add_parser(
        "failure-study", help="Compare outage timing, tracking, decisions and steering"
    )
    study.add_argument("plan", type=Path)
    study.add_argument(
        "--save-traces", action="store_true", help="Keep every trace in addition to the focus case"
    )
    timed = commands.add_parser("latency-run", help="Run one asynchronous mobile scenario")
    scene_arguments(timed)
    timed.add_argument("--timing", type=Path, help="Sampling rates, delays and alignment limits in JSON")
    timed.add_argument("--policy", choices=("recover", "survey"))
    timed.add_argument(
        "--mask-frames", type=int, nargs="+", help="Outage windows on the reference 15 Hz clock"
    )
    timed.add_argument("--sensor", choices=("rgb", "depth", "both"))
    check = commands.add_parser("latency-verify", help="Check event order and replay a timing trace")
    check.add_argument("trace", type=Path)
    check.add_argument("--motion", type=Path, help="Original motion CSV for recorded gait")
    sweep = commands.add_parser("latency-study", help="Compare timing profiles on a matched outage grid")
    sweep.add_argument("plan", type=Path, help="Outage grid from failure-study")
    sweep.add_argument(
        "--profiles", type=Path, help="Named timing settings in addition to the synchronous baseline"
    )
    sweep.add_argument(
        "--save-traces", action="store_true", help="Keep traces for every path and profile"
    )
    sensor_arguments(sweep)
    build = commands.add_parser(
        "trajectory-build", help="Turn latency traces into a LeRobot training set"
    )
    build.add_argument(
        "plan", type=Path, help="JSON sources with trace paths and optional sessions and gait files"
    )
    build.add_argument("--history", type=int, default=4)
    build.add_argument("--horizon", type=int, default=6)
    build.add_argument("--validation-fraction", type=float, default=0.25)
    build.add_argument("--seed", type=int, default=25)
    verify = commands.add_parser(
        "trajectory-verify", help="Replay and verify every decision and training window"
    )
    verify.add_argument("dataset", type=Path)
    verify.add_argument("--version", help="Expected dataset digest")
    for command in (run, replay, test, compare, study, timed, sweep, build):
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

    from .scenario import SENSOR_HZ, recover, run_scenario, survey

    if args.command == "trajectory-build":
        from .trajectory_dataset import build_trajectories

        result = build_trajectories(
            args.plan,
            args.output,
            history=args.history,
            horizon=args.horizon,
            validation_fraction=args.validation_fraction,
            seed=args.seed,
        )
    elif args.command == "trajectory-verify":
        from .trajectory_dataset import open_trajectories

        result = open_trajectories(args.dataset, version=args.version).summary
    elif args.command == "latency-verify":
        from .scenario_async import verify_latency
        from .scenario_sensor import motion_csv

        result = verify_latency(
            _read(args.trace), motion=motion_csv(args.motion) if args.motion else None
        )
    elif args.command == "latency-study":
        from .latency_study import latency_study
        from .scenario_sensor import Camera

        report = latency_study(
            _read(args.plan),
            _read(args.profiles),
            args.output,
            camera=Camera(**_read(args.camera)),
            motion_path=args.motion,
            save_traces=args.save_traces,
        )
        result = dict(
            trials=len(report["runs"]),
            profiles=len(report["profiles"]),
            summary=str(args.output / "summary.json"),
            viewer=str(args.output / "report.html"),
        )
    elif args.command in ("scenario", "latency-run"):
        inputs = scene_inputs(args)
        spec = inputs.pop("scenario")
        if args.mask_frames:
            from .scenario_faults import inject_outages

            spec = inject_outages(spec, args.mask_frames, args.sensor or "both")
        elif args.sensor:
            raise ValueError("provide --mask-frames to select a sensor")
        if args.command == "latency-run":
            from .scenario_async import run_latency
            from .scenario_timing import Timing

            trace = run_latency(spec, Timing(**_read(args.timing)), policy=args.policy, **inputs)
            end = trace["summary"]["end"] / trace["hz"]
        else:
            policy = {None: None, "survey": survey, "recover": partial(recover, hold=spec.hold)}[
                args.policy
            ]
            trace = run_scenario(
                spec,
                policy,
                miss_limit=args.miss_limit,
                refresh_heading=not args.retain_heading,
                **inputs,
            )
            end = trace["summary"]["elapsed_s"]
        if args.mask_frames and max(args.mask_frames) / SENSOR_HZ > end:
            raise ValueError("the robot stopped before the final requested outage")
        data = json.dumps(trace, allow_nan=False)
        with args.output.open("x", encoding="utf-8") as target:
            target.write(data + "\n")
        result = trace["summary"]
    elif args.command in ("scenario-verify", "scenario-diff"):
        from .scenario_diagnostics import first_differences, verify_trace
        from .scenario_sensor import motion_csv

        motion = motion_csv(args.motion) if args.motion else None
        if args.command == "scenario-verify":
            result = verify_trace(_read(args.trace), motion=motion, policy=args.policy)
        else:
            left, right = _read(args.left), _read(args.right)
            for trace in (left, right):
                verify_trace(trace, motion=motion)
            result = first_differences(left, right)
    elif args.command == "failure-study":
        from .failure_study import failure_study

        report = failure_study(_read(args.plan), args.output, save_traces=args.save_traces)
        result = dict(report["summary"], viewer=str(args.output / "report.html"))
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
