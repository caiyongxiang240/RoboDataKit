"""Run complete, paired training blocks or recompute a report from saved observations."""

import hashlib
import json
from pathlib import Path

from .reports import write_standalone

COMMANDS = ("study", "study-report")
FORMAT = "robodatakit.study.v1"


def register(commands):
    run = commands.add_parser("study", help="Measure paired grasp outcomes across data treatments")
    run.add_argument("dataset", type=Path, help="A grasp-demo snapshot")
    run.add_argument("--plan", type=Path, required=True)
    run.add_argument("--workers", type=int, default=1, help="Parallel training seeds")
    replay = commands.add_parser("study-report", help="Recompute paired effects without retraining")
    replay.add_argument("records", type=Path)
    for command in (run, replay):
        command.add_argument("--output", type=Path, required=True, help="A new output directory")


def _fingerprint(observations):
    payload = json.dumps(observations, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def assemble(protocol, blocks):
    """Keep raw scene outcomes and the exact training inputs behind each contrast."""
    runs, audits = [], []
    for block in blocks:
        runs.extend(block["runs"])
        audits.append({key: value for key, value in block.items() if key != "runs"})
    obs = dict(protocol, audits=audits, runs=runs)
    return dict(obs, sha256=_fingerprint(obs))


def analyze(records):
    """Discard all derived fields, verify the observations, and rebuild every comparison."""
    from .study_data import validate_plan
    from .study_stats import summarize

    if not isinstance(records, dict) or records.get("format") != FORMAT:
        raise ValueError("expected RoboDataKit study records")
    obs = {k: v for k, v in records.items() if k not in ("sha256", "stats", "title")}
    if _fingerprint(obs) != records.get("sha256"):
        raise ValueError("study inputs or observations changed")
    plan = validate_plan(obs["plan"])
    stats = summarize(obs["runs"], plan)
    return dict(records, title=plan["title"], stats=stats)


def _write(report, source, dest):
    write_standalone(
        report, source, dest / "report.json", dest / "report.html", "study.html", "___STUDY_JSON___"
    )
    return report


def _protocol(data, plan):
    import platform
    from importlib.metadata import version

    from .grasp import GraspEnv
    from .study_data import SPIKE_M, THRESHOLD_M, CLOSE
    from .study_train import suite
    from .visual import DEFAULTS

    with GraspEnv(data.meta["size"]) as env:
        controls = {name: suite(env, name, plan) for name in ("expert", "open")}
    fixed = {
        k: v
        for k, v in DEFAULTS.items()
        if k not in {*plan, "seed", "encoder_seed", "model", "replay", "views"}
    }
    return dict(
        format=FORMAT,
        plan=plan,
        digest=data.digest,
        corpus=data.meta,
        environment=dict(
            python=platform.python_version(),
            **{pkg: version(pkg) for pkg in ("numpy", "torch", "mujoco")},
        ),
        fixed=dict(
            fixed,
            spike_m=SPIKE_M,
            threshold_m=THRESHOLD_M,
            close_frames=list(CLOSE),
            replay="half_closure",
            views=data.meta["cameras"],
        ),
        controls=controls,
    )


def run_study(root, output, plan, *, workers=1):
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial
    import multiprocessing

    from .study_data import validate_plan
    from .study_train import run_seed
    from .training import _new_output
    from .vision_corpus import read_corpus
    from .visual import _check_domain

    if type(workers) is not int or workers < 1:
        raise ValueError("choose a positive number of workers")
    data = read_corpus(root)
    validate_plan(plan, data)
    _check_domain(data, plan["trials"], plan["trial_seed"])
    dest = _new_output(root, output)
    protocol = _protocol(data, plan)
    (dest / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    run = partial(run_seed, root, data.digest, plan)
    seeds = plan["seeds"]
    workers = min(workers, len(seeds))
    if workers == 1:
        blocks = list(map(run, seeds))
    else:
        # A fresh process owns its renderer. Collect in plan order, independent of scheduling.
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            blocks = list(pool.map(run, seeds))
    return _write(analyze(assemble(protocol, blocks)), root, dest)


def replay_study(source, output):
    source, dest = Path(source), Path(output)
    report = analyze(json.loads(source.read_text(encoding="utf-8")))
    dest.mkdir(parents=True, exist_ok=False)
    return _write(report, source, dest)


def dispatch(args):
    if args.command == "study":
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        report = run_study(args.dataset, args.output, plan, workers=args.workers)
    else:
        report = replay_study(args.records, args.output)
    print(
        f"{len(report['runs'])} fits · {report['stats']['seed_count']} seeds · {args.output / 'report.html'}"
    )
    return 0
