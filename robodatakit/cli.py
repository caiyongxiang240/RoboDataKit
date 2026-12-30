"""CLI: 0 pass/warnings, 1 data errors, 2 incomplete scan or output error."""

import argparse
import json
import sys
from pathlib import Path

from .audit import check


def main(argv=None):
    cli = argparse.ArgumentParser(prog="robodatakit")
    commands = cli.add_subparsers(dest="command", required=True)
    command = commands.add_parser("check", help="Check a local LeRobot v3.0 dataset")
    command.add_argument("dataset", type=Path)
    command.add_argument("--json", type=Path, help="New JSON file outside the dataset")
    command.add_argument(
        "--trajectory",
        type=Path,
        metavar="CONFIG.json",
        help="Trajectory limits, or an empty JSON object for statistics only",
    )
    command.add_argument(
        "--tolerance",
        default=0.2,
        type=float,
        help="Relative tolerance for timestamp intervals (default 0.2)",
    )
    play = argparse.ArgumentParser(add_help=False)
    play.add_argument("dataset", type=Path)
    play.add_argument("--episode", type=int, required=True)
    play.add_argument("--output", type=Path, required=True, help="New .html file outside dataset")
    play.add_argument(
        "--camera",
        action="append",
        dest="cameras",
        help="Full feature key, repeat for multiple views (default all)",
    )
    play.add_argument("--width", type=int, default=400, help="Maximum JPEG width in pixels")
    play.add_argument("--max-skew-ms", type=float, help="Reject matches beyond this PTS residual")
    play.add_argument(
        "--tolerance", type=float, default=0.2, help="Relative sampling interval tolerance"
    )
    commands.add_parser("replay", parents=[play], help="Export a synchronized HTML replay")
    review = commands.add_parser(
        "review", parents=[play], help="Export a local anomaly review workspace"
    )
    review.add_argument(
        "--trajectory",
        type=Path,
        required=True,
        metavar="CONFIG.json",
        help="Per-axis limits for the complete detector event stream",
    )
    clean = commands.add_parser("clean", help="Build a new v3 dataset from reviewed episodes")
    clean.add_argument("dataset", type=Path)
    clean.add_argument(
        "--review",
        type=Path,
        action="append",
        required=True,
        help="v0.4 review JSON, repeat for each source episode",
    )
    dest = clean.add_mutually_exclusive_group(required=True)
    dest.add_argument("--output", type=Path, help="New directory outside the source")
    dest.add_argument("--dry-run", action="store_true", help="Print the verified plan as JSON only")
    clean.add_argument(
        "--mode",
        choices=["trim", "drop"],
        default="trim",
        help="Split around confirmed frames or discard their whole episode",
    )
    clean.add_argument("--pad", type=int, default=0, help="Extra frames before and after each hit")
    clean.add_argument("--min-frames", type=int, default=2, help="Discard shorter pieces")
    clean.add_argument(
        "--drop-fraction", type=float, help="Drop if union of padded cuts reaches this fraction"
    )
    clean.add_argument(
        "--unresolved",
        choices=["error", "keep"],
        default="error",
        help="Policy for pending or uncertain events",
    )
    clean.add_argument(
        "--unreviewed",
        choices=["exclude", "error", "keep"],
        default="exclude",
        help="Episodes without JSON are excluded by default",
    )
    clean.add_argument(
        "--review-camera",
        action="append",
        dest="review_cameras",
        help="Use if the reviewed view set was restricted. Output always includes all cameras",
    )
    clean.add_argument("--tolerance", type=float, default=0.2, help="Same as review")
    clean.add_argument("--max-skew-ms", type=float, help="Same as review")
    clean.add_argument(
        "--trajectory", type=Path, help="Original config for JSON floats rounded to integers"
    )
    score = commands.add_parser("score", help="Measure episode quality and report missing evidence")
    score.add_argument("dataset", type=Path)
    score.add_argument("--profile", type=Path, required=True, help="Quality scoring profile JSON")
    score.add_argument(
        "--episode",
        dest="episodes",
        action="append",
        type=int,
        help="Repeat to select a cohort. Default all episodes",
    )
    score.add_argument(
        "--review",
        dest="reviews",
        type=Path,
        action="append",
        help="Optional v0.4 snapshot. Repeat for different episodes",
    )
    score.add_argument(
        "--review-camera",
        dest="review_cameras",
        action="append",
        help="View set used when making the review. Scoring always examines all views",
    )
    score.add_argument("--review-max-skew-ms", type=float, help="Optional original review setting")
    score.add_argument("--review-tolerance", type=float, default=0.2, help="Original review tolerance")
    score.add_argument(
        "--review-config", type=Path, help="Original review config for legacy float formatting"
    )
    score.add_argument("--json", type=Path, help="New detailed JSON outside the source")
    score.add_argument("--html", type=Path, help="New standalone interactive report outside the source")
    score.add_argument("--title", help="Report title")
    score.add_argument("--note", default="", help="Short explanation of data and threshold provenance")
    analysis = commands.add_parser(
        "analyze", help="Analyze dataset distributions and trajectory diversity"
    )
    analysis.add_argument("dataset", type=Path)
    analysis.add_argument("--config", type=Path, help="Analysis and workspace settings JSON")
    analysis.add_argument(
        "--episode", dest="episodes", action="append", type=int, help="Repeat to select episodes"
    )
    analysis.add_argument("--no-umap", action="store_true", help="Skip the nonlinear projection")
    analysis.add_argument("--json", type=Path, help="New JSON file outside the source")
    analysis.add_argument("--html", type=Path, help="New standalone report outside the source")
    analysis.add_argument("--title", help="Report title")
    analysis.add_argument("--note", default="", help="Display the dataset and calibration provenance")
    curate = commands.add_parser(
        "curate", help="Split, select and optionally export two LeRobot datasets"
    )
    curate.add_argument("dataset", type=Path)
    curate.add_argument("--profile", type=Path, required=True, help="v0.6 quality profile")
    curate.add_argument(
        "--config", type=Path, required=True, help="Budget, method and fixed distance scales"
    )
    curate.add_argument("--analysis", type=Path, help="v0.7 settings for PCA, clustering and workspace")
    curate.add_argument(
        "--groups", type=Path, help="JSON mapping episode IDs to recording/session groups"
    )
    curate.add_argument(
        "--validation-id",
        action="append",
        type=int,
        dest="validation_ids",
        help="Repeat to lock a validation set by source episode ID",
    )
    curate.add_argument("--review", type=Path, action="append", dest="reviews")
    curate.add_argument("--review-camera", action="append", dest="review_cameras")
    curate.add_argument("--review-max-skew-ms", type=float)
    curate.add_argument("--review-tolerance", type=float, default=0.2)
    curate.add_argument("--review-config", type=Path)
    curate.add_argument(
        "--method", choices=["quality", "balanced", "kcenter", "fps", "workspace", "hybrid"]
    )
    curate.add_argument("--budget", type=int, help="Number of whole training episodes")
    curate.add_argument(
        "--output", type=Path, help="New directory for train and validation; omit to plan only"
    )
    curate.add_argument("--html", type=Path)
    curate.add_argument("--json", type=Path)
    curate.add_argument("--title")
    curate.add_argument("--note", default="")
    runs = argparse.ArgumentParser(add_help=False)
    runs.add_argument("dataset", type=Path, help="Root containing curation.json, train/ and validation/")
    runs.add_argument("--output", type=Path, required=True, help="New directory outside the dataset")
    training = commands.add_parser(
        "train", parents=[runs], help="Train a state-only chunk policy on CPU"
    )
    training.add_argument("--config", type=Path)
    training.add_argument("--steps", type=int, help="Total update count, including resumed steps")
    training.add_argument("--resume", type=Path, help="Trusted local latest.pt checkpoint")
    bench = commands.add_parser("benchmark", parents=[runs], help="Compare models or nested subsets")
    bench.add_argument("--plan", type=Path, required=True)
    ev = commands.add_parser("evaluate", parents=[runs], help="Re-evaluate a trusted local checkpoint")
    ev.add_argument("--checkpoint", type=Path, required=True)
    from . import (
        annotation,
        batch,
        conversion,
        deploy_cli,
        distributed_cli,
        experiment_cli,
        feedback_cli,
        stream_cli,
        study,
        vision_cli,
        vla_cli,
        perception_cli,
        identity_cli,
        bench_cli,
        pair_cli,
        reid_cli,
        fidelity_cli,
        active_cli,
        search_cli,
        memory_cli,
        mining_cli,
        scenario_cli,
    )

    annotation.register(commands)
    batch.register(commands)
    deploy_cli.register(commands)
    feedback_cli.register(commands)
    distributed_cli.register(commands)
    stream_cli.register(commands)
    experiment_cli.register(commands)
    conversion.register(commands)
    study.register(commands)
    vision_cli.register(commands)
    vla_cli.register(commands)
    scenario_cli.register(commands)
    perception_cli.register(commands)
    identity_cli.register(commands)
    bench_cli.register(commands)
    pair_cli.register(commands)
    reid_cli.register(commands)
    fidelity_cli.register(commands)
    active_cli.register(commands)
    search_cli.register(commands)
    memory_cli.register(commands)
    mining_cli.register(commands)
    args = cli.parse_args(argv)
    try:
        if args.command in fidelity_cli.COMMANDS:
            return fidelity_cli.dispatch(args)
        if args.command in reid_cli.COMMANDS:
            return reid_cli.dispatch(args)
        if args.command in active_cli.COMMANDS:
            return active_cli.dispatch(args)
        if args.command in search_cli.COMMANDS:
            return search_cli.dispatch(args)
        if args.command in pair_cli.COMMANDS:
            return pair_cli.dispatch(args)
        if args.command in bench_cli.COMMANDS:
            return bench_cli.dispatch(args)
        if args.command in mining_cli.COMMANDS:
            return mining_cli.dispatch(args)
        if args.command in memory_cli.COMMANDS:
            return memory_cli.dispatch(args)
        if args.command in identity_cli.COMMANDS:
            return identity_cli.dispatch(args)
        if args.command in perception_cli.COMMANDS:
            return perception_cli.dispatch(args)
        if args.command in scenario_cli.COMMANDS:
            return scenario_cli.dispatch(args)
        if args.command in vla_cli.COMMANDS:
            return vla_cli.dispatch(args)
        if args.command in feedback_cli.COMMANDS:
            return feedback_cli.dispatch(args)
        if args.command in deploy_cli.COMMANDS:
            return deploy_cli.dispatch(args)
        if args.command in experiment_cli.COMMANDS:
            return experiment_cli.dispatch(args)
        if args.command in stream_cli.COMMANDS:
            return stream_cli.dispatch(args)
        if args.command in distributed_cli.COMMANDS:
            return distributed_cli.dispatch(args)
        if args.command in batch.COMMANDS:
            return batch.dispatch(args)
        if args.command in study.COMMANDS:
            return study.dispatch(args)
        if args.command in annotation.COMMANDS:
            return annotation.dispatch(args)
        if args.command in conversion.COMMANDS:
            return conversion.dispatch(args)
        if args.command in vision_cli.COMMANDS:
            return vision_cli.dispatch(args)
        root = args.dataset.resolve()
        if args.command in ("train", "benchmark", "evaluate"):
            try:
                from .training import train_run, benchmark, evaluate_checkpoint
            except ImportError as exc:
                raise ImportError("install robodatakit[train] and its PyTorch dependencies") from exc
            if args.command == "benchmark":
                result = benchmark(root, args.output, json.loads(args.plan.read_text(encoding="utf-8")))
            elif args.command == "evaluate":
                result = evaluate_checkpoint(root, args.output, args.checkpoint)
            else:
                cfg = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
                if not isinstance(cfg, dict):
                    raise ValueError("config must be a JSON object")
                if args.steps is not None:
                    cfg["steps"] = args.steps
                result = train_run(root, args.output, cfg, resume=args.resume)
            print(f"{len(result['runs'])} run(s) · {args.output / 'report.html'}")
            return 0
        if args.command == "curate":
            from .curation import curate_dataset, write_curation
            from .reports import report_paths

            def read_options(path):
                if path is None:
                    return None
                obj = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(obj, dict):
                    raise ValueError(f"{path} must contain a JSON object")
                return obj

            paths = report_paths(root, args.json, args.html)
            if args.output and any(p.resolve() == args.output.resolve() for p, _ in paths):
                raise ValueError("use separate file and export paths")
            cfg = read_options(args.config)
            if args.method is not None:
                cfg["method"] = args.method
            if args.budget is not None:
                cfg["budget"] = args.budget
            groups = read_options(args.groups)
            if groups is not None:
                if not all(str(int(k)) == k for k in groups):
                    raise ValueError("expected integer episode IDs as group keys")
                groups = {int(k): v for k, v in groups.items()}
            options = dict(
                review_cameras=args.review_cameras,
                review_max_skew_ms=args.review_max_skew_ms,
                review_tolerance=args.review_tolerance,
                review_config=read_options(args.review_config),
            )
            r = curate_dataset(
                root,
                read_options(args.profile),
                cfg,
                analysis=read_options(args.analysis),
                reviews=args.reviews,
                groups=groups,
                validation_ids=args.validation_ids,
                review_options=options,
                output=args.output,
                title=args.title,
                note=args.note,
            )
            write_curation(r, root, json_path=args.json, html_path=args.html)
            s = r["summary"]
            print(
                f"eligible={s['eligible']} rejected={s['rejected']} deduplicated={s['deduplicated']} "
                f"candidates={s['candidates']} train={s['train']} validation={s['validation']} "
                f"method={r['config']['method']} leakage=PASS exported={'export' in r}"
            )
            return 0
        if args.command == "analyze":
            from .distribution import analyze_dataset, write_distribution

            cfg = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
            if not isinstance(cfg, dict):
                raise ValueError("analysis config must be an object")
            if args.no_umap:
                cfg["umap"] = False
            report = analyze_dataset(root, cfg, episodes=args.episodes, title=args.title, note=args.note)
            write_distribution(report, root, json_path=args.json, html_path=args.html)
            s, d, w = report["summary"], report["diversity"], report["workspace"]
            coverage = f"{w['coverage']:.2%}" if w["available"] else "N/A"
            print(
                f"episodes={s['episodes']} frames={s['frames']} excluded={s['excluded']} "
                f"effective_tasks={report['tasks']['effective']:.2f} coverage={coverage} "
                f"pca_dims={d.get('pca_dims', 'N/A')} clusters={d.get('k', 'N/A')}"
            )
            return int(bool(s["excluded"]))
        if args.command == "score":
            from .quality import score_dataset, write_report

            profile = json.loads(args.profile.read_text(encoding="utf-8"))
            cfg = (
                json.loads(args.review_config.read_text(encoding="utf-8"))
                if args.review_config
                else None
            )
            report = score_dataset(
                root,
                profile,
                reviews=args.reviews,
                episodes=args.episodes,
                title=args.title,
                note=args.note,
                review_config=cfg,
                review_cameras=args.review_cameras,
                review_tolerance=args.review_tolerance,
                review_max_skew_ms=args.review_max_skew_ms,
            )
            write_report(report, root, json_path=args.json, html_path=args.html)
            s = report["summary"]

            def fmt(v):
                return "N/A" if v is None else f"{v:.2f}"

            print(
                f"episodes={s['episodes']} frames={s['frames']} score={fmt(s['score'])} "
                f"auto={fmt(s['auto_score'])} coverage={s['coverage']:.2%}"
            )
            print("  ".join(f"{k}={v}" for k, v in s["counts"].items()))
            print("  ".join(f"{k}={fmt(d['score'])}" for k, d in s["dimensions"].items()))
            return int(s["counts"]["blocked"] > 0)
        if args.command == "clean":
            from .clean import clean_dataset

            config = json.loads(args.trajectory.read_text(encoding="utf-8")) if args.trajectory else None
            result = clean_dataset(
                root,
                args.review,
                args.output,
                dry_run=args.dry_run,
                mode=args.mode,
                pad=args.pad,
                min_frames=args.min_frames,
                drop_fraction=args.drop_fraction,
                unresolved=args.unresolved,
                unreviewed=args.unreviewed,
                tolerance=args.tolerance,
                max_skew_ms=args.max_skew_ms,
                review_cameras=args.review_cameras,
                config=config,
            )
            if args.dry_run:
                print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
            else:
                print(
                    f"Selected {result['selected_frames']} frames, cut {result['cut_frames']}, "
                    f"outside scope {result['excluded_by_scope']}."
                )
                print(
                    f"Exported {result['output_episodes']} episodes / {result['output_frames']} frames "
                    f"-> {args.output}. Report: robodatakit/report.json"
                )
            return 0
        if args.command in ("replay", "review"):
            from .replay import write_replay

            config = None
            if args.command == "review":
                config = json.loads(args.trajectory.read_text(encoding="utf-8"))
                if not isinstance(config, dict):
                    raise ValueError("trajectory configuration must be a JSON object")
            exported = write_replay(
                root,
                args.output,
                episode=args.episode,
                width=args.width,
                max_skew_ms=args.max_skew_ms,
                cameras=args.cameras,
                tolerance=args.tolerance,
                review_config=config,
            )
            print(f"Episode {args.episode}: {len(exported['times'])} rows -> {args.output}")
            for cam in exported["cameras"]:
                print(
                    f"  {cam['key']}: {len(cam['images']) - cam['missing']}/{len(cam['images'])} matched"
                )
            if config is not None:
                print(f"  {len(exported['review']['events'])} candidates for review")
            return 0
        if args.json and args.json.resolve().is_relative_to(root):
            raise ValueError("report must be outside the dataset")
        config = None
        if args.trajectory is not None:
            config = json.loads(args.trajectory.read_text(encoding="utf-8"))
            if not isinstance(config, dict):
                raise ValueError("trajectory configuration must be a JSON object")
        report = check(root, tolerance=args.tolerance, trajectory=config)
        if args.json:
            content = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
            with args.json.open("x", encoding="utf-8") as out:
                out.write(content + "\n")
    except (
        OSError,
        ValueError,
        TypeError,
        OverflowError,
        FloatingPointError,
        RuntimeError,
        ImportError,
        KeyError,
    ) as exc:
        print(f"Cannot complete {args.command}: {exc}", file=sys.stderr)
        return 2
    print(
        f"{report['status']}  episodes={report['episodes_seen']}  "
        f"frames={report['rows_read']}  errors={report['errors']}  "
        f"warnings={report['warnings']}"
    )
    print("Scope: metadata and numeric frame data only. Video and physical sync NOT checked.")
    if "trajectory" in report:
        motion = report["trajectory"]
        for name, peak in motion["peak_abs"].items():
            print(f"  {name}: windows={motion['valid_windows'][name]}  peak_abs={peak}")
        if motion["stationary_seconds"] is not None:
            print(f"  stationary_seconds={motion['stationary_seconds']:.6g}")
    for code, count in report["counts"].items():
        print(f"  {code}: {count}")
    for item in report["examples"][:10]:
        loc = " ".join(f"{k}={v}" for k, v in item.items() if k not in ("rule", "severity", "detail"))
        print(f"  [{item['severity']}] {item['rule']} {loc} | {item['detail']}")
    return 1 if report["errors"] else 0
